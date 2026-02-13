from functools import cached_property
from typing import TYPE_CHECKING, Any, Self

import numpy as np

import promoai.columns as c
from promoai.constants import LIDL_PLUS
from promoai.pymc_model.dataclasses import MappingTablesModelAssortment, PriorsModelAssortment, VariablesModelAssortment
from promoai.pymc_model.trainer_base import TrainerBase
from promoai.utils import get_encoded

if TYPE_CHECKING:
    import pymc as pm


class TrainerAssortment(TrainerBase):
    """pymc implementation of the promo uplift model.

    The model utilizes the price change of the promotion, price thresholds and binary features
    (usually promotion media: TV, Radio, ...).
    """

    category = "ASSORTMENT"

    @property
    def priors(self) -> PriorsModelAssortment:
        return PriorsModelAssortment(
            elasticity_overall_mean=self._priors["ELASTICITY_OVERALL_MEAN"],
            elasticity_overall_sd=self._priors["ELASTICITY_OVERALL_SD"],
            elasticity_sigma_mean=self._priors["ELASTICITY_SIGMA_MEAN"],
            elasticity_sigma_sd=self._priors["ELASTICITY_SIGMA_SD"],
            intercept_overall_mean=self._priors["INTERCEPT_OVERALL_MEAN"],
            intercept_overall_sd=self._priors["INTERCEPT_OVERALL_SD"],
            intercept_sigma_mean=self._priors["INTERCEPT_SIGMA_MEAN"],
            intercept_sigma_sd=self._priors["INTERCEPT_SIGMA_SD"],
            binary_features_mean=[self.prior_mean_by_feature[feature] for feature in self.binary_features],
            binary_features_sd=[self.prior_std_by_feature[feature] for feature in self.binary_features],
            non_linearity_sigma_mean=self._priors["NON_LINEARITY_SIGMA_MEAN"],
            non_linearity_sigma_sd=self._priors["NON_LINEARITY_SIGMA_SD"],
            threshold_overall_mean=self._priors["THRESHOLD_OVERALL_MEAN"],
            threshold_overall_sd=self._priors["THRESHOLD_OVERALL_SD"],
            threshold_sigma_mean=self._priors["THRESHOLD_SIGMA_MEAN"],
            threshold_sigma_sd=self._priors["THRESHOLD_SIGMA_SD"],
        )

    @property
    def variables(self) -> VariablesModelAssortment:
        return VariablesModelAssortment(
            log_uplift=np.log(self.df[c.UPLIFT]),
            log_promo_depth=np.log(self.df[c.PROMO_DEPTH]),
            lp_promotion=(self.df[c.CAMPAIGN_TYPE] == LIDL_PLUS).to_numpy().astype(int),
            not_in_ad=(
                self.df[c.NOT_IN_AD].to_numpy().astype(int)
                if self.estimate_in_ad_effect
                else np.zeros(len(self.df), dtype=int)
            ),
            psychological_thresholds=self.df[self.psychological_thresholds],
            binary_feature_covariates=self.df[self.binary_features].fillna(0).astype(int),
            weight=self.exponential_decay ** ((self.df[c.DATE].max() - self.df[c.DATE]).dt.days / self.DAYS_IN_YEAR),
        )

    @property
    def mapping_tables(self) -> MappingTablesModelAssortment:
        return MappingTablesModelAssortment(
            product_to_product_category=np.array(
                self.df.sort_values(get_encoded(c.SRC_ORIG_ITEM_NR)).drop_duplicates(subset=c.SRC_ORIG_ITEM_NR)[
                    get_encoded(c.CATEGORY_2)
                ]
            ),
            observation_to_product=np.array(self.df[get_encoded(c.SRC_ORIG_ITEM_NR)]),
        )

    @property
    def model_coords(self) -> dict[str, Any]:
        return {
            c.CATEGORY_2: self._mapping_tables[c.CATEGORY_2][c.CATEGORY_2].unique(),
            c.SRC_ORIG_ITEM_NR: self.df.sort_values(get_encoded(c.SRC_ORIG_ITEM_NR))[c.SRC_ORIG_ITEM_NR].unique(),
            c.PSYCHOLOGICAL_THRESHOLD: list(self.variables.psychological_thresholds.columns),
            c.BINARY_FEATURES: list(self.variables.binary_feature_covariates.columns),
        }

    @cached_property
    def model(self: Self) -> "pm.Model":
        import pymc as pm

        with pm.Model(coords=self.model_coords) as model:
            ##########################
            # Promo Price Elasticity #
            ##########################

            overall_promo_price_elasticity = pm.TruncatedNormal(
                "overall_promo_price_elasticity",
                mu=self.priors.elasticity_overall_mean,
                sigma=self.priors.elasticity_overall_sd,
                dims=c.CATEGORY_2,
                upper=0,
            )

            promo_price_sigma = pm.TruncatedNormal(
                "promo_price_sigma",
                mu=self.priors.elasticity_sigma_mean,
                sigma=self.priors.elasticity_sigma_sd,
                lower=0.00001,
            )

            product_promo_elasticity_modelled = pm.Normal(
                "product_promo_elasticity_modelled",
                mu=0,
                sigma=1,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            # To improve sampling, a non-centered parameterization is used, meaning that instead of estimating
            # a separate slope per group, a common slope is estimated and then a deflection for each group.
            product_promo_elasticity = pm.Deterministic(
                "product_promo_elasticity",
                overall_promo_price_elasticity[self.mapping_tables.product_to_product_category]
                + promo_price_sigma * product_promo_elasticity_modelled,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            #################
            # LP Promotions #
            #################

            lp_overall_promo_price_elasticity = pm.Normal(
                "lp_overall_promo_price_elasticity",
                mu=0,
                sigma=1,
                dims=c.CATEGORY_2,
            )

            lp_promo_price_sigma = pm.TruncatedNormal(
                "lp_promo_price_sigma",
                mu=0,
                sigma=1,
                lower=0.00001,
            )

            lp_product_promo_elasticity_modelled = pm.Normal(
                "lp_product_promo_elasticity_modelled",
                mu=0,
                sigma=1,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            lp_product_promo_elasticity_deflection = pm.Deterministic(
                "lp_product_promo_elasticity_deflection",
                lp_overall_promo_price_elasticity[self.mapping_tables.product_to_product_category]
                + lp_promo_price_sigma * lp_product_promo_elasticity_modelled,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            ####################################
            # Promo Price Elasticity Intercept #
            ####################################

            overall_promo_price_elasticity_intercept = pm.TruncatedNormal(
                "overall_promo_price_elasticity_intercept",
                mu=self.priors.intercept_overall_mean,
                sigma=self.priors.intercept_overall_sd,
                dims=c.CATEGORY_2,
                lower=0,
            )

            promo_price_sigma_intercept = pm.TruncatedNormal(
                "promo_price_sigma_intercept",
                mu=self.priors.intercept_sigma_mean,
                sigma=self.priors.intercept_sigma_sd,
                lower=0.00001,
            )

            product_promo_elasticity_modelled_intercept = pm.Normal(
                "product_promo_elasticity_modelled_intercept",
                mu=0,
                sigma=1,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            product_promo_elasticity_intercept = pm.Deterministic(
                "product_promo_elasticity_intercept",
                overall_promo_price_elasticity_intercept[self.mapping_tables.product_to_product_category]
                + promo_price_sigma_intercept * product_promo_elasticity_modelled_intercept,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            #######################################
            # LP Promo Price Elasticity Intercept #
            #######################################

            lp_overall_promo_price_elasticity_intercept = pm.Normal(
                "lp_overall_promo_price_elasticity_intercept",
                mu=self.priors.intercept_overall_mean,
                sigma=self.priors.intercept_overall_sd,
                dims=c.CATEGORY_2,
            )

            lp_promo_price_sigma_intercept = pm.TruncatedNormal(
                "lp_promo_price_sigma_intercept",
                mu=0,
                sigma=1,
                lower=0.00001,
            )

            lp_product_promo_elasticity_modelled_intercept = pm.Normal(
                "lp_product_promo_elasticity_modelled_intercept",
                mu=0,
                sigma=2,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            lp_product_promo_elasticity_intercept_deflection = pm.Deterministic(
                "lp_product_promo_elasticity_intercept_deflection",
                lp_overall_promo_price_elasticity_intercept[self.mapping_tables.product_to_product_category]
                + lp_promo_price_sigma_intercept * lp_product_promo_elasticity_modelled_intercept,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            ########################
            # Threshold Parameters #
            ########################

            overall_threshold = pm.TruncatedNormal(
                "overall_threshold",
                mu=self.priors.threshold_overall_mean,
                sigma=self.priors.threshold_overall_sd,
                lower=0,
            )
            threshold_sigma = pm.TruncatedNormal(
                "threshold_sigma",
                mu=self.priors.threshold_sigma_mean,
                sigma=self.priors.threshold_sigma_sd,
                lower=0.00001,
            )

            thresholds_parameters_modelled = pm.Normal(
                "thresholds_parameters_modelled",
                mu=0,
                sigma=1,
                dims=c.PSYCHOLOGICAL_THRESHOLD,
            )

            thresholds_parameters = pm.Deterministic(
                "thresholds_parameters",
                overall_threshold + threshold_sigma * thresholds_parameters_modelled,
                dims=c.PSYCHOLOGICAL_THRESHOLD,
            )

            ###################
            # Binary Features #
            ###################

            binary_features = pm.TruncatedNormal(
                "binary_features",
                mu=self.priors.binary_features_mean,
                sigma=self.priors.binary_features_sd,
                lower=0,
                dims=c.BINARY_FEATURES,
            )

            #########
            # Sigma #
            #########

            sigma = pm.TruncatedNormal(
                "sigma",
                mu=0,
                sigma=0.3,
                lower=0.00001,
            )

            #################
            # Non-Linearity #
            #################

            non_linearity = pm.TruncatedNormal(
                "non_linearity",
                mu=self.priors.non_linearity_sigma_mean,
                sigma=self.priors.non_linearity_sigma_sd,
                lower=0.00001,
            )

            ##############
            # Likelihood #
            ##############

            mu_base = (
                (
                    product_promo_elasticity[self.mapping_tables.observation_to_product]
                    + lp_product_promo_elasticity_deflection[self.mapping_tables.observation_to_product]
                    * self.variables.lp_promotion
                )
                * pm.math.arcsinh(non_linearity * self.variables.log_promo_depth)  # type: ignore
                / non_linearity
                + product_promo_elasticity_intercept[self.mapping_tables.observation_to_product]
                + lp_product_promo_elasticity_intercept_deflection[self.mapping_tables.observation_to_product]
                * self.variables.lp_promotion
                + pm.math.dot(self.variables.psychological_thresholds, thresholds_parameters)  # type: ignore
                + pm.math.dot(self.variables.binary_feature_covariates, binary_features)  # type: ignore
            )

            if self.estimate_in_ad_effect:
                ########################
                # Not-In-Ad Reduction  #
                ########################

                not_in_ad_reduction = pm.Uniform(  # noqa: F841
                    "not_in_ad_reduction",
                    lower=0,
                    upper=1,
                )

                not_in_ad_reduction_lp = pm.Uniform(  # noqa: F841
                    "not_in_ad_reduction_lp",
                    lower=0,
                    upper=1,
                )

                # For items not in ad, reduce the uplift: (uplift - 1) * reduction + 1
                # uplift = exp(mu_base), so effective_uplift = (exp(mu_base) - 1) * reduction + 1
                # Select reduction factor based on LP promo status
                reduction = (
                    not_in_ad_reduction * (1 - self.variables.lp_promotion)
                    + not_in_ad_reduction_lp * self.variables.lp_promotion
                )
                uplift_in_ad = pm.math.exp(mu_base)  # type: ignore
                uplift_effective = (uplift_in_ad - 1) * reduction + 1
                mu_not_in_ad = pm.math.log(uplift_effective)  # type: ignore

                # Switch between in-ad and not-in-ad mu based on the NOT_IN_AD flag
                mu = pm.math.switch(self.variables.not_in_ad, mu_not_in_ad, mu_base)  # type: ignore
            else:
                mu = mu_base

            y_obs = pm.Normal(  # noqa: F841
                "y_obs",
                mu=mu,
                sigma=sigma / self.variables.weight,  # Increase sigma (uncertainty) in smaller values for weight
                observed=self.variables.log_uplift,
            )

            ######################
            # Generic Parameters #
            ######################

            # required for In/Out Model
            generic_elasticity = pm.Deterministic(  # noqa: F841
                "generic_elasticity",
                overall_promo_price_elasticity
                + pm.Normal(
                    "sigma_elasticity",
                    mu=0,
                    sigma=promo_price_sigma,
                    dims=c.CATEGORY_2,
                ),
                dims=c.CATEGORY_2,
            )

            # required for In/Out Model
            generic_intercept = pm.Deterministic(  # noqa: F841
                "generic_intercept",
                overall_promo_price_elasticity_intercept
                + pm.Normal(
                    "sigma_elasticity_intercept",
                    mu=0,
                    sigma=promo_price_sigma,
                    dims=c.CATEGORY_2,
                ),
                dims=c.CATEGORY_2,
            )

            lp_generic_elasticity = pm.Deterministic(  # noqa: F841
                "lp_generic_elasticity",
                lp_overall_promo_price_elasticity
                + pm.Normal(
                    "lp_sigma_elasticity",
                    mu=0,
                    sigma=lp_promo_price_sigma,
                    dims=c.CATEGORY_2,
                ),
                dims=c.CATEGORY_2,
            )

            lp_generic_intercept = pm.Deterministic(  # noqa: F841
                "lp_generic_intercept",
                lp_overall_promo_price_elasticity_intercept
                + pm.Normal(
                    "lp_sigma_elasticity_intercept",
                    mu=0,
                    sigma=lp_promo_price_sigma_intercept,
                    dims=c.CATEGORY_2,
                ),
                dims=c.CATEGORY_2,
            )

        return model
