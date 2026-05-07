from functools import cached_property
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from mlflow.tracking.client import MlflowClient

if TYPE_CHECKING:
    import pymc as pm

import promoai.columns as c
from promoai.constants import LIDL_PLUS
from promoai.pymc_model.dataclasses import (
    MappingTablesModelInout,
    ParametersModelInout,
    PriorsModelInout,
    VariablesModelInout,
)
from promoai.pymc_model.trainer_base import TrainerBase
from promoai.utils import get_encoded


class TrainerInout(TrainerBase):
    """pymc implementation of the promo uplift model.

    The model utilizes the price change of the promotion, price thresholds and binary features
    (usually promotion media: TV, Radio, ...).
    Product promo price elasticity is estimated, parameters on category level for binary features and
    psychological thresholds are recycled from assortment model.
    """

    category = "INOUT"

    def __init__(
        self,
        df,
        priors,
        prior_mean_by_feature,
        prior_std_by_feature,
        binary_features,
        model_settings,
        exponential_decay,
        psychological_thresholds,
        mapping_tables,
        output_by_category,
        mlflow_client: MlflowClient,
        mlflow_run_id: str,
        estimate_in_ad_effect: bool = False,
    ):
        super().__init__(
            df,
            priors,
            prior_mean_by_feature,
            prior_std_by_feature,
            binary_features,
            model_settings,
            exponential_decay,
            psychological_thresholds,
            mapping_tables,
            mlflow_client,
            mlflow_run_id,
            estimate_in_ad_effect=estimate_in_ad_effect,
        )
        self.output_by_category = output_by_category

    def _get_assortment_parameter(self, parameter: str):
        df = self.output_by_category[parameter]
        index_columns = [col for col in df.columns if col not in [c.DRAWS, c.VALUE]]
        if len(index_columns) == 0:
            return df["VALUE"].median()
        if len(index_columns) == 1:
            return df.sort_values(index_columns[0]).groupby(index_columns)["VALUE"].median().to_numpy()
        raise NotImplementedError

    @property
    def priors(self) -> PriorsModelInout:
        return PriorsModelInout(
            overall_promo_price_elasticity=self._get_assortment_parameter("overall_promo_price_elasticity"),
            promo_price_sigma=self._get_assortment_parameter("promo_price_sigma"),
            lp_overall_promo_price_elasticity=self._get_assortment_parameter("lp_overall_promo_price_elasticity"),
            lp_promo_price_sigma=self._get_assortment_parameter("lp_promo_price_sigma"),
            lp_overall_promo_price_elasticity_intercept=self._get_assortment_parameter(
                "lp_overall_promo_price_elasticity_intercept"
            ),
            lp_promo_price_sigma_intercept=self._get_assortment_parameter("lp_promo_price_sigma_intercept"),
            intercept_mean=np.log(self.df.groupby(c.SRC_ORIG_ITEM_NR)[c.UPLIFT].mean().to_numpy() / 5),
            sigma=self._get_assortment_parameter("sigma"),
        )

    @property
    def parameters(self) -> ParametersModelInout:
        return ParametersModelInout(
            generic_elasticity=self._get_assortment_parameter("generic_elasticity"),
            lp_generic_elasticity=self._get_assortment_parameter("lp_generic_elasticity"),
            thresholds_parameters=self._get_assortment_parameter("thresholds_parameters"),
            non_linearity=self._get_assortment_parameter("non_linearity"),
            binary_features=self._get_assortment_parameter("binary_features"),
        )

    @property
    def variables(self) -> VariablesModelInout:
        return VariablesModelInout(
            psychological_thresholds=self.df[self.psychological_thresholds],
            binary_feature_covariates=self.df[self.binary_features].fillna(0).astype(int),
            lp_promotion=(self.df[c.CAMPAIGN_TYPE] == LIDL_PLUS).to_numpy().astype(int),
            not_in_ad=(
                self.df[c.NOT_IN_AD].to_numpy().astype(int)
                if self.estimate_in_ad_effect
                else np.zeros(len(self.df), dtype=int)
            ),
            log_promo_depth=np.log(self.df[c.PROMO_DEPTH]),
            is_simplified=self.df.groupby([get_encoded(c.SRC_ORIG_ITEM_NR)])[c.OBSERVATION]
            .size()
            .sort_index()
            .to_numpy()
            == 1,
            log_uplift=np.log(self.df[c.UPLIFT]),
            weight=self.exponential_decay ** ((self.df[c.DATE].max() - self.df[c.DATE]).dt.days / self.DAYS_IN_YEAR),
        )

    @property
    def mapping_tables(self) -> MappingTablesModelInout:
        return MappingTablesModelInout(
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
        """pymc model property

        Args:
            self (Self): class object

        Returns:
            pm.Model: pymc model
        """
        import pymc as pm

        with pm.Model(coords=self.model_coords) as model:
            product_promo_elasticity_modelled = pm.Normal(
                "product_promo_elasticity_modelled",
                mu=self.priors.overall_promo_price_elasticity[self.mapping_tables.product_to_product_category],
                sigma=self.priors.promo_price_sigma,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            product_promo_elasticity_intercept = pm.Normal(
                "product_promo_elasticity_intercept",
                mu=self.priors.intercept_mean,
                sigma=3,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            # IF more than one observation for the given product --> Use product promo elasticity modelled
            # ELSE use the generic elasticity on product category level
            product_promo_elasticity = pm.Deterministic(
                "product_promo_elasticity",
                pm.math.switch(  # type: ignore
                    self.variables.is_simplified,
                    self.parameters.generic_elasticity[self.mapping_tables.product_to_product_category],
                    product_promo_elasticity_modelled,
                ),
                dims=c.SRC_ORIG_ITEM_NR,
            )

            #################
            # LP Promotions #
            #################

            lp_product_promo_elasticity_modelled = pm.Normal(
                "lp_product_promo_elasticity_modelled",
                mu=self.priors.lp_overall_promo_price_elasticity[self.mapping_tables.product_to_product_category],
                sigma=self.priors.lp_promo_price_sigma,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            lp_product_promo_elasticity_deflection = pm.Deterministic(
                "lp_product_promo_elasticity_deflection",
                pm.math.switch(  # type: ignore
                    self.variables.is_simplified,
                    self.parameters.lp_generic_elasticity[self.mapping_tables.product_to_product_category],
                    lp_product_promo_elasticity_modelled,
                ),
                dims=c.SRC_ORIG_ITEM_NR,
            )

            lp_product_promo_elasticity_intercept_deflection = pm.Normal(
                "lp_product_promo_elasticity_intercept_deflection",
                mu=self.priors.lp_overall_promo_price_elasticity_intercept[
                    self.mapping_tables.product_to_product_category
                ],
                sigma=self.priors.lp_promo_price_sigma_intercept,
                dims=c.SRC_ORIG_ITEM_NR,
            )

            #########
            # Sigma #
            #########

            sigma = pm.TruncatedNormal(
                "sigma",
                mu=self.priors.sigma,
                sigma=0.3,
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
                * pm.math.arcsinh(self.parameters.non_linearity * self.variables.log_promo_depth)  # type: ignore
                / self.parameters.non_linearity
                + product_promo_elasticity_intercept[self.mapping_tables.observation_to_product]
                + lp_product_promo_elasticity_intercept_deflection[self.mapping_tables.observation_to_product]
                * self.variables.lp_promotion
                + pm.math.dot(self.variables.psychological_thresholds, self.parameters.thresholds_parameters)  # type: ignore
                + pm.math.dot(self.variables.binary_feature_covariates, self.parameters.binary_features)  # type: ignore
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
                sigma=sigma / self.variables.weight,
                observed=self.variables.log_uplift,
            )

        return model
