from functools import cached_property
from typing import Self

import arviz as az
import numpy as np
import pymc as pm
from xarray import DataArray

import promoai.columns as c
from promoai.pymc_model.input_model_assortment import InputModelAssortment


class ModelAssortment:
    """pymc implementation of the promo uplift model.

    The model utilizes the price change of the promotion, price thresholds and binary features
    (usually promotion media: TV, Radio, ...).
    """

    def __init__(
        self: Self,
        model_input: InputModelAssortment,
    ) -> None:
        self.priors = model_input.priors
        self.mapping_tables = model_input.mapping_tables
        self.variables = model_input.variables
        self.sampler_configs = model_input.sampler_configs
        self.model_coords = model_input.model_coords

    @property
    def model(self: Self) -> pm.Model:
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

            mu = (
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

    @cached_property
    def posterior_predictive(self: Self) -> DataArray:
        if self.trace is None:
            self.train()

        with self.model:
            return pm.sample_posterior_predictive(trace=self.trace, return_inferencedata=True).posterior_predictive  # type: ignore

    def median_absolute_percentage_error(self: Self):
        predicted_uplift = np.array(self.posterior_predictive["y_obs"].mean(dim=["chain", "draw"]))  # type: ignore
        actual_uplift = np.array(self.variables.log_uplift)

        return np.median(np.abs((actual_uplift - predicted_uplift) / actual_uplift))

    def root_mean_squared_error(self: Self):
        predicted_uplift = np.array(self.posterior_predictive["y_obs"].mean(dim=["chain", "draw"]))  # type: ignore
        actual_uplift = np.array(self.variables.log_uplift)

        return np.sqrt(np.mean((actual_uplift - predicted_uplift) ** 2))

    def train(self: Self) -> az.InferenceData:
        """Execute MCMC sampling"""
        with self.model:
            # Sample from the posterior
            trace = pm.sample(**self.sampler_configs.__dict__)

        self.trace = trace
        return trace
