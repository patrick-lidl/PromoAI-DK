from functools import cached_property
from typing import Self

import arviz as az
import numpy as np
import pymc as pm
from xarray import DataArray

import promoai.columns as c
from promoai.pymc_model.input_model_inout import InputModelInout


class ModelInout:
    """pymc implementation of the promo uplift model.

    The model utilizes the price change of the promotion, price thresholds and binary features
    (usually promotion media: TV, Radio, ...).
    Product promo price elasticity is estimated, parameters on category level for binary features and
    psychological thresholds are recycled from assortment model.
    """

    def __init__(
        self: Self,
        model_input: InputModelInout,
    ) -> None:
        self.priors = model_input.priors
        self.parameters = model_input.parameters
        self.mapping_tables = model_input.mapping_tables
        self.variables = model_input.variables
        self.sampler_configs = model_input.sampler_configs
        self.model_coords = model_input.model_coords

    @property
    def model(self: Self) -> pm.Model:
        """pymc model property

        Args:
            self (Self): class object

        Returns:
            pm.Model: pymc model
        """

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

            mu = (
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

            y_obs = pm.Normal(  # noqa: F841
                "y_obs",
                mu=mu,
                sigma=sigma / self.variables.weight,
                observed=self.variables.log_uplift,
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
