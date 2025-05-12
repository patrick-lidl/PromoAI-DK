from typing import Any, Self

import promoai.columns as c
from promoai.pymc_model.dataclasses import (
    MappingTablesModelInout,
    ParametersModelInout,
    PriorsModelInout,
    SamplerConfigsModel,
    VariablesModelInout,
)


class InputModelInout:
    """Defines values for the pymc in out model.

    Model input class, to increase transparency and structure of the inputs,
    separated by functionality (priors, mapping, ...)

    Use 'load' method to get data."""

    def __init__(self: Self, pymc_input: dict[str, Any], model_settings: dict[str, Any]) -> None:
        self._pymc_input = pymc_input
        self._model_settings = model_settings

    @property
    def priors(self: Self) -> PriorsModelInout:
        """Bayesian Model Priors"""
        return PriorsModelInout(
            overall_promo_price_elasticity=self._pymc_input["OVERALL_PROMO_PRICE_ELASTICITY"],
            promo_price_sigma=self._pymc_input["PROMO_PRICE_SIGMA"],
            lp_overall_promo_price_elasticity=self._pymc_input["LP_OVERALL_PROMO_PRICE_ELASTICITY"],
            lp_promo_price_sigma=self._pymc_input["LP_PROMO_PRICE_SIGMA"],
            lp_overall_promo_price_elasticity_intercept=self._pymc_input["LP_OVERALL_PROMO_PRICE_ELASTICITY_INTERCEPT"],
            lp_promo_price_sigma_intercept=self._pymc_input["LP_PROMO_PRICE_SIGMA_INTERCEPT"],
            intercept_mean=self._pymc_input["INTERCEPT_MEAN"],
            sigma=self._pymc_input["SIGMA"],
        )

    @property
    def parameters(self: Self) -> ParametersModelInout:
        """Bayesian Model Parameters"""
        return ParametersModelInout(
            generic_elasticity=self._pymc_input["GENERIC_ELASTICITY"],
            lp_generic_elasticity=self._pymc_input["LP_GENERIC_ELASTICITY"],
            thresholds_parameters=self._pymc_input["THRESHOLDS_PARAMETERS"],
            non_linearity=self._pymc_input["NON_LINEARITY"],
            binary_features=self._pymc_input["BINARY_FEATURES"],
        )

    @property
    def variables(self: Self) -> VariablesModelInout:
        """Model Data"""
        return VariablesModelInout(
            psychological_thresholds=self._pymc_input["PSYCHOLOGICAL_THRESHOLDS"],
            binary_feature_covariates=self._pymc_input["BINARY_FEATURE_COVARIATES"],
            lp_promotion=self._pymc_input["LP_PROMOTION"],
            log_promo_depth=self._pymc_input["LOG_PROMO_DEPTH"],
            is_simplified=self._pymc_input["IS_SIMPLIFIED"],
            log_uplift=self._pymc_input["LOG_UPLIFT"],
            weight=self._pymc_input["WEIGHT"],
        )

    @property
    def mapping_tables(self: Self) -> MappingTablesModelInout:
        """Mapping table for hierarchical model"""
        return MappingTablesModelInout(
            product_to_product_category=self._pymc_input["PRODUCT_TO_PRODUCT_CATEGORY"],
            observation_to_product=self._pymc_input["OBSERVATION_TO_PRODUCT"],
        )

    @property
    def model_coords(self: Self) -> dict[str, Any]:
        """Model Dimensions"""
        return {
            # Values based on column name mapping, therefore not set as dataclass
            c.CATEGORY_2: self._pymc_input["PRODUCT_CATEGORY"],
            c.SRC_ORIG_ITEM_NR: self._pymc_input["PRODUCT"],
            c.PSYCHOLOGICAL_THRESHOLD: list(self.variables.psychological_thresholds.columns),
            c.BINARY_FEATURES: list(self.variables.binary_feature_covariates.columns),
        }

    @property
    def sampler_configs(self: Self) -> SamplerConfigsModel:
        return SamplerConfigsModel(
            draws=self._model_settings["iter_warmup"],
            tune=self._model_settings["iter_sampling"],
            target_accept=self._model_settings.get("target_accept", 0.80),
            progressbar="split+stats",
            return_inferencedata=True,
            nuts_sampler_kwargs={"max_treedepth": self._model_settings["max_treedepth"]},
        )

    def load(self: Self) -> dict[str, Any]:
        return {
            "priors": self.priors,
            "variables": self.variables,
            "mapping_tables": self.mapping_tables,
            "model_coords": self.model_coords,
            "sampler_configs": self.sampler_configs,
        }
