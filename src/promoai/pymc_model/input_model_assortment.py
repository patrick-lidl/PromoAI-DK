from typing import Any, Self

import numpy as np

import promoai.columns as c
from promoai.pymc_model.dataclasses import (
    MappingTablesModelAssortment,
    PriorsModelAssortment,
    SamplerConfigsModel,
    VariablesModelAssortment,
)


class InputModelAssortment:
    """Defines values for the pymc assortment model.

    Model input class, to increase transparency and structure of the inputs,
    separated by functionality (priors, mapping, ...)

    Use 'load' method to get data."""

    def __init__(self: Self, pymc_input: dict[str, Any], model_settings: dict[str, Any]) -> None:
        self._pymc_input = pymc_input
        self._model_settings = model_settings

    @property
    def priors(self: Self) -> PriorsModelAssortment:
        """Bayesian Model Priors"""
        return PriorsModelAssortment(
            elasticity_overall_mean=self._pymc_input["ELASTICITY_OVERALL_MEAN"],
            elasticity_overall_sd=self._pymc_input["ELASTICITY_OVERALL_SD"],
            elasticity_sigma_mean=self._pymc_input["ELASTICITY_SIGMA_MEAN"],
            elasticity_sigma_sd=self._pymc_input["ELASTICITY_SIGMA_SD"],
            intercept_overall_mean=self._pymc_input["INTERCEPT_OVERALL_MEAN"],
            intercept_overall_sd=self._pymc_input["INTERCEPT_OVERALL_SD"],
            intercept_sigma_mean=self._pymc_input["INTERCEPT_SIGMA_MEAN"],
            intercept_sigma_sd=self._pymc_input["INTERCEPT_SIGMA_SD"],
            binary_features_mean=self._pymc_input["BINARY_FEATURES_MEAN"],
            binary_features_sd=self._pymc_input["BINARY_FEATURES_SD"],
            non_linearity_sigma_mean=self._pymc_input["NON_LINEARITY_SIGMA_MEAN"],
            non_linearity_sigma_sd=self._pymc_input["NON_LINEARITY_SIGMA_SD"],
            threshold_overall_mean=self._pymc_input["THRESHOLD_OVERALL_MEAN"],
            threshold_overall_sd=self._pymc_input["THRESHOLD_OVERALL_SD"],
            threshold_sigma_mean=self._pymc_input["THRESHOLD_SIGMA_MEAN"],
            threshold_sigma_sd=self._pymc_input["THRESHOLD_SIGMA_SD"],
        )

    @property
    def variables(self: Self) -> VariablesModelAssortment:
        """Model Data"""
        return VariablesModelAssortment(
            log_uplift=self._pymc_input["LOG_UPLIFT"],
            log_promo_depth=self._pymc_input["LOG_PROMO_DEPTH"],
            lp_promotion=self._pymc_input["LP_PROMOTION"],
            psychological_thresholds=self._pymc_input["PSYCHOLOGICAL_THRESHOLDS"],
            binary_feature_covariates=self._pymc_input["BINARY_FEATURE_COVARIATES"],
            weight=self._pymc_input["WEIGHT"],
        )

    @property
    def mapping_tables(self: Self) -> MappingTablesModelAssortment:
        """Mapping table for hierarchical model"""
        return MappingTablesModelAssortment(
            product_to_product_category=np.array(self._pymc_input["PRODUCT_TO_PRODUCT_CATEGORY"]),
            observation_to_product=np.array(self._pymc_input["OBSERVATION_TO_PRODUCT"]),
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
