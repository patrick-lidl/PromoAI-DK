from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import arviz as az


@dataclass
class PriorsModelAssortment:
    elasticity_overall_mean: float
    elasticity_overall_sd: float
    elasticity_sigma_mean: float
    elasticity_sigma_sd: float
    intercept_overall_mean: float
    intercept_overall_sd: float
    intercept_sigma_mean: float
    intercept_sigma_sd: float
    binary_features_mean: list
    binary_features_sd: list
    non_linearity_sigma_mean: float
    non_linearity_sigma_sd: float
    threshold_overall_mean: float
    threshold_overall_sd: float
    threshold_sigma_mean: float
    threshold_sigma_sd: float


@dataclass
class MappingTablesModelAssortment:
    product_to_product_category: np.ndarray
    observation_to_product: np.ndarray


@dataclass
class VariablesModelAssortment:
    log_uplift: np.ndarray
    log_promo_depth: np.ndarray
    lp_promotion: np.ndarray
    not_in_ad: np.ndarray
    psychological_thresholds: pd.DataFrame
    binary_feature_covariates: pd.DataFrame
    weight: np.ndarray


@dataclass
class SamplerConfigsModel:
    draws: int
    tune: int
    chains: int
    cores: int
    progressbar: bool | str
    return_inferencedata: bool
    target_accept: float
    nuts_sampler: str
    nuts_sampler_kwargs: dict[str, Any]


@dataclass
class PriorsModelInout:
    overall_promo_price_elasticity: np.ndarray
    promo_price_sigma: float
    lp_overall_promo_price_elasticity: np.ndarray
    lp_promo_price_sigma: float
    lp_overall_promo_price_elasticity_intercept: np.ndarray
    lp_promo_price_sigma_intercept: float
    intercept_mean: np.ndarray
    sigma: float


@dataclass
class ParametersModelInout:
    generic_elasticity: np.ndarray
    lp_generic_elasticity: np.ndarray
    thresholds_parameters: np.ndarray
    non_linearity: float
    binary_features: np.ndarray


@dataclass
class VariablesModelInout:
    psychological_thresholds: pd.DataFrame
    binary_feature_covariates: pd.DataFrame
    log_promo_depth: np.ndarray
    lp_promotion: np.ndarray
    not_in_ad: np.ndarray
    is_simplified: np.ndarray
    log_uplift: np.ndarray
    weight: np.ndarray


@dataclass
class MappingTablesModelInout:
    product_to_product_category: np.ndarray
    observation_to_product: np.ndarray


@dataclass
class TrainingResult:
    trace: "az.InferenceData"
    rhat_table: pd.DataFrame
    output_by_parameter: dict[str, pd.DataFrame]
