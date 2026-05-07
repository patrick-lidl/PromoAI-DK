import logging
import time
from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.pymc_model.dataclasses import SamplerConfigsModel, TrainingResult
from promoai.utils import cast_to_efficient_dtypes

if TYPE_CHECKING:
    import arviz as az
    import pymc as pm
    from mlflow.tracking.client import MlflowClient
    from xarray import DataArray


class TrainerBase(ABC):
    DAYS_IN_YEAR = 365

    def __init__(
        self,
        df: DataFrame,
        priors: dict[str, float],
        prior_mean_by_feature: dict[str, float],
        prior_std_by_feature: dict[str, float],
        binary_features: list[str],
        model_settings: dict[str, Any],
        exponential_decay: float,
        psychological_thresholds: list[float],
        mapping_tables: dict[str, DataFrame],
        mlflow_client: "MlflowClient",
        mlflow_run_id: str,
        estimate_in_ad_effect: bool = False,
    ):
        self.df = df
        self._priors = priors
        self.estimate_in_ad_effect = estimate_in_ad_effect
        self.prior_mean_by_feature = prior_mean_by_feature
        self.prior_std_by_feature = prior_std_by_feature
        self.binary_features = binary_features
        self._model_settings = model_settings
        self.exponential_decay = exponential_decay
        self.psychological_thresholds = psychological_thresholds
        self._mapping_tables = mapping_tables
        self.trace = None
        self.mlflow_client = mlflow_client
        self.mlflow_run_id = mlflow_run_id

    # --- Abstract Properties ---
    @property
    @abstractmethod
    def priors(self) -> Any:
        pass

    @property
    @abstractmethod
    def variables(self) -> Any:
        pass

    @property
    @abstractmethod
    def mapping_tables(self) -> Any:
        pass

    @property
    @abstractmethod
    def model_coords(self) -> dict[str, Any]:
        pass

    @cached_property
    @abstractmethod
    def model(self) -> "pm.Model":
        pass

    # --- Shared Properties ---
    @property
    def sampler_configs(self) -> Any:
        return SamplerConfigsModel(
            draws=self._model_settings["iter_sampling"],
            tune=self._model_settings["iter_warmup"],
            chains=4,
            cores=4,
            target_accept=self._model_settings.get("target_accept", 0.80),
            progressbar=True,
            return_inferencedata=True,
            nuts_sampler="nutpie",
            nuts_sampler_kwargs={"maxdepth": self._model_settings["max_treedepth"]},
        )

    @cached_property
    def posterior_predictive(self) -> "DataArray":
        import pymc as pm

        if self.trace is None:
            self.train()
        with self.model:
            return pm.sample_posterior_predictive(trace=self.trace, return_inferencedata=True).posterior_predictive  # type: ignore

    # --- Shared Methods ---
    def train(self, log_error_metrics: bool = True) -> TrainingResult:
        import pymc as pm

        sampler_kwargs = self.sampler_configs.__dict__
        logging.info(f"pm.sample config: {sampler_kwargs}")
        logging.info(f"Data shape: {len(self.df)} rows, {len(self.df.columns)} columns")

        t0 = time.perf_counter()
        with self.model:
            self.trace = pm.sample(**sampler_kwargs)
        sampling_time = time.perf_counter() - t0

        n_chains = self.trace.posterior.dims["chain"]  # type: ignore
        n_draws = self.trace.posterior.dims["draw"]  # type: ignore
        logging.info(
            f"""pm.sample completed in
             {sampling_time:.1f}s ({sampling_time / 60:.1f} min) — {n_chains} chains x {n_draws} draws"""
        )

        with self.model:
            rhat_table = self._create_rhat_table(self.trace)
            output_by_parameter = self._create_output_data(self.trace)

        if log_error_metrics:
            self.mlflow_client.log_metric(self.mlflow_run_id, "mdape", self.median_absolute_percentage_error())
            self.mlflow_client.log_metric(self.mlflow_run_id, "rmse", self.root_mean_squared_error())

        return TrainingResult(self.trace, rhat_table, output_by_parameter)

    def _create_rhat_table(self, idata: "az.InferenceData") -> pd.DataFrame:
        import arviz as az

        summary = az.summary(idata, var_names=None, filter_vars=None, round_to=None)
        return summary.dropna().sort_values("r_hat", ascending=False)  # type: ignore

    def _create_output_data(self, idata: "az.InferenceData") -> dict[str, pd.DataFrame]:
        out = {}
        for parameter in idata.posterior.data_vars:  # type: ignore
            df_param = (
                idata.posterior  # type: ignore
                # pymc creates indices for both, chain and draw
                # to match STAN, create a new index from them
                .stack(DRAWS=("chain", "draw"), create_index=False)[parameter]
                .to_dataframe()
                .reset_index(drop=False)
                .drop(columns=["chain", "draw"])
                .rename(columns={parameter: c.VALUE})
            )
            df_param[c.VALUE] = np.round(df_param[c.VALUE], 3)
            df_param = cast_to_efficient_dtypes(df_param)
            out[parameter] = df_param
        return out

    def median_absolute_percentage_error(self) -> float:
        predicted = np.array(self.posterior_predictive["y_obs"].mean(dim=["chain", "draw"]))
        actual = np.array(self.variables.log_uplift)
        return np.median(np.abs((actual - predicted) / actual))  # type: ignore

    def root_mean_squared_error(self) -> float:
        predicted = np.array(self.posterior_predictive["y_obs"].mean(dim=["chain", "draw"]))
        actual = np.array(self.variables.log_uplift)
        return np.sqrt(np.mean((actual - predicted) ** 2))
