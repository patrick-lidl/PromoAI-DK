import logging
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.constants import ASSORTMENT, IN_OUT
from promoai.pymc_model.input_model_assortment import InputModelAssortment
from promoai.pymc_model.input_model_inout import InputModelInout
from promoai.pymc_model.model_assortment import ModelAssortment
from promoai.pymc_model.model_inout import ModelInout
from promoai.utils import cast_to_efficient_dtypes


def sample_pymc_model(
    pymc_input: dict[str, Any],
    category: str,
    model_settings: dict[str, Any],
    log_error_metrics: bool = True,
) -> az.InferenceData:
    """Select the correct model and apply mcmc sampling."""

    model_input: InputModelAssortment | InputModelInout
    model: ModelAssortment | ModelInout

    if category == ASSORTMENT:
        model_input = InputModelAssortment(pymc_input=pymc_input, model_settings=model_settings)
        model = ModelAssortment(model_input=model_input)
    elif category == IN_OUT:
        model_input = InputModelInout(pymc_input=pymc_input, model_settings=model_settings)
        model = ModelInout(model_input=model_input)
    else:
        raise NotImplementedError()

    idata = model.train()

    if log_error_metrics:
        mape = model.median_absolute_percentage_error()
        rmse = model.root_mean_squared_error()
        logging.info(
            f"""
            CATEGORY: {category} - In Sample Error Metrics:
                Median Absolute Percentage Error: {mape:.2%}
                Root Mean Squared Error: {rmse:.2f}
            """
        )

    return idata


def create_output_data_pymc(idata: az.InferenceData) -> dict[str, DataFrame]:
    out: dict[str, DataFrame] = {}

    for parameter in idata.posterior.data_vars:  # type: ignore
        df_param: pd.DataFrame = (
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

        out.update({parameter: df_param})

    return out


def create_rhat_table_pymc(idata: az.InferenceData) -> DataFrame:
    summary = az.summary(idata, var_names=None, filter_vars=None, round_to=None)
    return summary.dropna().sort_values("r_hat", ascending=False)  # type: ignore
