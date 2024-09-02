import logging
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanMCMC, CmdStanModel
from infrastructure_api.cache_manager import cache
from infrastructure_api.config_manager import Config
from pandas.core.api import DataFrame, Series

import promoai.utils.columns as c
from promoai.utils.misc import cast_to_efficient_dtypes, get_unique_list

STAN_DIVERGENT_NAME = "divergent__"


def create_mapping(column: str, df_to_encode: DataFrame) -> DataFrame:
    """Create a mapping table for one column

    Takes all unique value in column and assign them a range like 1, 2, 3
    if column = 'A' and df_to_encode looks like the following:
        A
        x
        y
        z
        y

    the output will be:
    A A_encoded
    x 1
    y 2
    z 3


    :param column: column in df_to_encode to be encoded
    :param df_to_encode: df to encode
    :return: mapping table
    """

    mapping_table = df_to_encode[[column]].drop_duplicates().sort_values(by=column)
    mapping_table[get_encoded(column)] = range(1, len(mapping_table) + 1)

    return mapping_table


def encode_data(data: DataFrame, mapping_tables: dict[str, DataFrame]) -> DataFrame:
    """Adds a column encode(column) for each column with a mapping table

    For each column that has a mapping table, if it exists in data, we add another
    column called get_encoded(column) with the encoded value

    :param data: data to add encoded columns to
    :param mapping_tables: {str, df} pair where str is column and df is mapping table
    :return: data encoded
    """

    for column, mapping_table in mapping_tables.items():
        if column in data.columns:
            data = data.merge(mapping_table)

    return data


def get_encoded(name: str) -> str:
    """Creates name for encoded"""
    return "_".join([name, c.ENCODED])


def get_decoded(name: str) -> str:
    return name.replace(f"{c.ENCODED}_", "")


def get_first(name: str) -> str:
    """Creates name for first version of a column"""
    return name + "_1"


def get_second(name: str) -> str:
    """Creates name for second version of a column"""
    return name + "_2"


def create_derived_variables(
    df: DataFrame, derived_variables: dict[str, list[str]]
) -> tuple[DataFrame, dict[str, DataFrame]]:
    hierarchial_mapping_tables = {}

    for derived_variable, from_variables in derived_variables.items():
        df[derived_variable] = df[from_variables].astype(str).apply("_".join, axis=1)
        hierarchial_mapping_tables[derived_variable] = df[[derived_variable] + from_variables].drop_duplicates()

    return df, hierarchial_mapping_tables


def create_output_data_stan(
    stan_output: CmdStanMCMC,
    dimensionality_mapping: Optional[dict[str, str]] = None,
    mapping_tables: Optional[dict[str, DataFrame]] = None,
) -> dict[str, DataFrame]:
    df = stan_output.draws_pd()

    df = (
        df.reset_index()
        .rename(columns={"index": c.DRAWS})
        .melt(
            id_vars=[c.DRAWS, STAN_DIVERGENT_NAME],
            var_name=c.PARAMETER,
            value_name=c.VALUE,
        )
    )

    # stan outputs all elements in vectors as a specific variable, e.g. variable[5]
    # here we change this to two columns with variable 5 instead
    _PARAMETER_NAME_TEMP = "_PARAMETER_NAME_TEMP"
    parameters = df[[c.PARAMETER]].drop_duplicates()
    parameters[[_PARAMETER_NAME_TEMP, c.INDEX]] = (
        parameters[c.PARAMETER].str.replace("]", "", regex=False).str.split("[", expand=True)
    )

    df = df.merge(parameters).drop(columns=[c.PARAMETER]).rename(columns={_PARAMETER_NAME_TEMP: c.PARAMETER})

    out: dict[str, DataFrame] = {}

    for parameter in df[c.PARAMETER].unique():
        current_df = df[df[c.PARAMETER] == parameter].drop(columns=[c.PARAMETER])
        current_df[c.INDEX] = current_df[c.INDEX].fillna("-1")
        try:
            current_df[c.INDEX] = current_df[c.INDEX].astype(int)
        except ValueError:
            pass
        current_df = current_df.sort_values(c.INDEX)

        if (
            mapping_tables
            and dimensionality_mapping
            and parameter in dimensionality_mapping
            and dimensionality_mapping[parameter] != "UNIVARIATE"
        ):
            dimensionality = dimensionality_mapping[parameter]
            current_mapping_table = mapping_tables[dimensionality]
            current_df = current_df.merge(
                current_mapping_table,
                left_on=[c.INDEX],
                right_on=[get_encoded(dimensionality)],
            ).drop(columns=[get_encoded(dimensionality), c.INDEX])

        else:
            current_df = current_df.drop(columns=[c.INDEX])

        current_df[c.VALUE] = np.round(current_df[c.VALUE], 3)
        current_df = current_df.drop(columns="divergent__")
        current_df = cast_to_efficient_dtypes(current_df)

        out.update({parameter: current_df})

    return out


def standardise_column(df: DataFrame, column_to_standardise: str, by_columns: Union[str, list[str]]) -> Series:
    """Standards a column to have mean = 0 and std = 1, optionally by a group"""

    if by_columns:
        df[column_to_standardise] -= df.groupby(by_columns)[column_to_standardise].transform("mean")
        df[column_to_standardise] /= df.groupby(by_columns)[column_to_standardise].transform("std")
    else:
        df[column_to_standardise] -= df[column_to_standardise].mean()
        df[column_to_standardise] /= df[column_to_standardise].std()

    return df[column_to_standardise]


def validate_input(stan_input):
    for key, data in stan_input.items():
        if type(data) in [pd.DataFrame, pd.Series]:
            data_new = data.to_numpy()
        else:
            data_new = np.asarray(data)

        try:
            if not np.isfinite(data_new).all():
                raise ValueError(f"Nan or inf in {key} in Stan input")
        except TypeError:
            raise ValueError(f"Stan input {key} is not a supported type but instead {type(data)}")


def sample_stan_model(
    stan_settings: Config,
    stan_file: str,
    stan_input: dict[str, Any],
    force_compile: bool = False,
) -> CmdStanMCMC:
    """Compiles if needed (otherwise will use cache) then samples

    Cmdstan has pre built caching functionality so if the stan file hasn't changed, it will
    use an already precompiled file. The compiled file will by saved at the same place.
    It is very important that this isn't committed or moved to other machine, since compiled
    version will depend on the machine

    :param stan_settings: all settings sampling
    :param stan_file: which file to run
    :param stan_input: all input
    :return: fitted model
    """
    model = CmdStanModel(stan_file=stan_file, force_compile=force_compile)

    validate_input(stan_input)

    fit = cache(model.sample)(stan_input, **stan_settings.settings)
    logging.debug(fit.diagnose())
    return fit


@cache
def create_rhat_table(stan_output: CmdStanMCMC) -> DataFrame:
    """Creates a table that summarizes Rhat"""
    return stan_output.summary().dropna().sort_values("R_hat", ascending=False)


def create_mcmc_correlation(
    formatted_stan_output_by_parameter: dict[str, DataFrame],
    correlation_stan_plots: Config,
    dimensionality_mapping: dict[str, str],
) -> DataFrame:
    """This is quite of a baby monster that needs to be refactored at some point. However it is
    not critical and is thus not highly prioritised.
    """

    output = {}
    for plot in correlation_stan_plots:
        options: list[dict[str, Any]] = [
            {
                "parameter": plot.parameter_1,
                "name": get_first(c.PARAMETER),
                "value": get_first(c.VALUE),
            },
            {
                "parameter": plot.parameter_2,
                "name": get_second(c.PARAMETER),
                "value": get_second(c.VALUE),
            },
        ]
        for parameter_number, option in enumerate(options):
            parameter = option["parameter"]

            if parameter in dimensionality_mapping:
                option["dimensionality"] = dimensionality_mapping[parameter]
            else:
                option["dimensionality"] = None

            data = formatted_stan_output_by_parameter[option["parameter"]].rename(
                columns={c.PARAMETER: option["name"], c.VALUE: option["value"]}
            )

            data[option["value"]] = standardise_column(data, option["value"], option["dimensionality"])

            if not option["dimensionality"]:
                data = data.drop(columns=[c.INDEX])

            if plot.parameter_1 == plot.parameter_2:
                data = data.rename(columns={option["dimensionality"]: get_first(option["dimensionality"])})

            data[f"{c.PARAMETER}_{parameter_number + 1}"] = parameter

            option["data"] = data

        data = options[0]["data"].merge(options[1]["data"])

        parameter_1_dimensionality = options[0]["dimensionality"]
        parameter_2_dimensionality = options[1]["dimensionality"]

        if plot.parameter_1 == plot.parameter_2:
            data = data[data[get_first(parameter_1_dimensionality)] != data[get_second(parameter_2_dimensionality)]]

        data[c.CORRELATION] = data[get_first(c.VALUE)] * data[get_second(c.VALUE)]

        if plot.parameter_1 == plot.parameter_2:
            index_columns = [
                get_first(parameter_1_dimensionality),
                get_second(parameter_2_dimensionality),
            ]

        else:
            index_columns = get_unique_list(
                [
                    parameter
                    for parameter in [
                        parameter_1_dimensionality,
                        parameter_2_dimensionality,
                    ]
                    if parameter
                ]
            )

        output[plot.parameter_1 + "_" + plot.parameter_2] = data.groupby(
            [get_first(c.PARAMETER), get_second(c.PARAMETER)] + index_columns,
            as_index=False,
        )[c.CORRELATION].mean()

    _ABSOLUTE_CORRELATION = "ABSOLUTE_CORRELATION"
    return (
        pd.concat(
            [
                table.assign(
                    **{
                        c.PARAMETER: table_name,
                        _ABSOLUTE_CORRELATION: table[c.CORRELATION].abs(),
                    }
                )
                for table_name, table in output.items()
            ]
        )
        .sort_values(_ABSOLUTE_CORRELATION, ascending=False)
        .drop(columns=[_ABSOLUTE_CORRELATION])
    )
