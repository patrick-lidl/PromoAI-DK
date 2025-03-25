import datetime
import logging
import os
from typing import Any

import pandas as pd
from pandas.core.api import DataFrame, Series, Timestamp

import promoai.columns as c
from promoai.constants import (
    DAYS_OF_WEEK,
    ISO_WEEK,
    ISO_YEAR,
    ISO_YEAR_WEEK_WEEK_INDICATION,
)


def get_unique_list(ls: list[Any]) -> list[Any]:
    return list(set(ls))


def full_union(*dfs: DataFrame) -> DataFrame:
    out = dfs[0].copy()
    _KEY = "_KEY"
    for df in dfs[1:]:
        out = out.assign(**{_KEY: 1}).merge(df.assign(**{_KEY: 1}), on=_KEY).drop(columns=_KEY)
    return out


def create_shell(
    df: DataFrame,
    id_columns: list[list[str]],
    value_columns: list[str],
    fillna: bool = True,
) -> DataFrame:
    out = df[id_columns[0]].drop_duplicates()
    for id in id_columns[1:]:
        out = full_union(out, df[id].drop_duplicates())

    out = out.merge(df, how="left")

    if fillna:
        out[value_columns] = out[value_columns].fillna(0)
    return out


def create_year_week_from_date(
    df: DataFrame, create_year_column: bool = True, create_week_column: bool = True
) -> DataFrame:
    small = df[[c.DATE]].drop_duplicates()

    if create_year_column:
        small[c.YEAR] = small[c.DATE].dt.strftime(ISO_YEAR).astype(int)

    if create_week_column:
        small[c.WEEK] = small[c.DATE].dt.strftime(ISO_WEEK).astype(int)
    small[c.YEAR_WEEK] = small[c.DATE].dt.strftime(ISO_YEAR_WEEK_WEEK_INDICATION)
    return df.drop(columns=[c.WEEK, c.YEAR, c.YEAR_WEEK], errors="ignore").merge(small, on=c.DATE, validate="m:1")


def change_day_to_monday(series: Series) -> Series:
    return pd.to_datetime(series.dt.strftime("%G%V") + "1", format="%G%V%w")


def get_salary_week(date: Series, salary_day: int = 25) -> Series:
    days = date.dt.day
    cond1 = days <= salary_day
    cond2 = (days + 6) >= salary_day

    return (cond1 & cond2).astype(int)


def get_child_subsidy_week(date: Series) -> Series:
    days = date.dt.day
    cond1 = days <= 20
    cond2 = (days + 6) >= 20

    return (cond1 & cond2).astype(int)


def get_monday_last_week():
    last_week = pd.Series(datetime.datetime.today() - datetime.timedelta(days=len(DAYS_OF_WEEK)))
    monday_last_week = change_day_to_monday(last_week).iloc[0]
    return monday_last_week


def get_train_date() -> Timestamp:
    if "TRAIN_DATE" in os.environ:
        return pd.to_datetime(os.environ[c.TRAIN_DATE])

    return get_monday_last_week()


def convert_year_week_to_date(date_dropdown: str) -> pd.Timestamp:
    """
    Converts a year-week string to a Pandas Timestamp object representing the first day of the corresponding week.

    Args:
        date_dropdown: A string in the format 'YYYY-WW', where 'YYYY' is the year and 'WW' is the week number.

    Returns:
        A Pandas Timestamp object representing the first day of the week corresponding to the input year-week string.
    """
    return pd.to_datetime(date_dropdown + "1", format="%G-%V%w")


def get_closest_value(ls: list[float], value: float) -> float:
    """Returns the closest value to value from ls"""

    closest_value = ls[0]
    for num in ls:
        if abs(num - value) < abs(closest_value - value):
            closest_value = num
    return closest_value


def make_columns_in_order(df: DataFrame, column_order: list[str]) -> DataFrame:
    """Makes the columns in order according to column order but allows for missing and extra columns"""
    existing_columns = [column for column in column_order if column in df.columns]
    non_existing_columns = [column for column in df.columns if column not in existing_columns]
    return df[existing_columns + non_existing_columns]


def make_weekly(df: DataFrame, id_variables: list[str], value_variables: list[str]) -> DataFrame:
    df_weekly = df.copy()
    df_weekly[c.DATE] = change_day_to_monday(df_weekly[c.DATE])
    df_weekly = df_weekly.groupby([c.DATE] + id_variables)[value_variables].sum().reset_index()
    return df_weekly


def cast_to_efficient_dtypes(df: DataFrame, cast_string_to_category=False) -> DataFrame:
    """
    Cast columns from the default dtypes to the most memory efficient dtypes possible.
    If new values introduced after this can't be represented by the set dtype, Python will automatically upcast.
    Note: cast_string_to_category will limit possible string operations and Snowflake doesn't support category dtype.
    """
    total_memory_usage_before = df.memory_usage(deep=True).sum()
    for col in df.columns:
        if df[col].dtype == "int64":
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif df[col].dtype == "float64":
            df[col] = pd.to_numeric(df[col], downcast="float")
        elif cast_string_to_category & (df[col].dtype == "object"):
            num_unique_values = len(df[col].unique())
            num_total_values = len(df[col])
            if num_unique_values / num_total_values < 0.5:  # category is more efficient for many repeated values
                df[col] = df[col].astype("category")
    total_memory_usage_after = df.memory_usage(deep=True).sum()
    megabytes_saved = round((total_memory_usage_before - total_memory_usage_after) / 1024**2, 2)
    logging.info(f"Reduced memory usage of df by {megabytes_saved} megabytes")
    return df


def create_mapping(column: str, df_to_encode: DataFrame, index_base: int = 1) -> DataFrame:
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
    :param index_base: to create zero / one-based index mappings
    :return: mapping table
    """

    mapping_table = df_to_encode[[column]].drop_duplicates().sort_values(by=column)
    mapping_table[get_encoded(column)] = range(index_base, len(mapping_table) + index_base)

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
