import logging
from functools import partial

import pandas as pd
from pandas.api.types import is_string_dtype
from pandas.core.api import DataFrame, Series

import promoai.columns as c
from promoai.constants import ISO_WEEK, ISO_YEAR, ISO_YEAR_WEEK_WEEK_INDICATION


def full_union(*dfs: DataFrame) -> DataFrame:
    out = dfs[0].copy()
    _KEY = "_KEY"
    for df in dfs[1:]:
        out = out.assign(**{_KEY: 1}).merge(df.assign(**{_KEY: 1}), on=_KEY).drop(columns=_KEY)
    return out


def change_day_to_monday(series: Series) -> Series:
    return pd.to_datetime(series.dt.strftime("%G%V") + "1", format="%G%V%w")


def get_salary_week(date: Series, salary_day: int = 25) -> Series:
    days = date.dt.day
    cond1 = days <= salary_day
    cond2 = (days + 6) >= salary_day

    return (cond1 & cond2).astype(int)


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


def create_mapping(column: str, df_to_encode: DataFrame, index_base: int = 0) -> DataFrame:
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


def convert_bulk_str_to_int(dfs: list[DataFrame], cols: list[str]) -> list[dict[str, bool]]:
    """
    This function by design only covers str to int conversion, to introduce as little
    overhead as possible (e.g. required for checking different types).
    If you require a generalized function, write a wrapper, but leave this function untouched.

    >>> df = pd.DataFrame({"a": ["1", "2", "3"]})
    >>> type_conv_idx = convert_bulk_str_to_int([df], ["a"])
    >>> print(df.dtypes)
    a    int64
    dtype: object

    >>> print(type_conv_idx)
    [{'a': True}]
    """

    return list(map(partial(convert_str_to_int, cols=cols), dfs))


def convert_str_to_int(df: DataFrame, cols: list[str]) -> dict[str, bool]:
    str_cols = [col for col in cols if is_string_dtype(df[col])]
    df[str_cols] = df[str_cols].astype(int)

    return {col: col in str_cols for col in cols}
