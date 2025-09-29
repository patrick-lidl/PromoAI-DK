from functools import reduce
from typing import Optional

import numpy as np
import pandas as pd
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.utils import convert_bulk_str_to_int, get_salary_week


def fill_missing_value_with_generic(
    data: DataFrame,
    item_value: DataFrame,
    generic_value: DataFrame,
):
    items_without_value = (
        data[[c.CATEGORY_2, c.SRC_ORIG_ITEM_NR]]
        .drop_duplicates()
        .merge(item_value[[c.SRC_ORIG_ITEM_NR]].drop_duplicates().assign(EXCLUDE=1), how="left")
        .query("EXCLUDE !=1")
        .drop(columns="EXCLUDE")
    )

    out = pd.concat(
        # m:m since item on left and draws on right
        [item_value, items_without_value.merge(generic_value, on=c.CATEGORY_2, how="inner", validate="m:m")]
    )

    return out[[c.SRC_ORIG_ITEM_NR, c.DRAWS, c.VALUE]]


def aggregate_to_quantiles(
    out_data: DataFrame, predict_quantiles: bool, lower_interval: float, upper_interval: float
) -> DataFrame:
    out_data = (
        out_data.groupby([c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE])[[c.UPLIFT, c.PURCHASES_PROMO, c.BASELINE]]
        .quantile([lower_interval, 0.5, upper_interval] if predict_quantiles else [0.5])  # type: ignore
        .reset_index()
    )
    return out_data.rename(columns={[column for column in out_data.columns if "level_" in column][0]: c.QUANTILE})


def cap_prediction_by_campaign_amount(df: DataFrame) -> DataFrame:
    if c.CAMPAIGN_AMOUNT in df.columns:
        df[c.PURCHASES_PROMO] = df[c.PURCHASES_PROMO].where(
            df[c.CAMPAIGN_AMOUNT] == 0, df[[c.PURCHASES_PROMO, c.CAMPAIGN_AMOUNT]].min(axis=1)
        )
    return df


def predict(
    df: DataFrame,
    product_promo_elasticity: DataFrame,
    lp_product_promo_elasticity_deflection: DataFrame,
    lp_product_promo_elasticity_intercept_deflection: DataFrame,
    generic_elasticity: DataFrame,
    product_promo_elasticity_intercept: DataFrame,
    generic_intercept: DataFrame,
    lp_generic_intercept: DataFrame,
    lp_generic_elasticity: DataFrame,
    binary_feature_parameters: DataFrame,
    thresholds_parameters: DataFrame,
    baseline_demand: DataFrame,
    non_promo_price_in_out: DataFrame,
    non_linearity: DataFrame,
    promo_potential_purchases_curve_by_category_days: DataFrame,
    saturation_effect: DataFrame,
    cap_by_apt_amount: bool = True,
    predict_quantiles: bool = False,
    lower_interval: float = 0.1,
    upper_interval: float = 0.9,
    pooling_config: dict[str, dict[str, str]] | None = None,
    censor_uplift_threshold: float | None = None,  # set to 1 if you want at least positive uplift
    historical_context: Optional[DataFrame] = None,
) -> DataFrame:
    thresholds_parameters.columns = [
        int(column) if isinstance(column, str) and column.isdigit() else column
        for column in thresholds_parameters.columns  # type: ignore
    ]
    psychological_thresholds = [column for column in thresholds_parameters.columns if type(column) is int]
    binary_features = [
        column.split("_parameter")[0] for column in binary_feature_parameters.columns if "parameter" in column
    ]

    # Temporary change to guarantee backwards compatibility for both, string and int type item nr
    # Since this updates the input dfs by reference, the predict function should speed up
    # after first usage, if type has to be converted from int to str
    # If type has to be converted for "df" here, re-convert before returning the df
    df_has_item_nr_type_conv = convert_bulk_str_to_int(
        [
            df,
            baseline_demand,
            product_promo_elasticity,
            product_promo_elasticity_intercept,
            lp_product_promo_elasticity_deflection,
            lp_product_promo_elasticity_intercept_deflection,
            non_promo_price_in_out,
        ],
        [c.SRC_ORIG_ITEM_NR],
    )[0][c.SRC_ORIG_ITEM_NR]  # check if there was a type conversion in the first object ("df") for the item nr col

    def category_2_pooling(df: DataFrame, pooling_config: dict[str, dict[str, str]] | None) -> DataFrame:
        """Replace values in CATEGORY_2 column, based on pooling map"""

        if pooling_config and (pooling_map := pooling_config.get(c.CATEGORY_2, None)):
            df[c.CATEGORY_2] = df[c.CATEGORY_2].replace(pooling_map)
            return df

        return df

    def create_elasticity_intercept(df: DataFrame) -> DataFrame:
        def _merge_elasticities(dfs: list[DataFrame], **merge_kwargs) -> DataFrame:
            if not dfs:
                raise ValueError("The list of DataFrames is empty.")
            return reduce(lambda left, right: left.merge(right, **merge_kwargs), dfs)

        def _rename_elasticity_dfs(dfs: list[DataFrame], mappings: list[dict[str, str]]) -> list[DataFrame]:
            if len(dfs) != len(mappings):
                raise ValueError("len dfs not equal to len mappings")
            return [df.rename(columns=mapping) for df, mapping in zip(dfs, mappings)]

        def _generic_filter(df: DataFrame, category: str, item: int) -> DataFrame:
            return df[df[c.CATEGORY_2] == category].assign(**{c.SRC_ORIG_ITEM_NR: item}).drop(columns=[c.CATEGORY_2])

        def _individual_filter(df: DataFrame, item: int) -> DataFrame:
            return df[df[c.SRC_ORIG_ITEM_NR] == item]

        # Single Item Case
        if df[c.SRC_ORIG_ITEM_NR].nunique() == 1:
            item = df[c.SRC_ORIG_ITEM_NR].iloc[0]
            product_category = df[c.CATEGORY_2].iloc[0]
            if item in product_promo_elasticity[c.SRC_ORIG_ITEM_NR].values:
                elasticity = _individual_filter(product_promo_elasticity, item)
                intercept = _individual_filter(product_promo_elasticity_intercept, item)
                lp_elasticity = _individual_filter(lp_product_promo_elasticity_deflection, item)
                lp_intercept = _individual_filter(lp_product_promo_elasticity_intercept_deflection, item)

            else:
                elasticity = _generic_filter(generic_elasticity, product_category, item)
                intercept = _generic_filter(generic_intercept, product_category, item)
                lp_elasticity = _generic_filter(lp_generic_elasticity, product_category, item)
                lp_intercept = _generic_filter(lp_generic_intercept, product_category, item)

        # Multi Item Case
        else:
            elasticity = fill_missing_value_with_generic(df, product_promo_elasticity, generic_elasticity)
            intercept = fill_missing_value_with_generic(df, product_promo_elasticity_intercept, generic_intercept)
            lp_elasticity = fill_missing_value_with_generic(
                df, lp_product_promo_elasticity_deflection, lp_generic_elasticity
            )
            lp_intercept = fill_missing_value_with_generic(
                df, lp_product_promo_elasticity_intercept_deflection, lp_generic_intercept
            )

        elasticity, intercept, lp_elasticity, lp_intercept = _rename_elasticity_dfs(
            [elasticity, intercept, lp_elasticity, lp_intercept],
            mappings=[
                {c.VALUE: x}
                for x in [c.ELASTICITY, c.INTERCEPT, c.ELASTICITY_LP_DEFLECTION, c.ELASTICITY_INTERCEPT_LP_DEFLECTION]
            ],
        )

        elasticity_intercept = _merge_elasticities(
            [elasticity, intercept, lp_elasticity, lp_intercept],
            on=[c.SRC_ORIG_ITEM_NR, c.DRAWS],
            how="inner",
            validate="1:1",
        )

        return elasticity_intercept

    def create_binary_features(df: DataFrame) -> DataFrame:
        df = df.merge(binary_feature_parameters, how="cross")

        df[c.SALARY_WEEK] = get_salary_week(df[c.DATE])

        df[c.BINARY_FEATURES] = 0
        for feature in binary_features:
            df[c.BINARY_FEATURES] += df[feature].astype(int) * df[feature + "_parameter"]

        return df[[c.DATE, c.SRC_ORIG_ITEM_NR, c.DRAWS, c.BINARY_FEATURES]].drop_duplicates()

    def create_thresholds(df: DataFrame) -> DataFrame:
        out = df[[c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE, c.PRICE]].merge(thresholds_parameters, how="cross")

        out[c.PSYCHOLOGICAL_THRESHOLD_VALUE] = 0

        for threshold in psychological_thresholds:
            condition = (threshold <= out[c.PRICE]) & (threshold > out[c.PROMO_PRICE])
            out[c.PSYCHOLOGICAL_THRESHOLD_VALUE] += condition * out[threshold]

        return out[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PROMO_PRICE, c.DRAWS, c.PSYCHOLOGICAL_THRESHOLD_VALUE]]

    def calculate_saturation_factor(df: DataFrame, historical_context: Optional[DataFrame] = None) -> DataFrame:
        df_out = df.copy()

        if historical_context is not None:
            historical_context[c.DATE] = pd.to_datetime(historical_context[c.DATE])
            last_promo_historical = (
                historical_context[historical_context[c.IS_PROMO]]
                .groupby(c.SRC_ORIG_ITEM_NR)[c.DATE]
                .max()
                .rename("last_promo_date")
            )
            df_out = df_out.merge(last_promo_historical, on=c.SRC_ORIG_ITEM_NR, how="left")
        else:
            df_out["last_promo_date"] = np.where(df_out[c.IS_PROMO], df_out[c.DATE], pd.NaT)

        df_out = df_out.sort_values([c.SRC_ORIG_ITEM_NR, c.DATE])
        df_out["last_promo_date"] = df_out.groupby(c.SRC_ORIG_ITEM_NR)["last_promo_date"].ffill()
        df_out["last_promo_date"] = pd.to_datetime(df_out["last_promo_date"])
        valid_dates_mask = df_out["last_promo_date"].notna()
        df_out["DAYS_SINCE_LAST_CAMPAIGN"] = np.nan
        df_out.loc[valid_dates_mask, "DAYS_SINCE_LAST_CAMPAIGN"] = (
            df_out.loc[valid_dates_mask, c.DATE] - df_out.loc[valid_dates_mask, "last_promo_date"]
        ).dt.days
        df_out[c.SHELFLIFE_STORE] = df_out.groupby(c.CATEGORY_2)[c.SHELFLIFE_STORE].transform(
            lambda x: x.fillna(x.median())
        )
        df_out["SATURATION_FACTOR"] = (
            (1 - (df_out["DAYS_SINCE_LAST_CAMPAIGN"] / df_out[c.SHELFLIFE_STORE])).fillna(0).clip(0, 1)
        )

        return df_out.drop(columns=["last_promo_date", "DAYS_SINCE_LAST_CAMPAIGN"])

    def create_saturation_term(df: DataFrame) -> DataFrame:
        """Calculates the saturation term using the category-level effect."""

        merged_df = df.merge(saturation_effect, on=c.CATEGORY_2, how="left")

        merged_df["SATURATION_TERM"] = merged_df["SATURATION_FACTOR"] * merged_df[c.VALUE]

        return merged_df[[c.DATE, c.SRC_ORIG_ITEM_NR, c.DRAWS, "SATURATION_TERM"]]

    out = df.merge(baseline_demand, on=[c.SRC_ORIG_ITEM_NR, c.DATE], how="inner", validate="m:1")

    out = out.merge(
        non_promo_price_in_out[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PRICE]].rename(
            columns={c.PRICE: "THEORETICAL_BASE_PRICE"}
        ),
        on=[c.SRC_ORIG_ITEM_NR, c.DATE],
        how="left",
        validate="m:1",
    )

    out[c.PRICE] = out["THEORETICAL_BASE_PRICE"].fillna(out[c.PRICE])
    out = out.drop(columns="THEORETICAL_BASE_PRICE")

    out = category_2_pooling(df=out, pooling_config=pooling_config)

    df = calculate_saturation_factor(df, historical_context)

    tables = [
        func(df)
        for func in (create_thresholds, create_binary_features, create_elasticity_intercept, create_saturation_term)
    ]

    for table in tables:
        out = out.merge(
            table,
            on=list(set(out.columns) & set(table.columns) & set([c.DATE, c.SRC_ORIG_ITEM_NR, c.DRAWS, c.PROMO_PRICE])),
            how="inner",
        )

    is_lp_promo = (~out[c.LIDL_PLUS_CATEGORY].isna()).astype(int)
    out[c.UPLIFT] = np.exp(
        out[c.PSYCHOLOGICAL_THRESHOLD_VALUE]
        + out[c.BINARY_FEATURES]
        + out[c.INTERCEPT]
        + out[c.ELASTICITY_INTERCEPT_LP_DEFLECTION] * is_lp_promo
        + (out[c.ELASTICITY] + out[c.ELASTICITY_LP_DEFLECTION] * is_lp_promo)
        * np.arcsinh(non_linearity.iloc[0, 0] * np.log(out[c.PROMO_PRICE] / out[c.PRICE]))
        / non_linearity.iloc[0, 0]  # type: ignore
        + out["SATURATION_TERM"]
    )

    out = out.merge(
        promo_potential_purchases_curve_by_category_days,
        on=[c.CATEGORY_2, c.START_DAY, c.END_DAY],
        how="left",
        validate="m:1",
    )
    out[c.UPLIFT] = 1 + (out[c.UPLIFT] - 1) * out[c.CURVE].abs()

    if censor_uplift_threshold is not None:
        out[c.UPLIFT] = out[c.UPLIFT].clip(lower=censor_uplift_threshold)

    out[c.PURCHASES_PROMO] = out[c.BASELINE] * out[c.UPLIFT]

    if cap_by_apt_amount:
        out = cap_prediction_by_campaign_amount(out)
    out = aggregate_to_quantiles(out, predict_quantiles, lower_interval, upper_interval)

    out = out[[c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE, c.PURCHASES_PROMO, c.BASELINE, c.QUANTILE, c.UPLIFT]]

    if c.PURCHASES_PROMO in df.columns:
        out = out.rename(columns={c.PURCHASES_PROMO: c.PREDICTION})

    df = df.merge(out, on=[c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE], how="left")

    # ensure backwards compatibility with c.SRC_ORIG_ITEM_NR as string type
    if df_has_item_nr_type_conv:
        df[c.SRC_ORIG_ITEM_NR] = df[c.SRC_ORIG_ITEM_NR].astype(str)

    return df
