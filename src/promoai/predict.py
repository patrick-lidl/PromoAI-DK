from functools import reduce

import numpy as np
import pandas as pd
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.utils import full_union, get_salary_week


def fill_missing_value_with_generic(data: DataFrame, item_value: DataFrame, generic_value: DataFrame):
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
        .quantile([lower_interval, 0.5, upper_interval] if predict_quantiles else [0.5])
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
    predict_quantiles: bool = False,
    lower_interval: float = 0.1,
    upper_interval: float = 0.9,
) -> DataFrame:
    thresholds_parameters.columns = [
        int(column) if isinstance(column, str) and column.isdigit() else column
        for column in thresholds_parameters.columns  # type: ignore
    ]
    psychological_thresholds = [column for column in thresholds_parameters.columns if type(column) is int]
    binary_features = [
        column.split("_parameter")[0] for column in binary_feature_parameters.columns if "parameter" in column
    ]

    def create_elasticity_intercept(df: DataFrame) -> DataFrame:
        def _merge_elasticities(dfs: list[DataFrame], **merge_kwargs) -> DataFrame:
            if not dfs:
                raise ValueError("The list of DataFrames is empty.")
            return reduce(lambda left, right: left.merge(right, **merge_kwargs), dfs)

        if df[c.SRC_ORIG_ITEM_NR].nunique() == 1:
            item = df[c.SRC_ORIG_ITEM_NR].iloc[0]
            product_category = df[c.CATEGORY_2].iloc[0]
            if item in product_promo_elasticity[c.SRC_ORIG_ITEM_NR].unique():
                elasticity = product_promo_elasticity.query(f"{c.SRC_ORIG_ITEM_NR} == '{item}'")
                intercept = product_promo_elasticity_intercept.query(f"{c.SRC_ORIG_ITEM_NR} == '{item}'")
                lp_elasticity = lp_product_promo_elasticity_deflection.query(f"{c.SRC_ORIG_ITEM_NR} == '{item}'")
                lp_intercept = lp_product_promo_elasticity_intercept_deflection.query(
                    f"{c.SRC_ORIG_ITEM_NR} == '{item}'"
                )
            else:
                elasticity = (
                    generic_elasticity.query(f"{c.CATEGORY_2} == '{product_category}'")
                    .assign(**{c.SRC_ORIG_ITEM_NR: item})
                    .drop(columns=[c.CATEGORY_2])
                )
                intercept = (
                    generic_intercept.query(f"{c.CATEGORY_2} == '{product_category}'")
                    .assign(**{c.SRC_ORIG_ITEM_NR: item})
                    .drop(columns=[c.CATEGORY_2])
                )
                lp_elasticity = (
                    lp_generic_elasticity.query(f"{c.CATEGORY_2} == '{product_category}'")
                    .assign(**{c.SRC_ORIG_ITEM_NR: item})
                    .drop(columns=[c.CATEGORY_2])
                )
                lp_intercept = (
                    lp_generic_intercept.query(f"{c.CATEGORY_2} == '{product_category}'")
                    .assign(**{c.SRC_ORIG_ITEM_NR: item})
                    .drop(columns=[c.CATEGORY_2])
                )

        else:
            elasticity = fill_missing_value_with_generic(df, product_promo_elasticity, generic_elasticity)
            intercept = fill_missing_value_with_generic(df, product_promo_elasticity_intercept, generic_intercept)
            lp_elasticity = fill_missing_value_with_generic(
                df, lp_product_promo_elasticity_deflection, lp_generic_elasticity
            )
            lp_intercept = fill_missing_value_with_generic(
                df, lp_product_promo_elasticity_intercept_deflection, lp_generic_intercept
            )

        elasticity = elasticity.rename(columns={c.VALUE: c.ELASTICITY})
        intercept = intercept.rename(columns={c.VALUE: c.INTERCEPT})
        lp_elasticity = lp_elasticity.rename(columns={c.VALUE: c.ELASTICITY_LP_DEFLECTION})
        lp_intercept = lp_intercept.rename(columns={c.VALUE: c.ELASTICITY_INTERCEPT_LP_DEFLECTION})

        elasticity_intercept = _merge_elasticities(
            [elasticity, intercept, lp_elasticity, lp_intercept],
            on=[c.SRC_ORIG_ITEM_NR, c.DRAWS],
            how="inner",
            validate="1:1",
        )

        return elasticity_intercept

    def create_binary_features(df: DataFrame) -> DataFrame:
        df = full_union(df, binary_feature_parameters)

        df[c.SALARY_WEEK] = get_salary_week(df[c.DATE])

        df[c.BINARY_FEATURES] = 0
        for feature in binary_features:
            df[c.BINARY_FEATURES] += df[feature].astype(int) * df[feature + "_parameter"]

        return df[[c.DATE, c.SRC_ORIG_ITEM_NR, c.DRAWS, c.BINARY_FEATURES]].drop_duplicates()

    def create_thresholds(df: DataFrame) -> DataFrame:
        out = full_union(thresholds_parameters, df[[c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE, c.PRICE]])

        out[c.PSYCHOLOGICAL_THRESHOLD_VALUE] = 0

        for threshold in psychological_thresholds:
            condition = (threshold <= out[c.PRICE]) & (threshold > out[c.PROMO_PRICE])
            out[c.PSYCHOLOGICAL_THRESHOLD_VALUE] += condition * out[threshold]

        return out[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PROMO_PRICE, c.DRAWS, c.PSYCHOLOGICAL_THRESHOLD_VALUE]]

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

    tables = [func(df) for func in (create_thresholds, create_binary_features, create_elasticity_intercept)]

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
        / non_linearity.iloc[0, 0]
    )

    out = out.merge(
        promo_potential_purchases_curve_by_category_days,
        on=[c.CATEGORY_2, c.START_DAY, c.END_DAY],
        how="left",
        validate="m:1",
    )
    out[c.UPLIFT] = 1 + (out[c.UPLIFT] - 1) * out[c.CURVE].abs()

    out[c.PURCHASES_PROMO] = out[c.BASELINE] * out[c.UPLIFT]

    out = cap_prediction_by_campaign_amount(out)
    out = aggregate_to_quantiles(out, predict_quantiles, lower_interval, upper_interval)

    out = out[[c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE, c.PURCHASES_PROMO, c.BASELINE, c.QUANTILE, c.UPLIFT]]

    if c.PURCHASES_PROMO in df.columns:
        out = out.rename(columns={c.PURCHASES_PROMO: c.PREDICTION})

    return df.merge(out, on=[c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE], how="left")
