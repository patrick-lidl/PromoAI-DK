from pathlib import Path
from typing import Tuple, Union

import numpy as np
import pandas as pd
from pandas.core.api import DataFrame, Series

import promoai.utils.columns as c
from promoai.stan import (
    create_mapping,
    create_output_data_stan,
    create_rhat_table,
    encode_data,
    get_encoded,
    sample_stan_model,
)
from promoai.utils.constants import ASSORTMENT, IN_OUT
from promoai.utils.misc import full_union, get_salary_week


class PromoModel:
    """Contains methods for training and predicting PromoAI"""

    DIMENSIONALITY_MAPPING = {
        "real_demand": c.OBSERVATION,
        "baseline_demand": c.OBSERVATION,
        "product_promo_elasticity_modelled": c.SRC_ORIG_ITEM_NR,
        "product_promo_elasticity_modelled_intercept": c.SRC_ORIG_ITEM_NR,
        "product_promo_elasticity": c.SRC_ORIG_ITEM_NR,
        "product_promo_elasticity_intercept": c.SRC_ORIG_ITEM_NR,
        "sigma_sales": c.SRC_ORIG_ITEM_NR,
        "actual_promo_uplift": c.OBSERVATION,
        "thresholds_parameters_modelled": c.PSCYHOLOGICAL_THRESHOLD,
        "thresholds_parameters": c.PSCYHOLOGICAL_THRESHOLD,
        "binary_features": c.BINARY_FEATURES,
        "overall_promo_price_elasticity": c.CATEGORY_2,
        "generic_elasticity": c.CATEGORY_2,
        "generic_intercept": c.CATEGORY_2,
    }

    STAN_PATH = {
        ASSORTMENT: (Path(__file__).parent / "stan" / "promo_model.stan").__str__(),
        IN_OUT: (Path(__file__).parent / "stan" / "promo_model_in_out.stan").__str__(),
    }

    DAYS_IN_YEAR = 365

    def __init__(
        self,
        stan_settings: dict,
        priors: dict[str, float],
        prior_mean_by_feature: dict[str, float],
        prior_std_by_feature: dict[str, float],
        binary_features: list[str],
        exponential_decay: float,
        psychological_thresholds: list[float],
        value_to_round_to: float,
        category_to_pool_with_other_category: dict,
        promo_potential_purchases_curve_by_category_days: DataFrame,
        non_promo_price_in_out: DataFrame,
        **kwargs,
    ) -> None:
        self.stan_settings = stan_settings
        self.priors = priors
        self.prior_mean_by_feature = prior_mean_by_feature
        self.prior_std_by_feature = prior_std_by_feature
        self.binary_features = binary_features
        self.exponential_decay = exponential_decay
        self.psychological_thresholds = psychological_thresholds
        self.value_to_round_to = value_to_round_to
        self.category_to_pool_with_other_category = category_to_pool_with_other_category

        self.products_in_scope: list[str] = []

        self.promo_potential_purchases_curve_by_category_days = promo_potential_purchases_curve_by_category_days
        self.non_promo_price_in_out = non_promo_price_in_out

    def prepare_data(self, baseline_demand: DataFrame, preprocessed_data: DataFrame) -> DataFrame:
        """Prepare data for training by filtering and merging with baseline_demand as well as calculating features"""

        self.baseline_demand = baseline_demand
        df = preprocessed_data.copy()
        df = df[df[c.PURCHASES_PROMO] > 250]

        df = df.merge(baseline_demand, on=[c.SRC_ORIG_ITEM_NR, c.DATE], how="left", validate="1:1")

        df[c.PROMO_DEPTH] = df[c.PROMO_PRICE] / df[c.PRICE]

        df = self.calculate_uplift_training(df)

        df = df[df[c.UPLIFT] > 0]
        df = self._add_psychological_thresholds(df)
        df[c.OBSERVATION] = df[c.SRC_ORIG_ITEM_NR] + "_" + df[c.DATE].astype(str)
        return df

    def train(self, input_df: DataFrame) -> Tuple[dict[str, dict[str, DataFrame]], dict[str, DataFrame]]:
        output_by_category: dict[str, dict[str, DataFrame]] = {}
        rhat_by_category: dict[str, DataFrame] = {}

        # Pooling is necessary because price elasticities are only calculated for categories in assortment
        input_df[c.CATEGORY_2] = input_df[c.CATEGORY_2].replace(self.category_to_pool_with_other_category)

        for category in [ASSORTMENT, IN_OUT]:
            df = input_df[input_df[c.CATEGORY_1] == category]

            if df.empty:
                continue

            mapping_tables = self.create_all_mappings(df)
            df = encode_data(df, mapping_tables)

            if category == ASSORTMENT:
                self.product_categories_assortment = (
                    df[[get_encoded(c.CATEGORY_2), c.CATEGORY_2]]
                    .drop_duplicates()
                    .sort_values(get_encoded(c.CATEGORY_2))[c.CATEGORY_2]
                    .unique()
                )
                stan_input = self.get_stan_input_assortment(df, mapping_tables)
            elif category == IN_OUT:
                stan_input = self.get_stan_input_in_out(df, mapping_tables, output_by_category[ASSORTMENT])
            else:
                raise NotImplementedError

            stan_output = sample_stan_model(
                stan_settings=self.stan_settings,
                stan_file=self.STAN_PATH[category],
                stan_input=stan_input,
                force_compile=True,
            )

            output_by_category[category] = create_output_data_stan(
                stan_output, self.DIMENSIONALITY_MAPPING, mapping_tables
            )

            rhat_by_category[category] = create_rhat_table(stan_output)

            self.products_in_scope += list(df[c.SRC_ORIG_ITEM_NR].unique())

        return output_by_category, rhat_by_category

    def calculate_uplift_training(self, df: DataFrame) -> DataFrame:
        """Calculates the assortment for training data"""

        # adjust for when promotion is not during full week
        # we use potential purchases but cap it at twice the number of purchases to avoid extreme values
        df = df.merge(
            self.promo_potential_purchases_curve_by_category_days,
            on=[c.CATEGORY_2, c.START_DAY, c.END_DAY],
            how="left",
            validate="m:1",
        )
        df[c.UPLIFT] = df[c.POTENTIAL_PURCHASES] / (df[c.BASELINE] * df[c.CURVE])

        return df

    def get_stan_input_assortment(
        self, df: DataFrame, mapping_tables: dict[str, DataFrame]
    ) -> dict[str, Union[int, list, float, Series, DataFrame]]:
        return {
            **self.priors,
            "PRODUCT_TO_PRODUCT_CATEGORY": list(
                df.sort_values(get_encoded(c.SRC_ORIG_ITEM_NR)).drop_duplicates(subset=c.SRC_ORIG_ITEM_NR)[
                    get_encoded(c.CATEGORY_2)
                ]
            ),
            "NUMBER_OF_PRODUCT_CATEGORIES": df[c.CATEGORY_2].nunique(),
            "LOG_UPLIFT": np.log(df[c.UPLIFT]),
            "OBSERVATION_TO_PRODUCT": df[get_encoded(c.SRC_ORIG_ITEM_NR)],
            "NUMBER_OF_OBSERVATIONS": len(df),
            "NUMBER_OF_PRODUCTS": len(mapping_tables[c.SRC_ORIG_ITEM_NR]),
            "LOG_PROMO_DEPTH": np.log(df[c.PROMO_DEPTH]),
            "PSCYCHOLOGICAL_THRESHOLDS": df[self.psychological_thresholds],  # type:ignore
            "NUMBER_OF_THRESHOLDS": len(self.psychological_thresholds),
            "NUMBER_OF_BINARY_FEATURES": len(self.binary_features),
            "BINARY_FEATURES_MEAN": [self.prior_mean_by_feature[feature] for feature in self.binary_features],
            "BINARY_FEATURES_SD": [self.prior_std_by_feature[feature] for feature in self.binary_features],
            "BINARY_FEATURE_COVARIATES": df[self.binary_features].fillna(0).astype(int),
            "WEIGHT": self.exponential_decay ** ((df[c.DATE].max() - df[c.DATE]).dt.days / self.DAYS_IN_YEAR),
        }

    def get_stan_input_in_out(
        self,
        df: DataFrame,
        mapping_tables: dict[str, DataFrame],
        output_by_parameter_assortment: dict[str, DataFrame],
    ) -> dict[str, Union[int, list, float, Series, DataFrame]]:
        # simplified products are in/out with just one observation, which means that it is impossible to estimate
        # an uplift, and are handled differently

        def _get_value_assortment(parameter: str) -> Union[list, float]:
            """
            Handles multivariate vs univariate case of parameter
            """
            df: DataFrame = output_by_parameter_assortment[parameter]
            index_columns = [column for column in df.columns if column not in [c.DRAWS, c.VALUE]]
            if len(index_columns) == 0:
                return df["VALUE"].median()
            if len(index_columns) == 1:
                return df.sort_values(index_columns[0]).groupby(index_columns)["VALUE"].median().tolist()
            else:
                raise NotImplementedError

        def _get_value_in_out_categories(parameter: str, df: DataFrame) -> list[float]:
            """
            Adjusts outputs from assortment to the In & Out product categories
            """
            assortment_categories_values = dict(
                zip(self.product_categories_assortment, _get_value_assortment(parameter))  # type:ignore
            )
            in_out_categories_values = {
                category: assortment_categories_values[category]
                for category in df.sort_values(get_encoded(c.CATEGORY_2))[c.CATEGORY_2].unique()
            }
            return list(in_out_categories_values.values())

        return (
            self.get_stan_input_assortment(df, mapping_tables)
            | {
                "INTERCEPT_MEAN": np.log(df.groupby(c.SRC_ORIG_ITEM_NR)[c.UPLIFT].mean() / 5),
                "IS_SIMPLIFIED": (
                    df.groupby([get_encoded(c.SRC_ORIG_ITEM_NR)])[c.OBSERVATION].size().sort_index() == 1
                ).astype(float),
            }
            | {
                parameter.upper(): _get_value_assortment(parameter)
                for parameter in [
                    "promo_price_sigma",
                    "non_linearity",
                    "sigma",
                    "thresholds_parameters",
                    "binary_features",
                ]
            }
            | {
                parameter.upper(): _get_value_in_out_categories(parameter, df)
                for parameter in [
                    "overall_promo_price_elasticity",
                    "generic_elasticity",
                ]
            }
        )

    def _add_psychological_thresholds(self, df: DataFrame) -> DataFrame:
        for threshold in self.psychological_thresholds:
            df[threshold] = ((df[c.PRICE] >= threshold) & (df[c.PROMO_PRICE] < threshold)).astype(int)  # type:ignore

        return df

    def create_all_mappings(self, df: DataFrame) -> dict[str, DataFrame]:
        """Creates all the mapping tables

        The required mapping tables are all columns that should be encoded,
        but also the features psychological thresholds and binary features
        """

        mapping_tables = {
            column: create_mapping(column, df) for column in [c.DATE, c.SRC_ORIG_ITEM_NR, c.OBSERVATION, c.CATEGORY_2]
        }

        for column_name, ls in (
            (c.PSCYHOLOGICAL_THRESHOLD, self.psychological_thresholds),
            (c.BINARY_FEATURES, self.binary_features),
        ):
            current_mapping_table = pd.Series(data=ls, name=column_name).to_frame()  # type:ignore
            current_mapping_table[get_encoded(column_name)] = range(1, len(ls) + 1)  # type:ignore
            mapping_tables.update({column_name: current_mapping_table})

        return mapping_tables

    def create_possible_prices(self, default_price, min_promo=0, max_promo=0.5, max_number_of_promo_steps=50):
        discounts = pd.DataFrame(
            data=np.linspace(min_promo, max_promo, max_number_of_promo_steps),
            columns=[c.PROMO_DEPTH],
        )

        data = full_union(default_price, discounts)

        data[c.PROMO_PRICE] = data[c.PRICE] * (1 - data[c.PROMO_DEPTH])
        data[c.PROMO_PRICE] = self._round_prices(data[c.PROMO_PRICE])
        data = data.drop_duplicates(subset=c.PROMO_PRICE)

        return data

    def _round_prices(self, series: pd.Series) -> pd.Series:
        return (series + self.value_to_round_to).round() - self.value_to_round_to

    def prepare_parameters_for_prediction(self, output_by_parameter_by_category) -> None:
        output_by_parameter = {
            parameter: (
                pd.concat([data, output_by_parameter_by_category[IN_OUT][parameter]])
                if parameter in ["product_promo_elasticity", "product_promo_elasticity_intercept"]
                else data
            )
            for parameter, data in output_by_parameter_by_category[ASSORTMENT].items()
        }

        self.thresholds_parameters = (
            output_by_parameter["thresholds_parameters"][[c.VALUE, c.DRAWS, c.PSCYHOLOGICAL_THRESHOLD]]
            .rename(columns={c.VALUE: c.PSCYHOLOGICAL_THRESHOLD_VALUE})
            .pivot(
                index=c.DRAWS,
                columns=c.PSCYHOLOGICAL_THRESHOLD,
                values=c.PSCYHOLOGICAL_THRESHOLD_VALUE,
            )
            .reset_index()
        )

        self.binary_feature_parameters = output_by_parameter["binary_features"].pivot(
            index=c.DRAWS, columns=c.BINARY_FEATURES, values=c.VALUE
        )
        self.binary_feature_parameters.columns = [f"{column}_parameter" for column in self.binary_feature_parameters]
        self.binary_feature_parameters = self.binary_feature_parameters.reset_index()

        self.product_promo_elasticity = output_by_parameter["product_promo_elasticity"].copy()
        self.generic_elasticity = output_by_parameter["generic_elasticity"].copy()
        self.product_promo_elasticity_intercept = output_by_parameter["product_promo_elasticity_intercept"].copy()
        self.generic_intercept = output_by_parameter["generic_intercept"].copy()

        # instead of saving whole dataframe we just save a value since it should be uncorrelated with each product
        self.non_linearity = output_by_parameter["non_linearity"]["VALUE"].median()

        uncertainty_by_item = self.product_promo_elasticity.groupby(c.SRC_ORIG_ITEM_NR)["VALUE"].std().reset_index()
        uncertainty_by_item["UNCERTAINITY"] = np.where(
            uncertainty_by_item[c.VALUE] > 1.4,
            "High",
            np.where(uncertainty_by_item[c.VALUE] > 0.7, "Medium", "Low"),
        )
        self.uncertainty_by_item = uncertainty_by_item.set_index(c.SRC_ORIG_ITEM_NR)["UNCERTAINITY"].to_dict()

    def create_elasticity_intercept(self, df: DataFrame) -> DataFrame:
        if df[c.SRC_ORIG_ITEM_NR].nunique() == 1:
            item = df[c.SRC_ORIG_ITEM_NR].iloc[0]
            product_category = df[c.CATEGORY_2].iloc[0]
            if item in self.product_promo_elasticity[c.SRC_ORIG_ITEM_NR].unique():
                elasticity = self.product_promo_elasticity.query(f"{c.SRC_ORIG_ITEM_NR} == '{item}'")
                intercept = self.product_promo_elasticity_intercept.query(f"{c.SRC_ORIG_ITEM_NR} == '{item}'")
            else:
                elasticity = self.generic_elasticity.query(f"{c.CATEGORY_2} == '{product_category}'").assign(
                    **{c.SRC_ORIG_ITEM_NR: item}
                )
                intercept = self.generic_intercept.query(f"{c.CATEGORY_2} == '{product_category}'").assign(
                    **{c.SRC_ORIG_ITEM_NR: item}
                )

        else:
            elasticity = self.fill_missing_value_with_generic(
                df, self.product_promo_elasticity, self.generic_elasticity
            )
            intercept = self.fill_missing_value_with_generic(
                df, self.product_promo_elasticity_intercept, self.generic_intercept
            )

        elasticity = elasticity.rename(columns={c.VALUE: c.ELASTICITY})
        intercept = intercept.rename(columns={c.VALUE: c.INTERCEPT})

        return elasticity.merge(intercept, on=[c.SRC_ORIG_ITEM_NR, c.DRAWS], how="inner", validate="1:1")

    def predict(
        self,
        df: DataFrame,
        predict_quantiles: bool = False,
        lower_interval: float = 0.1,
        upper_interval: float = 0.9,
    ) -> DataFrame:
        out = df.merge(
            self.baseline_demand,
            on=[c.SRC_ORIG_ITEM_NR, c.DATE],
            how="inner",
            validate="m:1",
        )

        out = out.merge(
            self.non_promo_price_in_out[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PRICE]].rename(
                columns={c.PRICE: "THEORETICAL_BASE_PRICE"}
            ),
            on=[c.SRC_ORIG_ITEM_NR, c.DATE],
            how="left",
            validate="m:1",
        )

        out[c.PRICE] = out["THEORETICAL_BASE_PRICE"].fillna(out[c.PRICE])

        out[[c.CATEGORY_1, c.PROMO_PRICE, c.PRICE, "THEORETICAL_BASE_PRICE"]]
        out = out.drop(columns="THEORETICAL_BASE_PRICE")

        tables = [
            method(df)
            for method in (
                self.create_thresholds,
                self.create_binary_features,
                self.create_elasticity_intercept,
            )
        ]

        for table in tables:
            out = out.merge(
                table,
                on=list(
                    set(out.columns) & set(table.columns) & set([c.DATE, c.SRC_ORIG_ITEM_NR, c.DRAWS, c.PROMO_PRICE])
                ),
                how="inner",
            )

        out[c.UPLIFT] = np.exp(
            out[c.PSCYHOLOGICAL_THRESHOLD_VALUE]
            + out[c.BINARY_FEATURES]
            + out[c.INTERCEPT]
            + out[c.ELASTICITY]
            * np.arcsinh(self.non_linearity * np.log(out[c.PROMO_PRICE] / out[c.PRICE]))
            / self.non_linearity
        )

        out = out.merge(
            self.promo_potential_purchases_curve_by_category_days,
            on=[c.CATEGORY_2, c.START_DAY, c.END_DAY],
            how="left",
            validate="m:1",
        )
        out[c.UPLIFT] = 1 + (out[c.UPLIFT] - 1) * out[c.CURVE].abs()

        out[c.PURCHASES_PROMO] = out[c.BASELINE] * out[c.UPLIFT]

        out = self.cap_prediction_by_campaign_amount(out)
        out = self.aggregate_to_quantiles(out, predict_quantiles, lower_interval, upper_interval)

        out = out[
            [
                c.DATE,
                c.SRC_ORIG_ITEM_NR,
                c.PROMO_PRICE,
                c.PURCHASES_PROMO,
                c.BASELINE,
                c.QUANTILE,
                c.UPLIFT,
            ]
        ]

        if c.PURCHASES_PROMO in df.columns:
            out = out.rename(columns={c.PURCHASES_PROMO: c.PREDICTION})

        return df.merge(out, on=[c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE], how="left")

    def aggregate_to_quantiles(
        self,
        out_data: DataFrame,
        predict_quantiles: bool,
        lower_interval: float,
        upper_interval: float,
    ) -> DataFrame:
        out_data = (
            out_data.groupby([c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE])[[c.UPLIFT, c.PURCHASES_PROMO, c.BASELINE]]
            .quantile([lower_interval, 0.5, upper_interval] if predict_quantiles else [0.5])
            .reset_index()
        )
        return out_data.rename(columns={[column for column in out_data.columns if "level_" in column][0]: c.QUANTILE})

    def cap_prediction_by_campaign_amount(self, df: DataFrame) -> DataFrame:
        if c.CAMPAIGN_AMOUNT in df.columns:
            df[c.PURCHASES_PROMO] = df[c.PURCHASES_PROMO].where(
                df[c.CAMPAIGN_AMOUNT] == 0,
                df[[c.PURCHASES_PROMO, c.CAMPAIGN_AMOUNT]].min(axis=1),
            )
        return df

    def create_binary_features(self, df: DataFrame) -> DataFrame:
        df = full_union(df, self.binary_feature_parameters)

        df[c.SALARY_WEEK] = get_salary_week(df[c.DATE])

        df[c.BINARY_FEATURES] = 0
        for feature in self.binary_features:
            df[c.BINARY_FEATURES] += df[feature].astype(int) * df[feature + "_parameter"]

        return df[[c.DATE, c.SRC_ORIG_ITEM_NR, c.DRAWS, c.BINARY_FEATURES]].drop_duplicates()

    def create_thresholds(self, df: DataFrame) -> DataFrame:
        out = full_union(
            self.thresholds_parameters,
            df[[c.DATE, c.SRC_ORIG_ITEM_NR, c.PROMO_PRICE, c.PRICE]],
        )

        out[c.PSCYHOLOGICAL_THRESHOLD_VALUE] = 0

        for threshold in self.psychological_thresholds:
            condition = (threshold <= out[c.PRICE]) & (threshold > out[c.PROMO_PRICE])
            out[c.PSCYHOLOGICAL_THRESHOLD_VALUE] += condition * out[threshold]

        return out[
            [
                c.SRC_ORIG_ITEM_NR,
                c.DATE,
                c.PROMO_PRICE,
                c.DRAWS,
                c.PSCYHOLOGICAL_THRESHOLD_VALUE,
            ]
        ]

    @staticmethod
    def fill_missing_value_with_generic(data: DataFrame, item_value: DataFrame, generic_value: DataFrame):
        items_without_value = (
            data[[c.CATEGORY_2, c.SRC_ORIG_ITEM_NR]]
            .drop_duplicates()
            .merge(
                item_value[[c.SRC_ORIG_ITEM_NR]].drop_duplicates().assign(EXCLUDE=1),
                how="left",
            )
            .query("EXCLUDE !=1")
            .drop(columns="EXCLUDE")
        )

        out = pd.concat(
            # m:m since item on left and draws on right
            [
                item_value,
                items_without_value.merge(generic_value, on=c.CATEGORY_2, how="inner", validate="m:m"),
            ]
        )

        return out[[c.SRC_ORIG_ITEM_NR, c.DRAWS, c.VALUE]]
