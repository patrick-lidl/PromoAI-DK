from typing import Optional

import numpy as np
import pandas as pd
from mlflow.tracking.client import MlflowClient
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.constants import ASSORTMENT, IN_OUT
from promoai.predict import predict
from promoai.pymc_model.trainer_assortment import TrainerAssortment
from promoai.pymc_model.trainer_base import TrainerBase
from promoai.pymc_model.trainer_inout import TrainerInout
from promoai.utils import convert_bulk_str_to_int, create_mapping, encode_data, full_union, get_encoded


class PromoModel:
    """Contains methods for training and predicting PromoAI"""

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
        promo_potential_purchases_curve_by_category_days: DataFrame,
        non_promo_price_in_out: DataFrame,
        mlflow_client: MlflowClient,
        mlflow_run_id: str,
        pooling_config: dict[str, dict[str, str]] | None = None,
        feature_enablement: Optional[dict] = None,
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
        self.mlflow_client = mlflow_client
        self.mlflow_run_id = mlflow_run_id
        self.feature_enablement = feature_enablement or {}

        self.products_in_scope: list[str] = []

        self.promo_potential_purchases_curve_by_category_days = promo_potential_purchases_curve_by_category_days
        self.non_promo_price_in_out = non_promo_price_in_out

        self.pooling_config = pooling_config if pooling_config is not None else dict()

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

        df = self._calculate_saturation_factor(df)
        return df

    def train_pymc(self, input_df: DataFrame) -> tuple[dict[str, dict[str, DataFrame]], dict[str, DataFrame]]:
        if pooling_map := self.pooling_config.get(c.CATEGORY_2, None):
            input_df[c.CATEGORY_2] = input_df[c.CATEGORY_2].replace(pooling_map)

        # Product to Category_2 Mapping has to be executed before filtering for CATEGORY_1
        # so to create mapping for all CATEGORY_2 values
        # therefore indices of categories are consistent between ASSORTMENT and IN_OUT
        mapping_table_category = self.create_defined_mappings(input_df, columns=[c.CATEGORY_2], index_base=0)

        output_by_category: dict[str, dict[str, DataFrame]] = {}
        rhat_by_category: dict[str, DataFrame] = {}
        model: TrainerBase

        for category in [ASSORTMENT, IN_OUT]:
            df = input_df[input_df[c.CATEGORY_1] == category]

            if df.empty:
                continue

            mapping_tables = self.create_all_mappings(df)
            # use mapping_table containing all categories, to not mix up indexing between ASSORTMENT and IN_OUT
            mapping_tables.update(mapping_table_category)
            df = encode_data(df, mapping_tables)

            kwargs = dict(
                df=df,
                priors=self.priors,
                model_settings=self.stan_settings.settings,  # type: ignore
                psychological_thresholds=self.psychological_thresholds,
                binary_features=self.binary_features,
                exponential_decay=self.exponential_decay,
                prior_mean_by_feature=self.prior_mean_by_feature,
                prior_std_by_feature=self.prior_std_by_feature,
                mapping_tables=mapping_tables,
                mlflow_client=self.mlflow_client,
                mlflow_run_id=self.mlflow_run_id,
                feature_enablement=self.feature_enablement,
            )

            if category == ASSORTMENT:
                model = TrainerAssortment(**kwargs)  # type: ignore

            elif category == IN_OUT:
                model = TrainerInout(**kwargs, output_by_category=output_by_category[ASSORTMENT])  # type: ignore

            else:
                raise NotImplementedError()

            output = model.train()

            output_by_category[category] = output.output_by_parameter
            rhat_by_category[category] = output.rhat_table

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

    def _add_psychological_thresholds(self, df: DataFrame) -> DataFrame:
        for threshold in self.psychological_thresholds:
            df[threshold] = ((df[c.PRICE] >= threshold) & (df[c.PROMO_PRICE] < threshold)).astype(int)  # type:ignore

        return df

    def create_defined_mappings(self, df: DataFrame, columns: list[str], index_base: int = 0) -> dict[str, DataFrame]:
        return {
            column: create_mapping(
                column=column,
                df_to_encode=df,
                index_base=index_base,
            )
            for column in columns
        }

    def create_all_mappings(self, df: DataFrame, index_base: int = 0) -> dict[str, DataFrame]:
        """Creates all the mapping tables

        index_base is used as STAN uses one-based indexing, while python uses zero-based indexing

        The required mapping tables are all columns that should be encoded,
        but also the features psychological thresholds and binary features
        """

        mapping_tables = {
            column: create_mapping(
                column=column,
                df_to_encode=df,
                index_base=index_base,
            )
            for column in [c.DATE, c.SRC_ORIG_ITEM_NR, c.OBSERVATION, c.CATEGORY_2]
        }

        for column_name, ls in (
            (c.PSYCHOLOGICAL_THRESHOLD, self.psychological_thresholds),
            (c.BINARY_FEATURES, self.binary_features),
        ):
            current_mapping_table = pd.Series(data=ls, name=column_name).to_frame()  # type:ignore
            current_mapping_table[get_encoded(column_name)] = range(index_base, len(ls) + index_base)  # type:ignore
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

    def _calculate_saturation_factor(self, df: DataFrame, historical_context: Optional[DataFrame] = None) -> DataFrame:
        df_out = df.copy()

        if historical_context is not None:
            df_out[c.SRC_ORIG_ITEM_NR] = df_out[c.SRC_ORIG_ITEM_NR].astype(np.int64)
            historical_context[c.SRC_ORIG_ITEM_NR] = historical_context[c.SRC_ORIG_ITEM_NR].astype(np.int64)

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

        df_out = df_out.drop(columns=["last_promo_date", "DAYS_SINCE_LAST_CAMPAIGN"])

        return df_out

    def prepare_parameters_for_prediction(self, output_by_parameter_by_category) -> None:
        output_by_parameter = {
            parameter: (
                pd.concat([data, output_by_parameter_by_category[IN_OUT][parameter]])
                if parameter
                in [
                    "product_promo_elasticity",
                    "lp_product_promo_elasticity_deflection",
                    "product_promo_elasticity_intercept",
                    "lp_product_promo_elasticity_intercept_deflection",
                ]
                else data
            )
            for parameter, data in output_by_parameter_by_category[ASSORTMENT].items()
        }

        self.thresholds_parameters = (
            output_by_parameter["thresholds_parameters"][[c.VALUE, c.DRAWS, c.PSYCHOLOGICAL_THRESHOLD]]
            .rename(columns={c.VALUE: c.PSYCHOLOGICAL_THRESHOLD_VALUE})
            .pivot(
                index=c.DRAWS,
                columns=c.PSYCHOLOGICAL_THRESHOLD,
                values=c.PSYCHOLOGICAL_THRESHOLD_VALUE,
            )
            .reset_index()
        )

        self.binary_feature_parameters = output_by_parameter["binary_features"].pivot(
            index=c.DRAWS, columns=c.BINARY_FEATURES, values=c.VALUE
        )
        self.binary_feature_parameters.columns = [f"{column}_parameter" for column in self.binary_feature_parameters]
        self.binary_feature_parameters = self.binary_feature_parameters.reset_index()

        self.product_promo_elasticity = output_by_parameter["product_promo_elasticity"].copy()
        self.lp_product_promo_elasticity_deflection = output_by_parameter[
            "lp_product_promo_elasticity_deflection"
        ].copy()
        self.lp_product_promo_elasticity_intercept_deflection = output_by_parameter[
            "lp_product_promo_elasticity_intercept_deflection"
        ].copy()
        self.generic_elasticity = output_by_parameter["generic_elasticity"].copy()
        self.product_promo_elasticity_intercept = output_by_parameter["product_promo_elasticity_intercept"].copy()
        self.generic_intercept = output_by_parameter["generic_intercept"].copy()

        self.lp_generic_elasticity = output_by_parameter["lp_generic_elasticity"].copy()
        self.lp_generic_intercept = output_by_parameter["lp_generic_intercept"].copy()

        # instead of saving whole dataframe we just save a value since it should be uncorrelated with each product
        self.non_linearity = pd.DataFrame([output_by_parameter["non_linearity"]["VALUE"].median()])

        uncertainty_by_item = self.product_promo_elasticity.groupby(c.SRC_ORIG_ITEM_NR)["VALUE"].std().reset_index()
        uncertainty_by_item["UNCERTAINITY"] = np.where(
            uncertainty_by_item[c.VALUE] > 1.4,
            "High",
            np.where(uncertainty_by_item[c.VALUE] > 0.7, "Medium", "Low"),
        )
        self.uncertainty_by_item = uncertainty_by_item.set_index(c.SRC_ORIG_ITEM_NR)["UNCERTAINITY"].to_dict()

        self.saturation_effect = output_by_parameter["saturation_effect"].copy()

        # Convert the ITEM NR to type INT to improve performance down the road.
        # e.g. Filtering on int is much faster than on str
        convert_bulk_str_to_int(
            [
                self.product_promo_elasticity,
                self.product_promo_elasticity_intercept,
                self.lp_product_promo_elasticity_deflection,
                self.lp_product_promo_elasticity_intercept_deflection,
                self.non_promo_price_in_out,
                self.baseline_demand,
            ],
            [c.SRC_ORIG_ITEM_NR],
        )

    def predict(
        self,
        df: DataFrame,
        cap_by_apt_amount: bool = True,
        predict_quantiles: bool = False,
        lower_interval: float = 0.1,
        upper_interval: float = 0.9,
        censor_uplift_threshold: float | None = None,
        historical_context: Optional[DataFrame] = None,
    ) -> DataFrame:
        """As of version 5.0.0 LIDL plus promotions are part of the model.
        Therefore the column c.CAMPAIGN_TYPE is required to be specicied in the input df.
        Column values for LP / Normal promotions are defined in the constants file (NORMAL, LIDL_PLUS).
        """
        return predict(
            df=df,
            cap_by_apt_amount=cap_by_apt_amount,
            predict_quantiles=predict_quantiles,
            lower_interval=lower_interval,
            upper_interval=upper_interval,
            product_promo_elasticity=self.product_promo_elasticity,
            lp_product_promo_elasticity_deflection=self.lp_product_promo_elasticity_deflection,
            lp_product_promo_elasticity_intercept_deflection=self.lp_product_promo_elasticity_intercept_deflection,
            generic_elasticity=self.generic_elasticity,
            product_promo_elasticity_intercept=self.product_promo_elasticity_intercept,
            generic_intercept=self.generic_intercept,
            lp_generic_intercept=self.lp_generic_intercept,
            lp_generic_elasticity=self.lp_generic_elasticity,
            binary_feature_parameters=self.binary_feature_parameters,
            saturation_effect=self.saturation_effect,
            thresholds_parameters=self.thresholds_parameters,
            baseline_demand=self.baseline_demand,
            non_promo_price_in_out=self.non_promo_price_in_out,
            non_linearity=self.non_linearity,
            promo_potential_purchases_curve_by_category_days=self.promo_potential_purchases_curve_by_category_days,
            pooling_config=self.pooling_config,
            censor_uplift_threshold=censor_uplift_threshold,
            historical_context=historical_context,
        )
