import logging
import time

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
    """Contains methods for training and predicting PromoAI


    Use of CampaignAmount in model:
    * During training CampaignAmount is not used directly but in the promo potential we indirectly take account
    of potential stockouts due to too low campaign amounts
    * During prediction CampaignAmount is used to cap the predicted sales uplift to not exceed the available stock
    for the promotion period. The reason we do this is that the campaign amount can be seen as a known feature
    at the time of planning the promotion and therefore should be used to not overestimate the sales uplift. This is
    also important to get an fair comparison with the manual promo planners, since they know the campaign amount when
    planning their prognosis.

    Capping by campaign amount is a rough estimate, not the ideal solution. Reasons are:
    * Campaign amount is over the whole country, so local stockouts are not considered - this means capping by
    something like the 95% quantile of campaign amount would be better
    * There may be amounts of stock left after earlier promotions, or earlier ordering, which are not considered
    when capping, leading to underestimation of sales uplift potential
    * The data quality of campaign amount is not perfect, leading to wrong capping in some cases
    Nevertheless, capping by campaign amount is better than not considering it at all.
    """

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
        estimate_in_ad_effect: bool = False,
        parameter_bounds: dict[str, dict[str, float]] | None = None,
        **kwargs,
    ) -> None:
        self.stan_settings = stan_settings
        self.priors = priors
        self.estimate_in_ad_effect = estimate_in_ad_effect
        self.parameter_bounds = parameter_bounds if parameter_bounds is not None else dict()
        self.prior_mean_by_feature = prior_mean_by_feature
        self.prior_std_by_feature = prior_std_by_feature
        self.binary_features = binary_features
        self.exponential_decay = exponential_decay
        self.psychological_thresholds = psychological_thresholds
        self.value_to_round_to = value_to_round_to
        self.mlflow_client = mlflow_client
        self.mlflow_run_id = mlflow_run_id

        self.products_in_scope: list[str] = []

        self.promo_potential_purchases_curve_by_category_days = promo_potential_purchases_curve_by_category_days
        self.non_promo_price_in_out = non_promo_price_in_out

        self.pooling_config = pooling_config if pooling_config is not None else dict()

    def prepare_data(self, baseline_demand: DataFrame, preprocessed_data: DataFrame) -> DataFrame:
        """Prepare data for training by filtering and merging with baseline_demand as well as calculating features"""

        self.baseline_demand = baseline_demand
        df = preprocessed_data.copy()
        df = df[df[c.PURCHASES_PROMO] > 250]
        if self.estimate_in_ad_effect:
            df[c.NOT_IN_AD] = (~df[c.IN_AD]).astype(int)
        else:
            df = df[df[c.IN_AD]]
            df[c.NOT_IN_AD] = 0

        df = df.merge(baseline_demand, on=[c.SRC_ORIG_ITEM_NR, c.DATE], how="left", validate="1:1")

        df[c.PROMO_DEPTH] = df[c.PROMO_PRICE] / df[c.PRICE]

        df = self.calculate_uplift_training(df)

        df = df[df[c.UPLIFT] > 0]
        df = self._add_psychological_thresholds(df)
        df[c.OBSERVATION] = df[c.SRC_ORIG_ITEM_NR] + "_" + df[c.DATE].astype(str)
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

        t0_total = time.perf_counter()
        for category in [ASSORTMENT, IN_OUT]:
            df = input_df[input_df[c.CATEGORY_1] == category]

            if df.empty:
                logging.info(f"Category {category}: no data, skipping")
                continue

            logging.info(f"Category {category}: {len(df)} rows, {df[c.SRC_ORIG_ITEM_NR].nunique()} unique items")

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
                estimate_in_ad_effect=self.estimate_in_ad_effect,
            )

            if category == ASSORTMENT:
                model = TrainerAssortment(**kwargs)  # type: ignore

            elif category == IN_OUT:
                model = TrainerInout(**kwargs, output_by_category=output_by_category[ASSORTMENT])  # type: ignore

            else:
                raise NotImplementedError()

            t0_cat = time.perf_counter()
            output = model.train()
            cat_time = time.perf_counter() - t0_cat
            logging.info(f"Category {category}: training completed in {cat_time:.1f}s ({cat_time / 60:.1f} min)")

            output_by_category[category] = output.output_by_parameter
            rhat_by_category[category] = output.rhat_table

            self.products_in_scope += list(df[c.SRC_ORIG_ITEM_NR].unique())

        total_time = time.perf_counter() - t0_total
        logging.info(f"train_pymc total: {total_time:.1f}s ({total_time / 60:.1f} min)")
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

    def _clip_parameter_outliers(self, df: DataFrame, parameter_name: str) -> DataFrame:
        """Post-process outlier draws by shifting all draws for an item when its median exceeds configured bounds.

        If the median of all draws for an item is above `max`, all draws are shifted down by (median - max).
        If the median is below `min`, all draws are shifted up by (min - median).
        This preserves the variance structure across draws while bringing the item's center within bounds.
        """
        bounds = self.parameter_bounds.get(parameter_name)
        if not bounds:
            return df

        min_bound = bounds.get("min")
        max_bound = bounds.get("max")

        median_by_item = df.groupby(c.SRC_ORIG_ITEM_NR)[c.VALUE].transform("median")

        shift = pd.Series(0.0, index=df.index)
        if max_bound is not None:
            shift = shift.where(median_by_item <= max_bound, median_by_item - max_bound)
        if min_bound is not None:
            shift = shift.where(median_by_item >= min_bound, median_by_item - min_bound)
        df[c.VALUE] = df[c.VALUE] - shift
        return df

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

        self.product_promo_elasticity = self._clip_parameter_outliers(
            self.product_promo_elasticity, "product_promo_elasticity"
        )
        self.product_promo_elasticity_intercept = self._clip_parameter_outliers(
            self.product_promo_elasticity_intercept, "product_promo_elasticity_intercept"
        )

        self.lp_generic_elasticity = output_by_parameter["lp_generic_elasticity"].copy()
        self.lp_generic_intercept = output_by_parameter["lp_generic_intercept"].copy()

        # instead of saving whole dataframe we just save a value since it should be uncorrelated with each product
        self.non_linearity = pd.DataFrame([output_by_parameter["non_linearity"]["VALUE"].median()])

        if self.estimate_in_ad_effect:
            self.not_in_ad_reduction = output_by_parameter["not_in_ad_reduction"]["VALUE"].median()
            self.not_in_ad_reduction_lp = output_by_parameter["not_in_ad_reduction_lp"]["VALUE"].median()
        else:
            self.not_in_ad_reduction = 1.0
            self.not_in_ad_reduction_lp = 1.0

        uncertainty_by_item = self.product_promo_elasticity.groupby(c.SRC_ORIG_ITEM_NR)["VALUE"].std().reset_index()
        uncertainty_by_item["UNCERTAINITY"] = np.where(
            uncertainty_by_item[c.VALUE] > 1.4,
            "High",
            np.where(uncertainty_by_item[c.VALUE] > 0.7, "Medium", "Low"),
        )
        self.uncertainty_by_item = uncertainty_by_item.set_index(c.SRC_ORIG_ITEM_NR)["UNCERTAINITY"].to_dict()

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
        cap_factor: float = 1,
    ) -> DataFrame:
        """As of version 5.0.0 LIDL plus promotions are part of the model.
        Therefore the column c.CAMPAIGN_TYPE is required to be specicied in the input df.
        Column values for LP / Normal promotions are defined in the constants file (NORMAL, LIDL_PLUS).
        """
        return predict(
            df=df,
            cap_by_apt_amount=cap_by_apt_amount,
            cap_factor=cap_factor,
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
            thresholds_parameters=self.thresholds_parameters,
            baseline_demand=self.baseline_demand,
            non_promo_price_in_out=self.non_promo_price_in_out,
            non_linearity=self.non_linearity,
            promo_potential_purchases_curve_by_category_days=self.promo_potential_purchases_curve_by_category_days,
            pooling_config=self.pooling_config,
            censor_uplift_threshold=censor_uplift_threshold,
            not_in_ad_reduction=self.not_in_ad_reduction,
            not_in_ad_reduction_lp=self.not_in_ad_reduction_lp,
        )
