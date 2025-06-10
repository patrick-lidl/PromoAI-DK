import numpy as np
import pandas as pd
from pandas.core.api import DataFrame, Series

import promoai.columns as c
from promoai.constants import ASSORTMENT, IN_OUT, LIDL_PLUS
from promoai.predict import predict
from promoai.utils import convert_bulk_str_to_int, create_mapping, encode_data, full_union, get_encoded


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
        "thresholds_parameters_modelled": c.PSYCHOLOGICAL_THRESHOLD,
        "thresholds_parameters": c.PSYCHOLOGICAL_THRESHOLD,
        "binary_features": c.BINARY_FEATURES,
        "overall_promo_price_elasticity": c.CATEGORY_2,
        "generic_elasticity": c.CATEGORY_2,
        "generic_intercept": c.CATEGORY_2,
        "lp_generic_elasticity": c.CATEGORY_2,
        "lp_generic_intercept": c.CATEGORY_2,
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

    def train_pymc(self, input_df: DataFrame) -> tuple[dict[str, dict[str, DataFrame]], dict[str, DataFrame]]:
        from promoai.pymc_model import (
            create_output_data_pymc,
            create_rhat_table_pymc,
            sample_pymc_model,
        )

        output_by_category: dict[str, dict[str, DataFrame]] = {}
        rhat_by_category: dict[str, DataFrame] = {}

        # Product to Category_2 Mapping has to be executed before filtering for CATEGORY_1
        # so to create mapping for all CATEGORY_2 values
        # therefore indices of categories are consistent between ASSORTMENT and IN_OUT
        mapping_table_category = self.create_defined_mappings(input_df, columns=[c.CATEGORY_2], index_base=0)

        for category in [ASSORTMENT, IN_OUT]:
            df = input_df[input_df[c.CATEGORY_1] == category]

            if df.empty:
                continue

            mapping_tables = self.create_all_mappings(df)
            # use mapping_table containing all categories, to not mix up indexing between ASSORTMENT and IN_OUT
            mapping_tables.update(mapping_table_category)
            df = encode_data(df, mapping_tables)

            if category == ASSORTMENT:
                pymc_input = self.get_pymc_input_assortment(df, mapping_tables)
            elif category == IN_OUT:
                pymc_input = self.get_pymc_input_in_out(df, mapping_tables, output_by_category[ASSORTMENT])
            else:
                raise NotImplementedError

            idata = sample_pymc_model(
                pymc_input=pymc_input,
                category=category,
                model_settings=self.stan_settings.settings,  # type: ignore # model settings wrapped in stan_settings
            )

            output_by_category[category] = create_output_data_pymc(idata=idata)

            rhat_by_category[category] = create_rhat_table_pymc(idata=idata)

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

    def get_pymc_input_assortment(
        self,
        df: DataFrame,
        mapping_tables: dict[str, DataFrame],
    ) -> dict[str, int | list | float | np.ndarray | Series | DataFrame]:
        return {
            **self.priors,
            "PRODUCT_TO_PRODUCT_CATEGORY": df.sort_values(get_encoded(c.SRC_ORIG_ITEM_NR)).drop_duplicates(
                subset=c.SRC_ORIG_ITEM_NR
            )[get_encoded(c.CATEGORY_2)],
            "LOG_UPLIFT": np.log(df[c.UPLIFT]),
            "OBSERVATION_TO_PRODUCT": df[get_encoded(c.SRC_ORIG_ITEM_NR)],
            "LOG_PROMO_DEPTH": np.log(df[c.PROMO_DEPTH]),
            "LP_PROMOTION": (df[c.CAMPAIGN_TYPE] == LIDL_PLUS).to_numpy().astype(int),
            "PSYCHOLOGICAL_THRESHOLDS": df[self.psychological_thresholds],  # type:ignore
            "BINARY_FEATURES_MEAN": [self.prior_mean_by_feature[feature] for feature in self.binary_features],
            "BINARY_FEATURES_SD": [self.prior_std_by_feature[feature] for feature in self.binary_features],
            "BINARY_FEATURE_COVARIATES": df[self.binary_features].fillna(0).astype(int),
            "WEIGHT": self.exponential_decay ** ((df[c.DATE].max() - df[c.DATE]).dt.days / self.DAYS_IN_YEAR),
            "PRODUCT": df.sort_values(get_encoded(c.SRC_ORIG_ITEM_NR))[c.SRC_ORIG_ITEM_NR].unique(),
            # use mapping_table since it contains all values and is used to create
            # observation to product and product to category mapping
            # otherwise indexing will be incorrect
            "PRODUCT_CATEGORY": mapping_tables[c.CATEGORY_2]
            .sort_values(get_encoded(c.CATEGORY_2))[c.CATEGORY_2]
            .unique(),
        }

    def get_pymc_input_in_out(
        self,
        df: DataFrame,
        mapping_tables: dict[str, DataFrame],
        output_by_parameter_assortment,
    ) -> dict[str, int | list | float | np.ndarray | Series | DataFrame]:
        # simplified products are in/out with just one observation, which means that it is impossible to estimate
        # an uplift, and are handled differently

        def _get_value(parameter: str) -> np.ndarray | float:
            """
            Handles multivariate vs univariate case of parameter
            """
            df: DataFrame = output_by_parameter_assortment[parameter]
            index_columns = [column for column in df.columns if column not in [c.DRAWS, c.VALUE]]
            if len(index_columns) == 0:
                return df["VALUE"].median()
            if len(index_columns) == 1:
                return df.sort_values(index_columns[0]).groupby(index_columns)["VALUE"].median().to_numpy()
            else:
                raise NotImplementedError

        return (
            self.get_pymc_input_assortment(df=df, mapping_tables=mapping_tables)
            | {
                # mean divided by 5 to get it on a reason scale
                "INTERCEPT_MEAN": np.log(df.groupby(c.SRC_ORIG_ITEM_NR)[c.UPLIFT].mean().to_numpy() / 5),
                "IS_SIMPLIFIED": df.groupby([get_encoded(c.SRC_ORIG_ITEM_NR)])[c.OBSERVATION]
                .size()
                .sort_index()
                .to_numpy()
                == 1,
            }
            | {
                parameter.upper(): _get_value(parameter)
                for parameter in [
                    "overall_promo_price_elasticity",
                    "promo_price_sigma",
                    "lp_overall_promo_price_elasticity",
                    "lp_promo_price_sigma",
                    "lp_overall_promo_price_elasticity_intercept",
                    "lp_promo_price_sigma_intercept",
                    "non_linearity",
                    "sigma",
                    "generic_elasticity",
                    "generic_intercept",
                    "lp_generic_elasticity",
                    "lp_generic_intercept",
                    "thresholds_parameters",
                    "binary_features",
                ]
            }
        )

    def _add_psychological_thresholds(self, df: DataFrame) -> DataFrame:
        for threshold in self.psychological_thresholds:
            df[threshold] = ((df[c.PRICE] >= threshold) & (df[c.PROMO_PRICE] < threshold)).astype(int)  # type:ignore

        return df

    def create_defined_mappings(self, df: DataFrame, columns: list[str], index_base: int = 0) -> dict[str, DataFrame]:
        return {column: create_mapping(column, df_to_encode=df, index_base=index_base) for column in columns}

    def create_all_mappings(self, df: DataFrame, index_base: int = 0) -> dict[str, DataFrame]:
        """Creates all the mapping tables

        index_base is used as STAN uses one-based indexing, while python uses zero-based indexing

        The required mapping tables are all columns that should be encoded,
        but also the features psychological thresholds and binary features
        """

        mapping_tables = {
            column: create_mapping(column, df, index_base=index_base)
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
            thresholds_parameters=self.thresholds_parameters,
            baseline_demand=self.baseline_demand,
            non_promo_price_in_out=self.non_promo_price_in_out,
            non_linearity=self.non_linearity,
            promo_potential_purchases_curve_by_category_days=self.promo_potential_purchases_curve_by_category_days,
        )
