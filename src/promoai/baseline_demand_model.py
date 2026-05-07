import gc
import logging
import os

import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.constants import ASSORTMENT, IN_OUT
from promoai.utils import change_day_to_monday, full_union


class BaselineDemandModel(Pipeline):
    CATEGORY_IN_SCOPE_PROMO = [ASSORTMENT, IN_OUT]
    CATEGORY_IN_SCOPE_BASELINE = [ASSORTMENT]

    DEFAULT_UPLIFT = 5

    tables_to_save_on_snowflake = ["baseline_demand"]

    @staticmethod
    def _filter_to_current_consecutive_period(preprocessed_data: DataFrame) -> DataFrame:
        """Keep only rows belonging to each item's current consecutive type period.

        If an item switched from IN_OUT to ASSORTMENT, only the ASSORTMENT rows
        from the latest consecutive run are kept (and vice versa).
        """
        periods = (
            preprocessed_data[[c.SRC_ORIG_ITEM_NR, c.CATEGORY_1, c.DAT_REC_START, c.DAT_REC_END]]
            .drop_duplicates()
            .sort_values([c.SRC_ORIG_ITEM_NR, c.DAT_REC_START])
        )

        # Current type = type of the latest validity period per item
        current_type = periods.groupby(c.SRC_ORIG_ITEM_NR)[c.CATEGORY_1].last().rename("CURRENT_TYPE")
        periods = periods.merge(current_type, on=c.SRC_ORIG_ITEM_NR)

        # Walk backwards from the latest period: keep consecutive periods with the same type
        periods["IS_CURRENT_TYPE"] = periods[c.CATEGORY_1] == periods["CURRENT_TYPE"]
        shifted = periods.groupby(c.SRC_ORIG_ITEM_NR)["IS_CURRENT_TYPE"].shift(-1)
        periods["TYPE_CHANGE"] = shifted.notna() & (shifted != periods["IS_CURRENT_TYPE"])
        # Count type changes strictly after each row
        total_changes = periods.groupby(c.SRC_ORIG_ITEM_NR)["TYPE_CHANGE"].transform("sum")
        periods["CHANGES_AFTER"] = total_changes - periods.groupby(c.SRC_ORIG_ITEM_NR)["TYPE_CHANGE"].cumsum()
        current_periods = periods[periods["IS_CURRENT_TYPE"] & (periods["CHANGES_AFTER"] == 0)]

        # Filter preprocessed_data to only keep rows matching these validity periods
        keep = current_periods[[c.SRC_ORIG_ITEM_NR, c.DAT_REC_START, c.DAT_REC_END]]
        return preprocessed_data.merge(keep, on=[c.SRC_ORIG_ITEM_NR, c.DAT_REC_START, c.DAT_REC_END])

    def run_content(self, preprocessed_data: DataFrame) -> dict[str, DataFrame]:
        """All content can be fit neatly the DS logic so it is directly called and returned"""

        preprocessed_data = self._filter_to_current_consecutive_period(preprocessed_data)

        baseline_demand_assortment = self.create_baseline_demand_assortment(preprocessed_data)

        volume_index_input = self.preprocess_volume_index_data(preprocessed_data)

        volume_index = self.train_volume_index_model(volume_index_input)

        baseline_demand = self.add_in_out_to_baseline(preprocessed_data, baseline_demand_assortment, volume_index)

        return {"baseline_demand": baseline_demand}

    def create_baseline_demand_assortment(self, preprocessed_data):
        data_in_scope = self.create_data_in_scope(preprocessed_data)
        df = self.add_missing_dates(data_in_scope)
        df = self.create_baseline(df)

        data_to_model = df.groupby([c.SRC_ORIG_ITEM_NR, c.DATE])[c.BASELINE].median().reset_index()

        # NOTE: missing data in the end usually exists when the product is no longer on assortment
        # probably these should not have a baseline at all since they are no longer in scope
        # TODO: reconsider this and consider whether to display outdated products in PromoAI

        if min_data_points := self.config.get("min_data_points_for_assortment_baseline"):
            ids_with_average = (
                data_to_model.query("BASELINE > 0")
                .groupby([c.SRC_ORIG_ITEM_NR])[c.BASELINE]
                .size()
                .reset_index()
                .query(f"{c.BASELINE} < {min_data_points}")[c.SRC_ORIG_ITEM_NR]
                .unique()
                .tolist()
            )
        else:
            ids_with_average = []

        data_to_model[c.BASELINE] = data_to_model.groupby([c.SRC_ORIG_ITEM_NR])[c.BASELINE].ffill()
        data_to_model = data_to_model.dropna()

        ids_with_average += (
            data_to_model[data_to_model[c.BASELINE] > 0]
            .groupby([c.SRC_ORIG_ITEM_NR])[c.BASELINE]
            .nunique()
            .reset_index()
            .query("BASELINE == 1")[c.SRC_ORIG_ITEM_NR]
            .unique()
            .tolist()
        )

        out = self._predict_with_chronos(
            data_to_model,
            steps_to_predict=60,
            value_column=c.BASELINE,
            id_column=c.SRC_ORIG_ITEM_NR,
            ids_with_average=ids_with_average,
        )

        return pd.concat([data_to_model, out])

    def create_baseline(self, df: DataFrame) -> DataFrame:
        df = df.sort_values([c.SRC_ORIG_ITEM_NR, c.DATE])

        df[c.BASELINE] = (
            df.groupby([c.SRC_ORIG_ITEM_NR])
            .rolling(self.config.rolling_average_window, min_periods=1, center=True)[c.PURCHASES]
            .median()
            .values
        )

        return df

    @staticmethod
    def add_missing_dates(df: DataFrame) -> DataFrame:
        if df.empty:
            return df
        dates_by_item = df.groupby(c.SRC_ORIG_ITEM_NR)[c.DATE].agg(["min", "max"]).reset_index()
        dates: DataFrame = dates_by_item[["min", "max"]].drop_duplicates()
        dates = full_union(
            dates,
            pd.DataFrame(
                pd.date_range(dates["min"].min(), dates["max"].max(), freq="W-MON"),
                columns=[c.DATE],
            ),
        )
        dates = dates[(dates[c.DATE] >= dates["min"]) & (dates[c.DATE] <= dates["max"])]
        dates_by_item = dates_by_item.merge(dates, on=["min", "max"])
        dates_by_item = dates_by_item.drop(columns=["min", "max"])
        df = dates_by_item.merge(df, how="left", validate="1:1", on=[c.SRC_ORIG_ITEM_NR, c.DATE])
        return df

    def create_data_in_scope(self, preprocessed_data: DataFrame) -> DataFrame:
        # TODO: simplify this and make it cleaner

        df = preprocessed_data.copy()

        is_promo = df[c.IS_PROMO]

        category_in_scope_baseline = df[c.CATEGORY_1].str.contains("|".join(self.CATEGORY_IN_SCOPE_BASELINE))

        include = df[c.CATEGORY_2] != "Artikel pauschal"  # not really items but rather gift cards, pant

        df = df[df[c.PURCHASES] > 0]

        df[c.BASELINE_MODEL_IN_SCOPE] = (~is_promo) & category_in_scope_baseline & include

        df = df.loc[
            df[c.BASELINE_MODEL_IN_SCOPE],
            [c.SRC_ORIG_ITEM_NR, c.DATE, c.PURCHASES, c.DAT_REC_START, c.DAT_REC_END],
        ]

        # here we take preprocessed data and filter on active flag instead of baseline_model_in_scope
        # the reason for this is that if an assortment product starts with promo its first date, it
        # would not appear in dates_by_item otherwise, so it won't have a baseline for promo since
        # we clip by lowest date
        dates_by_item = (
            preprocessed_data.merge(df[[c.SRC_ORIG_ITEM_NR]].drop_duplicates())
            .groupby([c.SRC_ORIG_ITEM_NR, c.DAT_REC_START, c.DAT_REC_END])[c.DATE]
            .min()
            .reset_index()
        )
        dates_by_item[c.DAT_REC_END] = dates_by_item[c.DAT_REC_END].clip(upper=self.train_date)
        dates_by_item[c.DAT_REC_START] = change_day_to_monday(dates_by_item[c.DAT_REC_START]).clip(
            lower=dates_by_item[c.DATE]
        )
        dates_by_item = dates_by_item[dates_by_item[c.DAT_REC_START] <= dates_by_item[c.DAT_REC_END]]

        dates_by_item[c.DATE] = dates_by_item.apply(
            lambda row: pd.date_range(row[c.DAT_REC_START], row[c.DAT_REC_END], freq="7D").tolist(),
            axis=1,
            result_type="reduce",
        )

        dates_by_item = dates_by_item[[c.DATE, c.SRC_ORIG_ITEM_NR]].explode(c.DATE)
        dates_by_item[c.DATE] = pd.to_datetime(dates_by_item[c.DATE])
        dates_by_item = dates_by_item.dropna(subset=[c.DATE])

        df = dates_by_item.merge(
            df[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PURCHASES]], how="left", on=[c.DATE, c.SRC_ORIG_ITEM_NR]
        )
        df = df.merge(df.query("PURCHASES >0")[[c.SRC_ORIG_ITEM_NR]].drop_duplicates())

        return df

    def train_filter_model_in_out(self, df, price_index, volume_index):
        _PROMO_PRICE_ADJUSTED = "PROMO_PRICE_ADJUSTED"
        _REAL_PRICE_ADJUSTED = "REAL_PRICE_ADJUSTED"
        _PURCHASES_PROMO_ADJUSTED = "PURCHASES_PROMO_ADJUSTED"

        df = df.merge(price_index)
        df = df.merge(volume_index)

        df[_PROMO_PRICE_ADJUSTED] = df[c.PROMO_PRICE] / df[c.PRICE_INDEX]

        df[_REAL_PRICE_ADJUSTED] = (
            df.groupby([c.SRC_ORIG_ITEM_NR])[_PROMO_PRICE_ADJUSTED].transform("mean") / self.config.default_promo
        ).clip(lower=df.groupby([c.SRC_ORIG_ITEM_NR])[_PROMO_PRICE_ADJUSTED].transform("max"))

        df[c.PROMO_DEPTH] = df[_PROMO_PRICE_ADJUSTED] / df[_REAL_PRICE_ADJUSTED]

        df = df.drop(columns=[_PROMO_PRICE_ADJUSTED, _REAL_PRICE_ADJUSTED])

        df[c.BASELINE] = df[c.VOLUME_INDEX]

        df[_PURCHASES_PROMO_ADJUSTED] = df[c.PURCHASES_PROMO] / df[c.VOLUME_INDEX]

        df[c.BASELINE] = (
            df.groupby([c.SRC_ORIG_ITEM_NR])[c.PURCHASES_PROMO].transform("mean") / self.config.default_uplift
        )

    def train_volume_index_model(self, volume_index_input: DataFrame) -> DataFrame:
        df = volume_index_input.assign(**{"DUMMY": 1}).rename(columns={c.PURCHASES: c.VOLUME_INDEX})

        out = self._predict_with_chronos(
            df,
            steps_to_predict=52,
            value_column=c.VOLUME_INDEX,
            id_column="DUMMY",
            ids_with_average=[],
        )

        return pd.concat([df, out[out[c.DATE] > self.train_date]])[[c.DATE, c.VOLUME_INDEX]]

    def _predict_with_chronos(
        self,
        df: DataFrame,
        steps_to_predict: int,
        value_column: str,
        id_column: str,
        ids_with_average: list[str],
    ) -> DataFrame:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        torch.set_num_threads(1)

        logging.info("[CHRONOS] Starting _predict_with_chronos")
        data = df.copy()
        data[c.DATE] = pd.to_datetime(data[c.DATE])

        if data.empty:
            logging.warning("[CHRONOS] No data to predict, returning empty DataFrame")
            return pd.DataFrame(columns=[c.DATE, id_column, value_column])

        data_for_chronos = data[~data[id_column].isin(ids_with_average)]
        data_for_average = data[data[id_column].isin(ids_with_average)]

        last_date = data[c.DATE].max()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=steps_to_predict, freq="W-MON")

        results = []

        if not data_for_chronos.empty:
            unique_keys = data_for_chronos[id_column].unique().tolist()
            logging.info(f"[CHRONOS] Predicting {steps_to_predict} steps for {len(unique_keys)} time series")

            per_series_last = data_for_chronos.groupby(id_column)[c.DATE].max().reset_index()
            future_df = per_series_last.assign(
                **{
                    c.DATE: per_series_last[c.DATE].apply(
                        lambda d: pd.date_range(start=d + pd.Timedelta(weeks=1), periods=steps_to_predict, freq="W-MON")
                    )
                }
            ).explode(c.DATE)
            future_df[c.DATE] = pd.to_datetime(future_df[c.DATE])

            chronos_config = (
                self.config.chronos_config_databricks
                if self.data_manager.on_databricks()
                else self.config.chronos_config_local
            )
            logging.info(
                f"[CHRONOS] Loading model: {chronos_config['model_name']} on device: {chronos_config['device']}"
            )

            from chronos import Chronos2Pipeline

            model_name = chronos_config["model_name"]
            if self.data_manager.on_databricks() and not os.path.isdir(model_name):
                raise FileNotFoundError(
                    f"Chronos model not found at '{model_name}'. Upload it using the 'upload:chronos-models' task."
                )

            model = Chronos2Pipeline.from_pretrained(
                model_name,
                device_map=chronos_config["device"],
                dtype=torch.bfloat16,
                local_files_only=self.data_manager.on_databricks(),
            )
            logging.info("[CHRONOS] Model loaded, starting prediction")

            forecast = model.predict_df(
                df=data_for_chronos,
                future_df=future_df,
                prediction_length=steps_to_predict,
                quantile_levels=[0.5],
                id_column=id_column,
                timestamp_column=c.DATE,
                target=value_column,
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            logging.info("[CHRONOS] Prediction complete")

            chronos_forecast = forecast.rename(columns={"0.5": value_column})
            chronos_forecast[value_column] = chronos_forecast[value_column].clip(lower=0).round(0)
            chronos_forecast = chronos_forecast[[c.DATE, id_column, value_column]]
            results.append(chronos_forecast)

        if not data_for_average.empty:
            average_values = (
                data_for_average[data_for_average[c.DATE] > data_for_average[c.DATE].max() - pd.Timedelta(weeks=8)]
                .groupby(id_column)[value_column]
                .mean()
                .reset_index()
            )
            average_forecast = average_values.merge(
                pd.DataFrame(future_dates, columns=[c.DATE]),
                how="cross",
            )
            average_forecast[value_column] = average_forecast[value_column].clip(lower=0).round(0)
            results.append(average_forecast)

        return pd.concat(results, ignore_index=True)[[c.DATE, id_column, value_column]]

    def preprocess_volume_index_data(self, preprocessed_data: DataFrame) -> DataFrame:
        df = preprocessed_data.copy()

        df = df[df[c.CATEGORY_1].str.contains("|".join(self.CATEGORY_IN_SCOPE_PROMO))]
        df = df[~df[c.IS_PROMO]]

        aggregated = df.groupby([c.DATE])[c.PURCHASES].sum().reset_index()
        return aggregated

    @staticmethod
    def add_in_out_to_baseline(
        preprocessed_data: DataFrame, baseline_demand_assortment: DataFrame, volume_index: DataFrame
    ) -> DataFrame:
        in_out_data = preprocessed_data[preprocessed_data[c.PROMO_MODEL_IN_SCOPE]]
        in_out_data = in_out_data[in_out_data[c.CATEGORY_1] == IN_OUT]
        df = in_out_data.copy()
        df[c.BASELINE] = df[c.PURCHASES_PROMO] / BaselineDemandModel.DEFAULT_UPLIFT
        df = df[[c.SRC_ORIG_ITEM_NR, c.BASELINE, c.DATE]].merge(
            volume_index[[c.DATE, c.VOLUME_INDEX]], how="left", validate="m:1"
        )
        df[c.BASELINE] /= df[c.VOLUME_INDEX]
        df = df.groupby([c.SRC_ORIG_ITEM_NR])[c.BASELINE].mean().reset_index()

        df = full_union(df, volume_index[[c.DATE, c.VOLUME_INDEX]])

        # Restrict to dates within or after the item's IN_OUT period to avoid
        # leaking baseline into dates when the item was in a different category
        first_in_out_date = in_out_data.groupby(c.SRC_ORIG_ITEM_NR)[c.DATE].min().rename("_first_in_out_date")
        df = df.merge(first_in_out_date, on=c.SRC_ORIG_ITEM_NR)
        df = df[df[c.DATE] >= df["_first_in_out_date"]].drop(columns=["_first_in_out_date"])

        df[c.BASELINE] *= df[c.VOLUME_INDEX]
        df = df.drop(columns=[c.VOLUME_INDEX])

        return pd.concat([baseline_demand_assortment, df])
