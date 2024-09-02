import pandas as pd
from infrastructure_api import Pipeline
from neural_wrapper import run_neural_prophet_monthly, run_neural_prophet_weekly
from pandas.core.api import DataFrame

import promoai.utils.columns as c
from promoai.utils.constants import ASSORTMENT, IN_OUT, SEASON
from promoai.utils.misc import change_day_to_monday, full_union


class BaselineDemandModel(Pipeline):
    CATEGORY_IN_SCOPE_PROMO = [ASSORTMENT, IN_OUT, SEASON]
    CATEGORY_IN_SCOPE_BASELINE = [ASSORTMENT]

    DEFAULT_UPLIFT = 5

    def run_content(self, preprocessed_data: DataFrame) -> dict[str, DataFrame]:
        """All content can be fit neatly the DS logic so it is directly called and returned"""

        baseline_demand_assortment = self.create_baseline_demand_assortment(preprocessed_data)

        volume_index_input = self.preprocess_volume_index_data(preprocessed_data)

        volume_index = self.train_volume_index_model(volume_index_input)

        baseline_demand = self.add_in_out_to_baseline(preprocessed_data, baseline_demand_assortment, volume_index)

        return {"volume_index": volume_index, "baseline_demand": baseline_demand}

    def create_baseline_demand_assortment(self, preprocessed_data):
        data_in_scope = self.create_data_in_scope(preprocessed_data)
        df = self.add_missing_dates(data_in_scope)
        df = self.add_year_month(df)
        df = self.create_baseline(df)

        data_to_model = df.groupby([c.SRC_ORIG_ITEM_NR, c.YEAR_MONTH])[c.BASELINE].median().reset_index()

        # NOTE: missing data in the end usually exists when the product is no longer on assortment
        # probably these should not have a baseline at all since they are no longer in scope
        # TODO: reconsider this and consider whether to display outdated products in PromoAI
        data_to_model[c.BASELINE] = data_to_model.groupby([c.SRC_ORIG_ITEM_NR])[c.BASELINE].ffill()
        data_to_model = data_to_model.dropna()

        data_to_model = data_to_model[data_to_model.groupby(c.SRC_ORIG_ITEM_NR)[c.BASELINE].transform("nunique") >= 18]

        out, _ = run_neural_prophet_monthly(
            df=data_to_model,
            steps_to_predict=12,
            neural_prophet_kwargs=self.config.neural_prophet_kwargs_assortment,
            value_column=c.BASELINE,
            id_column=c.SRC_ORIG_ITEM_NR,
            date_column=c.YEAR_MONTH,
        )

        output = self.postprocess_data(df, out)
        return output

    def postprocess_data(self, df: DataFrame, out: DataFrame) -> DataFrame:
        future_dates = pd.DataFrame(
            columns=[c.DATE],
            data=pd.date_range(
                df[c.DATE].max(),
                out[c.YEAR_MONTH].max(),
                freq="W-MON",
                inclusive="right",
            ),
        )
        future_dates[c.YEAR_MONTH] = pd.to_datetime(future_dates[c.DATE].dt.strftime("%Y-%m-01"))

        predicted_future = out.merge(future_dates).rename(columns={c.VALUE: c.BASELINE})[
            [c.SRC_ORIG_ITEM_NR, c.DATE, c.BASELINE]
        ]

        output = pd.concat([df, predicted_future])

        shell = full_union(future_dates[[c.DATE]], df[[c.SRC_ORIG_ITEM_NR]].drop_duplicates())
        output = output.merge(shell, validate="1:1", how="outer")
        output[c.BASELINE] = (
            output[c.BASELINE]
            .fillna(output.groupby(c.SRC_ORIG_ITEM_NR)[c.BASELINE].ffill())
            .fillna(output.groupby(c.SRC_ORIG_ITEM_NR)[c.BASELINE].transform("mean"))
        )
        output = output[[c.SRC_ORIG_ITEM_NR, c.DATE, c.BASELINE]]

        return output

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

    @staticmethod
    def add_year_month(df):
        df[c.YEAR_MONTH] = pd.to_datetime(df[c.DATE].dt.strftime("%Y-%m-01"))
        return df

    def create_data_in_scope(self, preprocessed_data: DataFrame) -> DataFrame:
        # TODO: simplify this and make it cleaner

        df = preprocessed_data.copy()

        is_active = df[c.ACTIVE_FLAG]
        is_promo = df[c.IS_PROMO]
        has_sufficient_purchases = df[c.PURCHASES] >= 100

        category_in_scope_baseline = df[c.CATEGORY_1].str.contains("|".join(self.CATEGORY_IN_SCOPE_BASELINE))

        include = df[c.CATEGORY_2] != "Artikel pauschal"  # not really items but rather gift cards, pant

        df[c.BASELINE_MODEL_IN_SCOPE] = (
            (~is_promo) & category_in_scope_baseline & is_active & has_sufficient_purchases & include
        )

        df = df.loc[
            df[c.BASELINE_MODEL_IN_SCOPE],
            [c.SRC_ORIG_ITEM_NR, c.DATE, c.PURCHASES, c.DAT_REC_START, c.DAT_REC_END],
        ]

        # here we take preprocessed data and filter on active flag instead of baseline_model_in_scope
        # the reason for this is that if an assortment product starts with promo its first date, it
        # would not appear in dates_by_item otherwise, so it won't have a baseline for promo since
        # we clip by lowest date
        dates_by_item = (
            preprocessed_data[preprocessed_data[c.ACTIVE_FLAG]]
            .merge(df[[c.SRC_ORIG_ITEM_NR]].drop_duplicates())
            .groupby([c.SRC_ORIG_ITEM_NR, c.DAT_REC_START, c.DAT_REC_END])[c.DATE]
            .min()
            .reset_index()
        )
        dates_by_item[c.DAT_REC_END] = dates_by_item[c.DAT_REC_END].clip(upper=self.train_date)
        dates_by_item[c.DAT_REC_START] = change_day_to_monday(dates_by_item[c.DAT_REC_START]).clip(
            lower=dates_by_item[c.DATE]
        )

        dates_by_item[c.DATE] = dates_by_item.apply(
            lambda row: pd.date_range(row[c.DAT_REC_START], row[c.DAT_REC_END], freq="7D").tolist(),
            axis=1,
        )

        dates_by_item = dates_by_item[[c.DATE, c.SRC_ORIG_ITEM_NR]].explode(c.DATE)

        df = dates_by_item.merge(
            df[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PURCHASES]],
            how="left",
            on=[c.DATE, c.SRC_ORIG_ITEM_NR],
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
        out, _ = run_neural_prophet_weekly(
            df,
            steps_to_predict=52,
            neural_prophet_kwargs=self.config.neural_prophet_kwargs_volume_index,
            value_column=c.VOLUME_INDEX,
            id_column="DUMMY",
        )

        return pd.concat([df, out[out[c.DATE] > self.train_date]])[[c.DATE, c.VOLUME_INDEX]]

    def preprocess_volume_index_data(self, preprocessed_data: DataFrame) -> DataFrame:
        df = preprocessed_data.copy()

        df = df[df[c.CATEGORY_1].str.contains("|".join(self.CATEGORY_IN_SCOPE_PROMO))]
        df = df[~df[c.IS_PROMO]]

        aggregated = df.groupby([c.DATE])[c.PURCHASES].sum().reset_index()
        return aggregated

    @staticmethod
    def add_in_out_to_baseline(
        preprocessed_data: DataFrame,
        baseline_demand_assortment: DataFrame,
        volume_index: DataFrame,
    ) -> DataFrame:
        df = preprocessed_data[preprocessed_data[c.PROMO_MODEL_IN_SCOPE]]
        df = df[df[c.CATEGORY_1] == IN_OUT]
        df[c.BASELINE] = df[c.PURCHASES_PROMO] / BaselineDemandModel.DEFAULT_UPLIFT
        df = df[[c.SRC_ORIG_ITEM_NR, c.BASELINE, c.DATE]].merge(
            volume_index[[c.DATE, c.VOLUME_INDEX]], how="left", validate="m:1"
        )
        df[c.BASELINE] /= df[c.VOLUME_INDEX]
        df = df.groupby([c.SRC_ORIG_ITEM_NR])[c.BASELINE].mean().reset_index()

        df = full_union(df, volume_index[[c.DATE, c.VOLUME_INDEX]])
        df[c.BASELINE] *= df[c.VOLUME_INDEX]
        df = df.drop(columns=[c.VOLUME_INDEX])

        return pd.concat([baseline_demand_assortment, df])
