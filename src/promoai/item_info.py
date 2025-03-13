import numpy as np
import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.constants import (
    ADJUSTED_END_DATE_RANGE,
    ASSORTMENT,
    FLOWERS,
    FLOWERS_OLD_NAME,
    FOOD_THEMEN,
    FRUIT_VEG,
    FRUIT_VEG_OLD_NAME,
    IN_OUT,
    NON_FOOD,
    NON_FOOD_OLD_NAME,
    SEASON,
    SNOWFLAKE_END_DATE_RANGE,
)


class ItemInfo(Pipeline):
    tables_to_save_on_snowflake = ["item_info", "active_item_info"]

    def run_content(
        self,
        item_info_unscoped: DataFrame,
        item_type: DataFrame,
        sales_table: DataFrame,
    ) -> dict[str, DataFrame]:
        item_type = self.preprocess_item_type(item_type)
        df = self.merge_item_type(item_info_unscoped, item_type)
        df = self.create_categories(df)

        df = self.adjust_date_end_range(df)

        active = self.create_active_item_info(sales_table, df)
        return {"item_info": df, "active_item_info": active}

    def merge_item_type(self, item_info_unscoped, item_type):
        df = item_info_unscoped.merge(item_type, on=[c.SRC_ORIG_ITEM_NR], how="left", validate="1:m")
        df[c.TYPE] = df[c.TYPE].fillna(ASSORTMENT)
        df["DAT_REC_START"] = df["DAT_REC_START"].fillna(item_info_unscoped["DAT_REC_START"].min())
        df["DAT_REC_END"] = df["DAT_REC_END"].fillna(item_info_unscoped["DAT_REC_END"].min())
        return df

    def adjust_date_end_range(self, df):
        df[c.DAT_REC_END] = df[c.DAT_REC_END].where(
            df[c.DAT_REC_END] != df.groupby(c.SRC_ORIG_ITEM_NR)[c.DAT_REC_END].transform("max"),
            ADJUSTED_END_DATE_RANGE,
        )
        return df

    def create_active_item_info(self, sales_table, df):
        df[c.ACTIVE_FLAG] = df[c.DAT_REC_END] == ADJUSTED_END_DATE_RANGE

        active = (
            df.sort_values([c.DAT_REC_START])
            .query(f"{c.DAT_REC_START} <= '{pd.to_datetime(self.data_manager.train_date)}'")
            .groupby(c.SRC_ORIG_ITEM_NR, as_index=False)
            .tail(1)
            .merge(
                self.create_latest_default_prices(sales_table),
                how="left",
                on=c.SRC_ORIG_ITEM_NR,
            )
            .merge(
                self.create_latest_buying_prices(sales_table),
                how="left",
                on=c.SRC_ORIG_ITEM_NR,
                validate="1:1",
            )
        )

        return active

    @staticmethod
    def add_seasonality(df, seasonality_processed):
        # TODO: propagate to earlier
        starting_rows = seasonality_processed.groupby(c.SRC_ORIG_ITEM_NR)[c.DATE_VALID_FROM].min().reset_index()
        starting_rows[c.DATE_VALID_TO] = starting_rows[c.DATE_VALID_FROM] - pd.Timedelta(days=1)
        starting_rows[c.DATE_VALID_FROM] = df[c.DAT_REC_START].min()

        ending_rows = seasonality_processed.groupby(c.SRC_ORIG_ITEM_NR)[c.DATE_VALID_TO].max().reset_index()
        ending_rows[c.DATE_VALID_FROM] = ending_rows[c.DATE_VALID_TO] + pd.Timedelta(days=1)
        ending_rows[c.DATE_VALID_TO] = df[c.DAT_REC_END].max()

        seasonality_processed = pd.concat(
            [seasonality_processed, starting_rows, ending_rows], ignore_index=True
        ).sort_values([c.SRC_ORIG_ITEM_NR, c.DATE_VALID_FROM])

        df = df.merge(
            seasonality_processed.rename(
                columns={
                    c.DATE_VALID_FROM: "DATE_FROM_SEASON",
                    c.DATE_VALID_TO: "DATE_TO_SEASON",
                }
            ),
            how="left",
            on=[c.SRC_ORIG_ITEM_NR],
            validate="m:m",
        )

        # adjust date from/to season to min/max of dat_rec_start/end
        df["DATE_FROM_SEASON"] = df[["DATE_FROM_SEASON", c.DAT_REC_START]].max(axis=1)
        df["DATE_TO_SEASON"] = df[["DATE_TO_SEASON", c.DAT_REC_END]].min(axis=1)

        # drop dat rec start/end and rename to dat rec start/end
        df = df.drop(columns=["DAT_REC_START", "DAT_REC_END"]).rename(
            columns={
                "DATE_FROM_SEASON": c.DAT_REC_START,
                "DATE_TO_SEASON": c.DAT_REC_END,
            }
        )

        is_season = ~df["SEASON_NAME"].isna()
        df["CATEGORY_1_NO_SEASON"] = df[c.CATEGORY_1]
        df[c.CATEGORY_1] = df[c.CATEGORY_1].where(~is_season, SEASON)
        df[c.CATEGORY_2] = df[c.CATEGORY_2].where(~is_season, df[c.SEASON_NAME])

        return df

    @staticmethod
    def preprocess_item_type(item_type: DataFrame) -> DataFrame:
        item_type["DAT_REC_END"] = (
            item_type["DAT_REC_END"]
            .where(
                item_type["DAT_REC_END"] != SNOWFLAKE_END_DATE_RANGE,
                ADJUSTED_END_DATE_RANGE,
            )
            .fillna(ADJUSTED_END_DATE_RANGE)
        )

        item_type["DAT_REC_END"] = pd.to_datetime(item_type["DAT_REC_END"])
        item_type["DAT_REC_START"] = pd.to_datetime(item_type["DAT_REC_START"])

        item_type = item_type[~item_type["BUYING_LIST_TYPE_DESC"].str.contains("Ausgelistet")]

        item_type[c.TYPE] = np.where(
            item_type["BUYING_LIST_TYPE_DESC"].str.contains("Normalsortiment|Saison"),
            ASSORTMENT,
            None,  # type:ignore
        )
        item_type[c.TYPE] = np.where(
            item_type["BUYING_LIST_TYPE_DESC"].str.contains("Aktions"),
            IN_OUT,
            item_type[c.TYPE],
        )

        item_type = item_type.sort_values(["SRC_ORIG_ITEM_NR", c.DAT_REC_START, c.TYPE])

        item_type[c.TYPE] = item_type.groupby([c.SRC_ORIG_ITEM_NR])[c.TYPE].bfill()

        # fix only articles with NA type are articles with only neu-einlistung
        all_null = item_type.groupby(c.SRC_ORIG_ITEM_NR)[c.TYPE].apply(lambda x: all(pd.isna(x))).reset_index()
        all_null = all_null[all_null[c.TYPE]]
        all_null["ALL_NULL"] = True
        all_null = all_null.drop(columns=["TYPE"])
        item_type = item_type.merge(all_null, how="left")
        item_type[c.TYPE] = item_type[c.TYPE].where(~item_type["ALL_NULL"].fillna(False), ASSORTMENT)
        item_type = item_type.drop(columns="ALL_NULL")

        item_type["DIFFERENT_THAN_PREVIOUS"] = 1 - (
            item_type[c.TYPE] == item_type.groupby([c.SRC_ORIG_ITEM_NR])[c.TYPE].shift()
        )

        item_type["INTERNAL_GROUP"] = item_type.groupby([c.SRC_ORIG_ITEM_NR])["DIFFERENT_THAN_PREVIOUS"].cumsum()

        item_type["ADJUSTED_START_DATE"] = pd.concat(
            [
                item_type[c.DAT_REC_START],
                item_type.groupby(c.SRC_ORIG_ITEM_NR)[c.DAT_REC_END].shift(),
            ],
            axis=1,
        ).max(axis=1)
        item_type["ADJUSTED_END_DATE"] = pd.concat(
            [
                item_type[c.DAT_REC_END],
                item_type.groupby(c.SRC_ORIG_ITEM_NR)[c.DAT_REC_START].shift(-1),
            ],
            axis=1,
        ).min(axis=1)

        item_type = item_type.groupby([c.SRC_ORIG_ITEM_NR, "INTERNAL_GROUP", c.TYPE], as_index=False).agg(
            {
                c.DAT_REC_START: "min",
                c.DAT_REC_END: "max",
                c.UNITSIZE: "last",
                c.ITEM_SHORT_DESCRIPTION: "last",
                FOOD_THEMEN: "last",
            }
        )

        item_type[c.TYPE] = np.where(item_type[FOOD_THEMEN] == 1, FOOD_THEMEN, item_type[c.TYPE])
        item_type = item_type.drop(columns=FOOD_THEMEN)

        inconsistent_articles = item_type[
            item_type.groupby(c.SRC_ORIG_ITEM_NR)[c.DAT_REC_END].shift() >= item_type[c.DAT_REC_START]
        ][[c.SRC_ORIG_ITEM_NR]].drop_duplicates()

        consistent_articles = (
            item_type.merge(
                inconsistent_articles.assign(EXCLUDE=1),
                how="left",
                on=c.SRC_ORIG_ITEM_NR,
            )
            .query("EXCLUDE != 1")
            .drop(columns="EXCLUDE")
        )

        if not inconsistent_articles.empty:
            inconsistent_article = ItemInfo.process_inconsistent_articles(item_type, inconsistent_articles)
            item_type = pd.concat([consistent_articles, inconsistent_article], ignore_index=True)
        else:
            item_type = consistent_articles

        item_type["last_dat_rec_end"] = item_type.groupby([c.SRC_ORIG_ITEM_NR])[c.DAT_REC_END].shift() + pd.Timedelta(
            days=1
        )
        item_type[c.DAT_REC_START] = item_type[[c.DAT_REC_START, "last_dat_rec_end"]].max(axis=1)
        item_type = item_type[item_type[c.DAT_REC_START] <= item_type[c.DAT_REC_END]]
        item_type = item_type.drop(columns="last_dat_rec_end")

        return item_type

    @staticmethod
    def create_categories(item_info: DataFrame) -> DataFrame:
        rename_columns = {
            NON_FOOD: NON_FOOD_OLD_NAME,
            FRUIT_VEG: FRUIT_VEG_OLD_NAME,
            FLOWERS: FLOWERS_OLD_NAME,
        }

        item_info[c.CATEGORY_1] = np.nan
        for new_name, old_name in rename_columns.items():
            item_info[c.CATEGORY_1] = item_info[c.CATEGORY_1].where(item_info[c.ITEM_GROUP] != old_name, new_name)

        item_info[c.CATEGORY_1] = item_info[c.CATEGORY_1].fillna(item_info[c.TYPE])

        item_info[c.CATEGORY_2] = np.where(
            item_info[c.CATEGORY_1].isin([FRUIT_VEG, NON_FOOD]),
            item_info[c.SUB_ITEM_GROUP],
            item_info[c.ITEM_GROUP],
        )

        return item_info

    @staticmethod
    def remove_inconsistencies_item_info(item_info: DataFrame):
        item_info = item_info.sort_values(by=[c.SRC_ORIG_ITEM_NR, c.DAT_REC_START, c.DAT_REC_END])
        item_info["LAST_DAT_REC_END"] = item_info.groupby([c.SRC_ORIG_ITEM_NR])[c.DAT_REC_END].shift() + pd.Timedelta(
            days=1
        )
        item_info[c.DAT_REC_START] = item_info[[c.DAT_REC_START, "LAST_DAT_REC_END"]].max(axis=1)
        return item_info

    @staticmethod
    def process_inconsistent_articles(item_type: DataFrame, inconsistent_articles: DataFrame) -> DataFrame:
        inconsistent_articles = item_type.merge(inconsistent_articles, how="inner", on=c.SRC_ORIG_ITEM_NR)

        LAST_DAY = pd.to_datetime("2023-02-01")
        inconsistent_articles[c.DAT_REC_END] = inconsistent_articles[c.DAT_REC_END].clip(upper=LAST_DAY)

        inconsistent_articles[c.DATE] = inconsistent_articles.apply(
            lambda df: pd.date_range(df[c.DAT_REC_START], df[c.DAT_REC_END]),
            1,  # type:ignore
        )
        inconsistent_articles = inconsistent_articles.explode(c.DATE)

        # Here we use the hack that "ASSORTMENT" will be sorted before IN_OUT, not very robust so be aware
        inconsistent_article = inconsistent_articles.sort_values([c.SRC_ORIG_ITEM_NR, c.DATE])
        inconsistent_article = inconsistent_article[
            inconsistent_article[c.DATE] != inconsistent_article.groupby(c.SRC_ORIG_ITEM_NR)[c.DATE].shift()
        ]

        inconsistent_article["DIFFERENT_THAN_PREVIOUS"] = 1 - (
            inconsistent_article[c.TYPE] == inconsistent_article.groupby([c.SRC_ORIG_ITEM_NR])[c.TYPE].shift()
        )

        inconsistent_article["INTERNAL_GROUP"] = inconsistent_article.groupby([c.SRC_ORIG_ITEM_NR])[
            "DIFFERENT_THAN_PREVIOUS"
        ].cumsum()

        inconsistent_article = inconsistent_article.groupby(
            [c.SRC_ORIG_ITEM_NR, "INTERNAL_GROUP", c.TYPE], as_index=False
        ).agg(
            {
                c.DAT_REC_START: "min",
                c.DAT_REC_END: "max",
                c.UNITSIZE: "last",
                c.ITEM_SHORT_DESCRIPTION: "last",
            }
        )

        inconsistent_article[c.DAT_REC_END] = inconsistent_article[c.DAT_REC_END].where(
            inconsistent_article[c.DAT_REC_END] != LAST_DAY, ADJUSTED_END_DATE_RANGE
        )

        return inconsistent_article

    @staticmethod
    def create_latest_default_prices(sales_table: DataFrame) -> DataFrame:
        """Creates a small table that contains the latest price by product"""
        return (
            sales_table[[c.PRICE, c.SRC_ORIG_ITEM_NR, c.DATE]]
            .dropna()
            .sort_values(c.DATE)
            .groupby([c.SRC_ORIG_ITEM_NR])
            .tail(1)[[c.SRC_ORIG_ITEM_NR, c.PRICE]]
        )

    @staticmethod
    def create_latest_buying_prices(sales_table: DataFrame) -> DataFrame:
        """Creates a small table that contains the latest buying price (incl related variables) by product"""
        return (
            sales_table[
                [
                    c.SRC_ORIG_ITEM_NR,
                    c.BUYING_CURRENCY,
                    c.PRICE_BUYING,
                    c.PRICE_BUYING_ORIGINAL_CURRENCY,
                    c.SUPPLIER,
                    c.DAT_VALID_UNTIL,
                    c.DATE,
                ]
            ]
            .dropna()
            .sort_values(c.DATE)
            .drop(columns=[c.DATE])
            .groupby([c.SRC_ORIG_ITEM_NR])
            .tail(1)
        )
