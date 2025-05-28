from functools import cached_property, reduce
from operator import or_
from typing import Optional

import numpy as np
import pandas as pd

import promoai.columns as c
from promoai.apt_preprocessing.lia_utils_prep import (
    _convert_media_placement_list_to_string,
    _filter_by_time_horizon,
    _get_latest_promotion_entries_with_deleted_promotions_excluded,
    _get_renamed_casted_mandatory_columns,
    _set_default_valid_to_if_missing,
)
from promoai.constants import LIDL_PLUS, LP_OFFERS, STANDARD_COUPON

# no requirement to have pyspark installed locally
try:
    import pyspark.sql.functions as F
    import pyspark.sql.types as T
    from pyspark.sql import DataFrame
    from pyspark.sql.session import SparkSession

except ImportError:
    pass

# not found: Comment_3, LP VK neu" -> promotionItem_figures_periodFigures_plannedPriceReduction_lPlus
# comment -> promotionItem_promotionAction_commentAdvertising ?

COLUMNS_OF_INTEREST = {
    "promotionItem_item_itemNameNat": "ITEM_SHORT_DESC_1",  # Art. Bezeichnung NAT
    "promotionItem_promotionAction_commentNat": "COMMENT_FULL",  #  "Bemerkung 1"
    "promotionItem_promotionAction_commentMerchandising1": "Bemerkung WG 1",
    "promotionItem_promotionAction_commentMerchandising2": "Bemerkung WG 2",
    "promotionItem_promotionAction_commentMerchandising3": "Bemerkung WG 3",
    "promotionItem_item_promotionSubDomain_shortDescription": "AKTIONS_CATEGORY",  # "Aktionsunterbereich"
    "promotionItem_promotionAction_promotionActionPlanning_storePlacement_description": "storePlacement",
    "promotionItem_promotionAction_flyerPosition": "FLYER_POSITION",
    "promotionItem_promotionAction_CampaignName": "KAMPAGNE",
    "promotionItem_figures_periodFigures_salesAmount_lPlus": "LIDL_PLUS_PROGNOSIS",
    "promotionItem_figures_periodFigures_advertisingWeek": "YEAR_WEEK",
    "promotionItem_palettFactor": "PACKAGE_BY_PALLET",
    "promotionItem_figures_periodFigures_amountTotal": "CAMPAIGN_AMOUNT",
    "promotionItem_figures_periodFigures_plannedPriceReduction_lPlus": "LP billiger %",  # has weird entries
    "promotionItem_caseSize": "ITEM_BY_PACKAGE",
    "promotionItem_item_promotionDomain_shortDescription": "promotion_domain",
    "promotionItem_salesAmountTotal": "CAMPAIGN_AMOUNT_NEW",
}

DEFAULT_COLUMNS_TO_KEEP = [
    "SRC_ORIG_ITEM_NR",
    "PROMO_PRICE",
    "PRICE",
    "FLYER_POSITION",
    "LIDL_PLUS_PROGNOSIS",
    "CAMPAIGN_AMOUNT",
    "LIDL_PLUS_PRICE",
    "START_DAY",
    "END_DAY",
    "IS_PROMO",
    "ITEM_BY_PACKAGE",
    "PACKAGE_BY_PALLET",
    "COMMENT_FULL",
    "FIRST_PROMO_DAY",
    "LAST_PROMO_DAY",
    "DATE",
    "PAGE_ONE",
    "YEAR_WEEK",
    "CAMPAIGN_TYPE",
    "promotion_domain",
    c.LIDL_PLUS_CATEGORY,
]


class AptPreProcessorBase:
    """Base class for apt-processing."""

    def __init__(
        self,
        country_short: str,
        start_date: str,
        end_date: str,
        binary_feature_conditions: dict[str, str],
        filters_to_apply: dict[str, bool],
        additional_columns_to_load: Optional[dict[str, str]] = None,
        extra_columns_to_keep: Optional[list[str]] = None,
        date_input_format: str = "%d.%m.%Y",
        campaigns_type_to_exclude: Optional[str] = None,
        amount_columns_to_clean: Optional[list[str]] = None,
        columns_to_distribute: Optional[list[str]] = None,
        distribute_first_week: float = 0.8,
    ) -> None:
        """Inits the instance."""
        self.country = country_short
        self.start_date = start_date
        self.end_date = end_date
        self.columns_to_load = COLUMNS_OF_INTEREST | (additional_columns_to_load or {})
        self.columns_to_keep = DEFAULT_COLUMNS_TO_KEEP + (extra_columns_to_keep or [])

        self.binary_feature_conditions = binary_feature_conditions
        self.filters_to_apply = filters_to_apply
        self.date_input_format = date_input_format
        self.spark = SparkSession.builder.getOrCreate()
        self.campaigns_type_to_exclude = campaigns_type_to_exclude

        self.amount_columns_to_clean = amount_columns_to_clean
        self.columns_to_distribute = columns_to_distribute
        self.distribute_first_week = distribute_first_week

    @property
    def table_path(self):
        """Country-dependent path to raw apt-data in aicorporate."""
        return f"dbfs:/mnt/aicorporate/aicorporate/{self.country.lower()}/promotionitem"

    @cached_property
    def apt_raw(self):
        """Raw apt_data."""
        return self.spark.read.load(self.table_path)

    def _preprocess_spark(self) -> DataFrame:
        """Preprocessing of general apt-data according to SIT-AI feature store definitions.

        Returns:
            DataFrame: preprocessed apt_data
        """

        data = self.apt_raw
        data = _get_renamed_casted_mandatory_columns(data, self.columns_to_load)
        data = _set_default_valid_to_if_missing(data)

        if self.filters_to_apply["remove_row_entries_where_column_is_non_nullable"]:
            data = self._remove_row_entries_where_column_is_non_nullable(data)

        data = _filter_by_time_horizon(data, self.start_date, self.end_date)

        if self.filters_to_apply["filter_discount_price_zero"]:
            data = self._filter_discount_price_zero(data)

        if self.filters_to_apply["filter_unit_prognosis_at_least_one"]:
            data = self._filter_unit_prognosis_at_least_one(data)

        if self.campaigns_type_to_exclude:
            data = data.filter(
                ~(F.upper(F.col("KAMPAGNE")).rlike(self.campaigns_type_to_exclude) | F.col("KAMPAGNE").isNull())
            )

        data = _convert_media_placement_list_to_string(data)
        data = _get_latest_promotion_entries_with_deleted_promotions_excluded(data)

        return data

    @staticmethod
    def _remove_row_entries_where_column_is_non_nullable(data: DataFrame) -> DataFrame:
        non_nullable_columns = ["item_number", "valid_from", "discount_price"]
        conditions = reduce(or_, [F.col(c).isNull() for c in non_nullable_columns])

        return data.filter(~conditions)

    @staticmethod
    def _filter_discount_price_zero(data: DataFrame) -> DataFrame:
        return data.filter(F.col("discount_price").__ne__(0))

    @staticmethod
    def _filter_unit_prognosis_at_least_one(data: DataFrame) -> DataFrame:
        return data.filter(F.col("CAMPAIGN_AMOUNT").__gt__(1))

    @staticmethod
    def _add_lidl_plus_category(df: pd.DataFrame) -> pd.DataFrame:
        """Adds the LIDL_PLUS_CATEGORY column to the dataframe."""

        assert c.CAMPAIGN_TYPE in df.columns, f"{c.CAMPAIGN_TYPE} is a required column"
        assert c.COMMENT in df.columns, f"{c.COMMENT} is a required column"

        _is_lp = df[c.CAMPAIGN_TYPE] == LIDL_PLUS
        _is_offer = df[c.COMMENT].str.contains("OFFER")
        _is_coupon = df[c.COMMENT].str.contains("COUPON")

        condlist = [_is_lp & _is_offer, _is_lp & _is_coupon]
        choicelist = [LP_OFFERS, STANDARD_COUPON]

        df[c.LIDL_PLUS_CATEGORY] = np.select(condlist, choicelist, default=np.nan)

        return df

    def _add_binary_features(self, df: DataFrame) -> DataFrame:
        """Adds binary features 'GABLE', 'TV', 'BILLBOARD' and 'PAGE_ONE' to preprocessed apt-data.

        This method might be overwritten by a subclass to accommodate for country specific entries.
        """

        for new_column, value in self.binary_feature_conditions.items():
            df[new_column] = df["COMMENT_FULL"].astype(str).str.upper().str.contains(value, regex=True) * 1

        return df

    @cached_property
    def apt_preprocessed(self) -> DataFrame:
        """Preprocessed apt_data."""
        return self._preprocess_spark()

    def _pandas_preprocessing(self) -> pd.DataFrame:
        """Preprocessing functions that are performed in pandas"""

        df = self.apt_preprocessed.withColumns(
            {
                "PRICE": F.col("default_price").cast(T.FloatType()),
                "PROMO_PRICE": F.col("discount_price").cast(T.FloatType()),
                "SRC_ORIG_ITEM_NR": F.col("item_number").cast(T.IntegerType()).cast(T.StringType()),
            }
        ).toPandas()

        df["FIRST_PROMO_DAY"] = pd.to_datetime(df["valid_from"])
        df["LAST_PROMO_DAY"] = pd.to_datetime(df["valid_to"])
        # if promo is over several weeks, split it into two or more weeks
        df["DATE"] = df.apply(
            lambda row: pd.date_range(
                start=pd.to_datetime(row["FIRST_PROMO_DAY"].strftime("%G%V") + "1", format="%G%V%w"),
                end=row["LAST_PROMO_DAY"],
                freq="W-MON",
            ),
            axis=1,
        )

        df = df.reset_index(drop=True)
        df = df.explode("DATE").reset_index()
        df["RANK"] = df.groupby("index")["DATE"].rank()

        # assuming campaigns over more than 2 weeks are wrong, and removing thme
        df = df[df["RANK"] <= 2]

        # distributing columns

        if self.amount_columns_to_clean:
            for column in self.amount_columns_to_clean:
                df[column] = df[column].astype(str).str.replace(",", ".").str.extract(r"(\d*\.\d+|\d+)").astype(float)

        if self.columns_to_distribute:
            df[self.columns_to_distribute] = df[self.columns_to_distribute].where(
                df.groupby("index")["RANK"].transform("max") == 1,
                df[self.columns_to_distribute].multiply(
                    np.where(df["RANK"] == 1, self.distribute_first_week, 1 - self.distribute_first_week),
                    axis=0,
                ),
            )

        # is this needed?
        df["DATE"] = df["DATE"].fillna(pd.to_datetime(df["FIRST_PROMO_DAY"].dt.strftime("%G%V") + "1", format="%G%V%w"))

        df["FIRST_PROMO_DAY"] = df["FIRST_PROMO_DAY"].clip(lower=df["DATE"])
        df["LAST_PROMO_DAY"] = df["LAST_PROMO_DAY"].clip(upper=df["DATE"] + pd.Timedelta(days=6))

        df["START_DAY"] = pd.to_datetime(df["FIRST_PROMO_DAY"]).dt.strftime("%a").str.upper()
        df["END_DAY"] = pd.to_datetime(df["LAST_PROMO_DAY"]).dt.strftime("%a").str.upper()
        df["DAYS_WITH_PROMO"] = (pd.to_datetime(df["valid_to"]) - pd.to_datetime(df["valid_from"])).dt.days.__add__(1)

        df["CAMPAIGN_TYPE"] = np.where(df["KAMPAGNE"].str.upper().str.contains(r"PLUS|\+"), "LIDL_PLUS", "NORMAL")
        df = self._add_lidl_plus_category(df)

        df["LIDL_PLUS_PRICE"] = np.where(df["CAMPAIGN_TYPE"] == "LIDL_PLUS", df["PROMO_PRICE"], np.nan)

        df["IS_PROMO"] = True

        df["PAGE_ONE"] = df["FLYER_POSITION"].astype(str) == "1"

        df["COMMENT_FULL"] = (
            df["COMMENT_FULL"].fillna("")
            + " "
            + df["media_placement_NAT"].fillna("")
            + " "
            + df["media_placement_INT"].fillna("")
            + " "
            + df["storePlacement"].fillna("")
            + " "
            + df["KAMPAGNE"]
        )

        df = self._add_binary_features(df)

        df["PRICE"] = df["PRICE"].astype(float).round(2)
        df["PROMO_PRICE"] = df["PROMO_PRICE"].astype(float).round(2)
        df["LIDL_PLUS_PRICE"] = df["LIDL_PLUS_PRICE"].astype(float).round(2)

        df["PACKAGE_BY_PALLET"] = df["PACKAGE_BY_PALLET"].fillna(1).astype(int)

        df = df.sort_values(["SRC_ORIG_ITEM_NR", "DATE"])

        for column in ["ITEM_BY_PACKAGE", "PACKAGE_BY_PALLET"]:
            df[column] = df.groupby(["SRC_ORIG_ITEM_NR"])[column].ffill()
            df[column] = df.groupby(["SRC_ORIG_ITEM_NR"])[column].bfill()
            df[column] = df[column].fillna(1).astype(float)

        df = df.sort_values(by=["DATE", "SRC_ORIG_ITEM_NR", "CAMPAIGN_AMOUNT"]).drop_duplicates(
            subset=["DATE", "SRC_ORIG_ITEM_NR"], keep="last"
        )

        df["CAMPAIGN_AMOUNT"] = df["CAMPAIGN_AMOUNT_NEW"].fillna(df["CAMPAIGN_AMOUNT"]).astype(float)

        return df[self.columns_to_keep + list(self.binary_feature_conditions.keys())].reset_index(drop=True)

    @cached_property
    def apt_promoai_pd(self) -> pd.DataFrame:
        """Export prepared apt-data to Pandas."""
        return self._pandas_preprocessing()
