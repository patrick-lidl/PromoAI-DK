from functools import cached_property, reduce
from operator import or_
from typing import Optional

import numpy as np
import pandas as pd
from lia_utils_prep import (
    _convert_media_placement_list_to_string,
    _filter_by_time_horizon,
    _get_latest_promotion_entries_with_deleted_promotions_excluded,
    _get_media_placements,
    _get_renamed_casted_mandatory_columns,
    _set_default_valid_to_if_missing,
    transform_raw_promotionitem,
)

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
    "promotionItem_promotionAction_CampaignName": "CAMPAIGN_TYPE",
    "promotionItem_figures_periodFigures_salesAmount_lPlus": "LIDL_PLUS_PROGNOSIS",
    "promotionItem_figures_periodFigures_advertisingWeek": "YEAR_WEEK",
    "promotionItem_palettFactor": "PACKAGE_BY_PALLET",
    "promotionItem_figures_periodFigures_amountTotal": "CAMPAING_AMOUNT",
    "promotionItem_figures_periodFigures_plannedPriceReduction_lPlus": "LP billiger %",  # has weird entries
    "promotionItem_caseSize": "ITEM_BY_PACKAGE",
}

DEFAULT_COLUMNS_TO_KEEP = [
    "SRC_ORIG_ITEM_NR",
    "PROMO_PRICE",
    "PRICE",
    "FLYER_POSITION",
    "YEAR_WEEK",
    "LIDL_PLUS_PROGNOSIS",
    "CAMPAING_AMOUNT",
    "LIDL_PLUS_PRICE",
    "START_DAY",
    "END_DAY",
    "IS_PROMO",
    "CAMPAIGN_TYPE",
    "ITEM_BY_PACKAGE",
    "PACKAGE_BY_PALLET",
    "COMMENT",
]


class AptPreProcessorBase:
    """Base class for apt-processing."""

    def __init__(
        self,
        country_short: str,
        start_date: str,
        end_date: str,
        remove_row_entries_where_column_is_non_nullable: bool,
        binary_feature_conditions: dict[str, dict[str, str]],
        filters_to_apply: dict[str, bool],
        additional_columns_to_load: Optional[dict[str, str]] = None,
        extra_columns_to_keep: Optional[list[str]] = None,
        date_input_format: str = "%d.%m.%Y",
    ) -> None:
        """Inits the instance."""
        self.country = country_short
        self.start_date = start_date
        self.end_date = end_date
        self.columns_to_load = COLUMNS_OF_INTEREST | (additional_columns_to_load or {})
        self.columns_to_keep = DEFAULT_COLUMNS_TO_KEEP + (extra_columns_to_keep or [])

        self.remove_row_entries_where_column_is_non_nullable = remove_row_entries_where_column_is_non_nullable
        self.binary_feature_conditions = binary_feature_conditions
        self.filters_to_apply = filters_to_apply
        self.spark = SparkSession.builder.getOrCreate()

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

        if self.remove_row_entries_where_column_is_non_nullable:
            data = self._remove_row_entries_where_column_is_non_nullable(data)

        data = _filter_by_time_horizon(data, self.start_date, self.end_date)

        if self.filters_to_apply["filter_discount_price_not_zero"]:
            data = self._filter_discount_price_not_zero(data)

        if self.filters_to_apply["filter_unit_prognosis_at_least_one"]:
            data = self._filter_unit_prognosis_at_least_one(data)

        if self.filters_to_apply["filter_only_food"]:
            data = self._filter_only_food(data)

        data = _convert_media_placement_list_to_string(data)
        data_INT, data_NAT, data_BASE = _get_latest_promotion_entries_with_deleted_promotions_excluded(data)
        data = _get_media_placements(data_INT, data_NAT, data_BASE)

        df_apt = transform_raw_promotionitem(data, self.start_date, self.end_date, self.columns_to_load)

        return df_apt

    @staticmethod
    def _remove_row_entries_where_column_is_non_nullable(data: DataFrame) -> DataFrame:
        non_nullable_columns = ["item_number", "valid_from", "discount_price"]
        conditions = reduce(or_, [F.col(c).isNull() for c in non_nullable_columns])

        return data.filter(~conditions)

    @staticmethod
    def _filter_discount_price_not_zero(data: DataFrame) -> DataFrame:
        return data.filter(F.col("discount_price").__ne__(0))

    @staticmethod
    def _filter_unit_prognosis_at_least_one(data: DataFrame) -> DataFrame:
        return data.filter(F.col("CAMPAING_AMOUNT").__gt__(1))

    @staticmethod
    def _filter_only_food(data: DataFrame) -> DataFrame:
        return data.filter(F.col("promotion_domain").__gt__(1))

    def _add_binary_features(self) -> DataFrame:
        """Adds binary features 'GABLE', 'TV', 'BILLBOARD' and 'PAGE_ONE' to preprocessed apt-data.

        This method might be overwritten by a subclass to accomodate for country specific entries.
        """
        return self.apt_preprocessed.withColumns(
            {
                name: F.when(
                    reduce(or_, (F.col(column).like(value) for column, value in condition.items())),
                    1,
                ).otherwise(0)
                for name, condition in self.binary_feature_conditions.items()
            }
        )

    @cached_property
    def apt_preprocessed(self) -> DataFrame:
        """Preprocessed apt_data."""
        return self._preprocess_spark()

    @cached_property
    def apt_promoai(self) -> DataFrame:
        """Apt_data ready for promoai."""
        return self._add_binary_features()

    def _pandas_preprocessing(self) -> pd.DataFrame:
        """Preprocessing functions that are performed in pandas"""
        df = self.apt_promoai.toPandas()

        # The deduplication might make sense here.

        # Also select only the relevant columns.

        df = self.apt_promoai.withColumns(
            {
                "PRICE": F.col("default_price").cast(T.FloatType()),
                "PROMO_PRICE": F.col("discount_price").cast(T.FloatType()),
                "SRC_ORIG_ITEM_NR": F.col("item_number").cast(T.IntegerType()).cast(T.StringType()),
            }
        ).toPandas()

        df["START_DAY"] = pd.to_datetime(df["valid_from"]).dt.strftime("%a").str.upper()
        df["END_DAY"] = pd.to_datetime(df["valid_to"]).dt.strftime("%a").str.upper()
        df["DAYS_WITH_PROMO"] = (pd.to_datetime(df["valid_to"]) - pd.to_datetime(df["valid_from"])).dt.days.__add__(1)

        df["DATE"] = pd.to_datetime(df["YEAR_WEEK"].str[0:3] + "20" + df["YEAR_WEEK"].str[3:] + "1", format="%V/%G%w")
        df["DATE"] = pd.to_datetime(df["DATE"].dt.strftime("%G%V") + "1", format="%G%V%w").fillna(
            pd.to_datetime(
                pd.to_datetime(df["valid_from"], format=self.date_input_format).dt.strftime("%G%V") + "1",
                format="%G%V%w",
            )
        )

        df["FIRST_PROMO_DAY"] = pd.to_datetime(df["valid_from"], format=self.date_input_format).clip(df["DATE"])
        df["LAST_PROMO_DAY"] = pd.to_datetime(df["valid_to"], format=self.date_input_format).clip(
            upper=df["DATE"] + pd.DateOffset(days=6)
        )

        df["CAMPAIGN_TYPE"] = np.where(df["CAMPAIGN_TYPE"].str.upper().str.contains(r"PLUS|\+"), "LIDL_PLUS", "NORMAL")

        df["LIDL_PLUS_PRICE"] = np.where(df["CAMPAIGN_TYPE"] == "LIDL_PLUS", df["PROMO_PRICE"], np.nan)

        df["IS_PROMO"] = True

        df["COMMENT"] = df["media_placement_NAT"] + df["media_placement_INT"] + df["storePlacement"]

        return df[self.columns_to_keep + list(self.binary_feature_conditions.keys())]

    @cached_property
    def apt_promoai_pd(self) -> pd.DataFrame:
        """Export prepared apt-data to Pandas."""
        return self._pandas_preprocessing()
