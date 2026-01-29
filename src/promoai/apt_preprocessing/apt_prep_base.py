import hashlib
from functools import cached_property, reduce
from operator import or_

import numpy as np
import pandas as pd

import promoai.columns as c
from promoai.constants import LIDL_PLUS, LP_OFFERS, STANDARD_COUPON

# no requirement to have pyspark installed locally
try:
    import pyspark.sql.functions as F
    import pyspark.sql.types as T
    from pyspark.sql.functions import col, udf
    from pyspark.sql.session import SparkSession
    from pyspark.sql.types import StringType
    from pyspark.sql.window import Window


except ImportError:
    pass


DEFAULT_APT_PROMOTION_LENGTH: int = 7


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
    "Listungsart",
    "AKTIONS_CATEGORY",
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
        additional_columns_to_load: dict[str, str] | None = None,
        extra_columns_to_keep: list[str] | None = None,
        date_input_format: str = "%d.%m.%Y",
        campaigns_type_to_exclude: str | None = None,
        amount_columns_to_clean: list[str] | None = None,
        columns_to_distribute: list[str] | None = None,
        distribute_first_week: float = 0.8,
        assign_pseudo_item_number: bool = False,
        pw_start_dict: dict[str, int] | None = None,
        # limit_promo_days: tuple[int, int] | None,
    ) -> None:
        """Inits the instance."""
        self.country = country_short
        self.start_date = start_date
        self.end_date = end_date
        self.columns_to_load = additional_columns_to_load or {}
        self.columns_to_keep = DEFAULT_COLUMNS_TO_KEEP + (extra_columns_to_keep or [])

        self.binary_feature_conditions = binary_feature_conditions
        self.filters_to_apply = filters_to_apply
        self.date_input_format = date_input_format
        self.spark = SparkSession.builder.getOrCreate()
        self.campaigns_type_to_exclude = campaigns_type_to_exclude

        self.amount_columns_to_clean = amount_columns_to_clean
        self.columns_to_distribute = columns_to_distribute
        self.distribute_first_week = distribute_first_week
        self.assign_pseudo_item_number = assign_pseudo_item_number
        self.pw_start_dict = pw_start_dict

    @property
    def table_path(self):
        """Country-dependent path to raw apt-data in aicorporate."""
        return f"dbfs:/mnt/aicorporate/aicorporate/{self.country.lower()}/promotionitem"

    @cached_property
    def apt_raw(self):
        """Raw apt_data."""
        return self.spark.read.load(self.table_path)

    def _preprocess_spark(self):
        """Preprocessing of general apt-data according to SIT-AI feature store definitions.

        Returns:
            DataFrame: preprocessed apt_data
        """

        data = self.apt_raw
        data = self.get_renamed_casted_mandatory_columns(data)
        data = self.set_default_valid_to_if_missing(data)

        # Assign pseudo item number in Spark if missing and requested
        if self.assign_pseudo_item_number:

            def make_pseudo_item_number(name):
                if name is None or name == "":
                    name = "empty"
                return "new_" + hashlib.sha256(str(name).encode()).hexdigest()[:8]

            pseudo_udf = udf(make_pseudo_item_number, StringType())
            data = data.withColumn(
                "item_number",
                F.coalesce(col("item_number"), pseudo_udf(col("ITEM_SHORT_DESC_1"))),
            )
            data = data.filter(F.col("item_number") != "")

        if self.filters_to_apply["remove_row_entries_where_column_is_non_nullable"]:
            data = self._remove_row_entries_where_column_is_non_nullable(data)

        data = data.filter(F.col("valid_from") >= self.start_date).filter(F.col("valid_to") <= self.end_date)

        if self.filters_to_apply["filter_discount_price_zero"]:
            data = self._filter_discount_price_zero(data)

        if self.filters_to_apply["filter_unit_prognosis_at_least_one"]:
            data = self._filter_unit_prognosis_at_least_one(data)

        if self.campaigns_type_to_exclude:
            data = data.filter(
                ~(F.upper(F.col("KAMPAGNE")).rlike(self.campaigns_type_to_exclude) | F.col("KAMPAGNE").isNull())
            )

        data = data.withColumn("media_placement_list", F.concat_ws(", ", F.col("media_placement_list")))
        data = self._get_latest_promotion_entries_with_deleted_promotions_excluded(data)

        return data

    def _remove_row_entries_where_column_is_non_nullable(self, data):
        non_nullable_columns = ["valid_from", "discount_price", "item_number"]
        conditions = reduce(or_, [F.col(c).isNull() for c in non_nullable_columns])
        return data.filter(~conditions)

    @staticmethod
    def _filter_discount_price_zero(data):
        return data.filter(F.col("discount_price").__ne__(0))

    @staticmethod
    def _filter_unit_prognosis_at_least_one(data):
        return data.filter(F.col("CAMPAIGN_AMOUNT").__gt__(1))

    @staticmethod
    def _add_lidl_plus_category(df):
        """Adds the LIDL_PLUS_CATEGORY column to the dataframe."""

        assert c.CAMPAIGN_TYPE in df.columns, f"{c.CAMPAIGN_TYPE} is a required column"
        assert c.COMMENT in df.columns, f"{c.COMMENT} is a required column"

        _is_lp = df[c.CAMPAIGN_TYPE] == LIDL_PLUS
        _is_offer = df[c.COMMENT].str.contains("OFFER")
        _is_coupon = df[c.COMMENT].str.contains("COUPON")

        condlist = [_is_lp & _is_offer, _is_lp & _is_coupon]
        choicelist = [LP_OFFERS, STANDARD_COUPON]

        df[c.LIDL_PLUS_CATEGORY] = np.select(condlist, choicelist, default=np.nan)

        df = df[~(_is_lp & df[c.LIDL_PLUS_CATEGORY].isna())]

        return df

    def _add_binary_features(self, df):
        """Adds binary features 'GABLE', 'TV', 'BILLBOARD' and 'PAGE_ONE' to preprocessed apt-data.

        This method might be overwritten by a subclass to accommodate for country specific entries.
        """

        for new_column, value in self.binary_feature_conditions.items():
            df[new_column] = df["COMMENT_FULL"].astype(str).str.upper().str.contains(value, regex=True) * 1

        return df

    @cached_property
    def apt_preprocessed(self):
        """Preprocessed apt_data."""
        return self._preprocess_spark()

    def _pandas_preprocessing(self):
        """Preprocessing functions that are performed in pandas"""

        def clean_item_number(value):
            try:
                value_str = str(value)
                fval = float(value_str)
                # If the numeric value is an integer, return it as string of int, else keep as string
                return str(int(fval)) if fval.is_integer() else value_str
            except Exception:
                return str(value)

        clean_item_number_udf = udf(clean_item_number, StringType())

        df = (
            self.apt_preprocessed.withColumn("SRC_ORIG_ITEM_NR", clean_item_number_udf(F.col("item_number")))
            .withColumn("PRICE", F.col("default_price").cast(T.FloatType()))
            .withColumn("PROMO_PRICE", F.col("discount_price").cast(T.FloatType()))
            .toPandas()
        )

        df["FIRST_PROMO_DAY"] = pd.to_datetime(df["valid_from"])
        df["LAST_PROMO_DAY"] = pd.to_datetime(df["valid_to"])

        if not self.pw_start_dict:
            df["DATE"] = df["DATE"].fillna(
                pd.to_datetime(df["FIRST_PROMO_DAY"].dt.strftime("%G%V") + "1", format="%G%V%w")
            )
        else:
            df = self._transform_to_promo_week(df)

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
                    np.where(
                        df["RANK"] == 1,
                        self.distribute_first_week,
                        1 - self.distribute_first_week,
                    ),
                    axis=0,
                ),
            )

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
        ).str.upper()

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

    @staticmethod
    def _transform_to_promo_week(df: pd.DataFrame, pw_dict: dict[str, int]) -> pd.DataFrame:
        pw_dict["2099-01-01"] = 0
        thresholds = list(pw_dict.keys())
        vals = list(pw_dict.values())[:-1]
        ranges = [(thresholds[i], thresholds[i + 1]) for i in range(len(thresholds) - 1)]
        starts = list(zip(ranges, vals))

        dfs = []
        for start in starts:
            start = start[0][0]
            end = start[0][1]
            val = start[1]
            df_temp = df[(df.FIRST_PROMO_DAY >= start) & (df.FIRST_PROMO_DAY < end)].copy()
            df_temp["prom_day"] = 0  # (df_temp.FIRST_PROMO_DAY.dt.day_of_week - val) % 7
            df_temp["prom_week"] = (
                np.where(
                    df_temp.FIRST_PROMO_DAY.dt.day_of_week < val, -1, 0
                )  # ToDo check if -1, 0 or 0, 1 makes more sense
                + df_temp["FIRST_PROMO_DAY"].dt.isocalendar().week
            )
            df_temp["promo_year"] = df_temp.FIRST_PROMO_DAY.dt.year
            df["Date"] = (
                df["promo_year"].astype(str) + "-" + df["prom_week"].astype(str) + "-" + df["prom_day"].astype(str)
            )
            df_temp = df_temp.drop(["prom_day", "prom_week"], axis=1)
            dfs.append(df_temp)

        return pd.concat(dfs)

    @cached_property
    def apt_promoai_pd(self):
        """Export prepared apt-data to Pandas."""
        return self._pandas_preprocessing()

    def _get_latest_promotion_entries_with_deleted_promotions_excluded(self, data):
        # NOTE: promotion id is not unique in a few cases, so we need to add valid_from to the partitionBy clause
        deleted_promotion_ids = (
            data.filter(F.col("deleted_at").isNotNull()).select("promotion_id", "valid_from").distinct()
        )
        data = data.join(deleted_promotion_ids, on=["promotion_id", "valid_from"], how="left_anti")

        def _get_last_row(df):
            # NOTE: long running promotions make this logic more complicated
            inner = (
                df.withColumn(
                    "_row_number",
                    F.row_number().over(
                        Window.partitionBy(["promotion_id"]).orderBy(F.desc("dm_at"), F.desc("source_loaded_at"))
                    ),
                )
                .filter(F.col("_row_number") == 1)[["promotion_id", "dm_at", "source_loaded_at"]]
                .dropDuplicates()
                .join(df, on=["promotion_id", "dm_at", "source_loaded_at"])
                .groupBy(["promotion_id", "dm_at", "source_loaded_at"])
                .agg({"valid_from": "min", "valid_to": "max"})
                .withColumnRenamed("min(valid_from)", "valid_from")
                .withColumnRenamed("max(valid_to)", "valid_to")
            )

            return (
                df.drop("valid_from", "valid_to")
                .join(inner, on=["promotion_id", "dm_at", "source_loaded_at"])
                .withColumn(
                    "_row_number",
                    F.row_number().over(
                        Window.partitionBy(["promotion_id"]).orderBy(F.desc("dm_at"), F.desc("source_loaded_at"))
                    ),
                )
                .filter(F.col("_row_number") == 1)
                .drop("_row_number")
            )

        media_types = ["INT", "NAT"]
        media_data = [
            _get_last_row(data.filter(F.col("media_placement_type") == media_type)).select(
                F.col("promotion_id"),
                F.col("valid_from"),
                F.col("media_placement_list").alias(f"media_placement_{media_type}"),
            )
            for media_type in media_types
        ]

        data = _get_last_row(data.drop("media_placement_list"))

        for current in media_data:
            data = data.join(current, on=["promotion_id", "valid_from"], how="left")

        return data

    def get_renamed_casted_mandatory_columns(self, data):
        """
        Select relevant columns from promotionitem DataFrame and rename and cast them.

        Args:
            data: promotion data
            additional_columns (None | list[str]): additional columns to be included in final dataframe

        Returns:
            A DataFrame of promotion data containing only mandatory and additional columns

        """

        data_out = data.select(
            F.col("country_code"),
            F.col("promotionItem_promotionItemId").alias("promotion_id").cast(T.LongType()),
            F.col("promotionItem_item_itemNumber").alias("item_number").cast(T.IntegerType()),
            F.col("promotionItem_promotionAction_validFrom").cast(T.DateType()).alias("valid_from"),
            F.col("promotionItem_promotionAction_promotionActionPlanning_actionPrice_validTo")
            .cast(T.DateType())
            .alias("valid_to"),
            F.col("promotionItem_item_sellingPrice_price_amount").alias("default_price").cast(T.DecimalType(18, 5)),
            F.col("promotionItem_item_sellingPrice_price_currency").alias("selling_currency"),
            F.col("promotionItem_promotionAction_promotionActionPlanning_actionPrice_sellingPrice_amount")
            .alias("discount_price")
            .cast(T.DecimalType(18, 5)),
            F.col("promotionItem_promotionAction_promotionActionPlanning_actionPrice_sellingPrice_currency").alias(
                "discount_currency"
            ),
            F.col("promotionItem_dmlType").alias("dml_type"),
            F.col("promotionItem_updateInfo_date0").alias("dm_at"),
            F.col(
                "promotionItem_promotionAction_promotionActionPlanning_advertisingMedia_description_distinct_set"
            ).alias("media_placement_list"),
            F.col("promotionItem_promotionAction_promotionActionPlanning_advertisingMedia_type0").alias(
                "media_placement_type"
            ),
            F.col("loaded_at").alias("source_loaded_at"),
            F.col("deleted_at"),
            F.col("promotionItem_item_itemNameNat").alias("ITEM_SHORT_DESC_1"),
            F.col("promotionItem_promotionAction_commentNat").alias("COMMENT_FULL"),
            F.col("promotionItem_promotionAction_commentMerchandising1").alias("Bemerkung WG 1"),
            F.col("promotionItem_promotionAction_commentMerchandising2").alias("Bemerkung WG 2"),
            F.col("promotionItem_promotionAction_commentMerchandising3").alias("Bemerkung WG 3"),
            F.col("promotionItem_item_promotionSubDomain_shortDescription").alias("AKTIONS_CATEGORY"),
            F.col("promotionItem_promotionAction_promotionActionPlanning_storePlacement_description").alias(
                "storePlacement"
            ),
            F.col("promotionItem_promotionAction_flyerPosition").alias("FLYER_POSITION"),
            F.col("promotionItem_promotionAction_CampaignName").alias("KAMPAGNE"),
            F.col("promotionItem_figures_periodFigures_salesAmount_lPlus").alias("LIDL_PLUS_PROGNOSIS"),
            F.col("promotionItem_figures_periodFigures_advertisingWeek").alias("YEAR_WEEK"),
            F.col("promotionItem_palettFactor").alias("PACKAGE_BY_PALLET"),
            F.col("promotionItem_figures_periodFigures_amountTotal").alias("CAMPAIGN_AMOUNT"),
            F.col("promotionItem_figures_periodFigures_plannedPriceReduction_lPlus").alias("LP billiger %"),
            F.col("promotionItem_caseSize").alias("ITEM_BY_PACKAGE"),
            F.col("promotionItem_item_promotionDomain_shortDescription").alias("promotion_domain"),
            F.col("promotionItem_salesAmountTotal").alias("CAMPAIGN_AMOUNT_NEW"),
            F.col("promotionItem_item_itemStoreGroup_listType_value").alias("Listungsart"),
            **self.columns_to_load,
        )

        return data_out

    def set_default_valid_to_if_missing(self, data):
        """
        Impute end date of a promotion if it is not present. By APT default this equals 7 days.

        Args:
            data: promotion data

        Returns:
            A DataFrame of promotion data with imputed valid_to values

        """
        has_missing_valid_to_date = F.col("valid_to").isNull()
        has_valid_from_date = ~F.col("valid_from").isNull()
        add_default_valid_to_date = F.date_add(F.col("valid_from"), DEFAULT_APT_PROMOTION_LENGTH - 1)

        return data.withColumn(
            "valid_to",
            F.when(
                has_valid_from_date & has_missing_valid_to_date,
                add_default_valid_to_date,
            ).otherwise(F.col("valid_to")),
        )
