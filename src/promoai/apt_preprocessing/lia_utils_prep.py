"""
Promotionitem AIFS Data Read.

Description: This package processes raw promotionitem data to represent the state it will be
served in the feature store in the future.

Usage: Call the function extract_from_raw_promotionitem() on a promotionitem dataframe, with the start and
end dates for thetimeframe you are interested in (Format: "YYYY-MM-DD").
To get all relevant columns for your use case check the list below for the promotionitem columns and their APT
equivalents.

The possible promotionitem column names you can pass to the additional columns argument listed below.
Disclaimer: The following columns may or may not be in use for your country

promotionitem column name: APT column name
----------------------------------------------------------------------------------------------
promotionItem_figures_periodFigures_advertisingWeek: WT,
promotionItem_item_promotionDomain_shortDescription: Aktionsbereich,
promotionItem_item_promotionSubDomain_shortDescription: Aktionsunterbereich,
promotionItem_item_itemStoreGroup_listType_value: Listungsart,
promotionItem_promotionAction_pictureNumber: Bild,
promotionItem_promotionAction_promotionTypeInt: Aktionsart INT,
promotionItem_promotionAction_promotionTypeNat: Aktionsart NAT,
promotionItem_promotionAction_advertisingDays: Anz. Tage,
promotionItem_item_itemNumberOld: Art. Nr. alt,
promotionItem_item_brandName: Marke,
promotionItem_item_itemNameInt: Art. Bezeichnung DE,
promotionItem_item_itemNameNat: Art. Bezeichnung NAT,
promotionItem_item_bundleSize_amount: Ø Geb. Größe,
promotionItem_item_bundleSize_unit: Geb.Einheit,
promotionItem_item_itemGroup_subGroupNumber: UWG,
promotionItem_item_itemGroup_itemFamilyNumber: AF,
promotionItem_promotionAction_themeNumberNat: Thema Nr.,
promotionItem_promotionAction_themeNat: Thema,
promotionItem_figures_periodFigures_amountTotal: Menge,
promotionItem_figures_periodFigures_numberOfPallets_total: Anz. Pal.,
promotionItem_figures_periodFigures_piecesPerStore_total: Stk./Fil.,
promotionItem_figures_periodFigures_casesPerStore_total: Kol./Fil.,
promotionItem_figures_periodFigures_priceDifferencePercentage_total: billiger %,
promotionItem_figures_periodFigures_plannedTurnoverAction_total: Umsatz op. Plan neu,
promotionItem_figures_periodFigures_plannedPriceReduction_total: PV op. Plan,
promotionItem_promotionAction_flyerPosition: Pos. HZ,
promotionItem_promotionAction_commentNat: Bemerkung 1,
promotionItem_promotionAction_additionalCosts: sonstige Abgaben,
promotionItem_promotionAction_promotionPayments: Aktionsvergütung,
promotionItem_promotionAction_promotionActionPlanning_actionPrice_comment: VK Bemerkung,
promotionItem_promotionAction_commentAdvertising: Bemerkung Werbung,
promotionItem_promotionAction_promotionActionPlanning_storePlacement_description: Filialplatzierung NAT,
promotionItem_promotionAction_commentMerchandising1: Bemerkung WG 1,
promotionItem_promotionAction_commentMerchandising2: Bemerkung WG 2,
promotionItem_promotionAction_commentMerchandising3: Bemerkung WG 3,
promotionItem_figures_periodFigures_plannedTurnoverDifference_total: ∆ Umsatz op. Plan,
promotionItem_figures_periodFigures_palletsPerStore_total: Pal./Fil.,
promotionItem_promotionPlanning_salesPlanning_isWriteoff: Abschrift,
promotionItem_promotionPlanning_salesPlanning_salesQuota: Abverkaufsquote (%),
promotionItem_promotionPlanning_salesPlanning_reductionAmount: PV/Abschrift-Menge,
promotionItem_figures_periodFigures_salesAmount_lPlus: LP Menge,
promotionItem_figures_periodFigures_piecesPerStore_lPlus: LP Stk./Fil.,
promotionItem_figures_periodFigures_casesPerStore_lPlus: LP Kol./Fil.,
promotionItem_figures_periodFigures_numberOfPallets_lPlus: LP Pal./Fil.,
promotionItem_figures_periodFigures_plannedPriceReduction_lPlus: LP billiger %,
promotionItem_figures_periodFigures_plannedTurnoverAction_lPlus: LP Umsatz op. Plan neu,
promotionItem_figures_periodFigures_plannedTurnoverDifference_lPlus: LP ∆ Umsatz op. Plan,
promotionItem_figures_periodFigures_plannedProfitAction_lPlus: LP Rohertrag op. Plan neu,
promotionItem_item_isCatalogueItem: Katalog-Artikel,
promotionItem_item_sortCaseItemNumber: SK Art. Nr.,
promotionItem_item_isItemNumberWawiConfirmed: Freigabe ArtNr WaWi,
promotionItem_hasRegionalization: Regionalisiert,
promotionItem_promotionEndWeek: Aktionsdauer (bis Woche),
promotionItem_palettFactor: PF,
promotionItem_caseSize: KI,
promotionItem_figures_periodFigures_promotionWeek: Stand,
promotionItem_promotionAction_CampaignName: Kampagne
"""

import datetime
from functools import reduce
from operator import or_
from typing import Union

# no requirement to have pyspark installed locally
try:
    import pyspark.sql.functions as F
    import pyspark.sql.types as T
    from pyspark.sql import DataFrame
    from pyspark.sql.window import Window
except ImportError:
    pass

DEFAULT_APT_PROMOTION_LENGTH: int = 7


def transform_raw_promotionitem(
    df_apt_raw: DataFrame,
    start_date: Union[datetime.date, str],
    end_date: Union[datetime.date, str],
    additional_columns: Union[None, list[str], str, dict[str, str]] = None,
) -> DataFrame:
    """
    Transform raw promotionitem dataframe to exclude invalid promotions and deduplicate.

    Args:
        df_apt_raw (DataFrame): raw promotionitem data
        start_date (datetime.date | str): start Date for the timeframe of interest ("YYYY-MM-DD")
        end_date (datetime.date | str): end date for the timeframe of interest ("YYYY-MM-DD")
        additional_columns (None | list[str]): Additional columns to be included in the final
        DataFrame (see Module Docstring)

    Returns:
        A Dataframe of processed promotion data

    """
    data = df_apt_raw
    data = _get_renamed_casted_mandatory_columns(data, additional_columns)
    data = _set_default_valid_to_if_missing(data=data)
    data = _remove_row_entries_where_column_is_non_nullable(data=data)
    data = _convert_media_placement_list_to_string(data=data)
    (
        data_INT,
        data_NAT,
        data,
    ) = _get_latest_promotion_entries_with_deleted_promotions_excluded(data=data)
    data = _get_media_placements(data_INT, data_NAT, data)
    data = _filter_by_time_horizon(data, start_date, end_date)
    data = _explode_dates(data=data)
    data = _flag_duplicate_promotions(data=data)
    return _add_features(data=data)


def _get_renamed_casted_mandatory_columns(
    data: DataFrame,
    additional_columns: Union[None, list[str], str, dict[str, str]] = None,
) -> DataFrame:
    """
    Select relevant columns from promotionitem DataFrame and rename and cast them.

    Args:
        data (DataFrame): promotion data
        additional_columns (None | list[str]): additional columns to be included in final dataframe

    Returns:
        A DataFrame of promotion data containing only mandatory and additional columns

    """

    if not isinstance(additional_columns, (list, dict)):
        additional_columns = [additional_columns] if additional_columns else []
        rename_dict = None
    elif isinstance(additional_columns, dict):
        rename_dict = additional_columns.copy()
        additional_columns = list(additional_columns.keys())
    else:
        rename_dict = None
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
        F.col("promotionItem_promotionAction_promotionActionPlanning_advertisingMedia_description_distinct_set").alias(
            "media_placement_list"
        ),
        F.col("promotionItem_promotionAction_promotionActionPlanning_advertisingMedia_type0").alias(
            "media_placement_type"
        ),
        F.col("loaded_at").alias("source_loaded_at"),
        F.col("deleted_at"),
        *additional_columns,
    )

    if rename_dict:
        data_out = data_out.withColumnsRenamed(rename_dict)
    return data_out


def _set_default_valid_to_if_missing(data: DataFrame) -> DataFrame:
    """
    Impute end date of a promotion if it is not present. By APT default this equals 7 days.

    Args:
        data (DataFrame): promotion data

    Returns:
        A DataFrame of promotion data with imputed valid_to values

    """
    has_missing_valid_to_date = F.col("valid_to").isNull()
    has_valid_from_date = ~F.col("valid_from").isNull()
    add_default_valid_to_date = F.date_add(F.col("valid_from"), DEFAULT_APT_PROMOTION_LENGTH - 1)

    return data.withColumn(
        "valid_to",
        F.when(has_valid_from_date & has_missing_valid_to_date, add_default_valid_to_date).otherwise(F.col("valid_to")),
    )


def _remove_row_entries_where_column_is_non_nullable(data: DataFrame) -> DataFrame:
    """
    Remove rows that contain null values in columns that should be not be nunnable.

    Args:
        data (DataFrame): promotion data

    Returns:
        A DataFrame of promotion data without erroneous rows

    """
    # Currency columns are excluded to limit amount of lost promotions, you can include the filter if it is unclear
    # which currency was used
    non_nullable_columns = [
        "country_code",
        "item_number",
        "valid_from",
        "default_price",
        #    "selling_currency",
        "discount_price",
        #    "discount_currency",
    ]
    condition = reduce(or_, [F.col(c).isNull() for c in non_nullable_columns])
    return data.filter(~condition)


def _convert_media_placement_list_to_string(data: DataFrame) -> DataFrame:
    """
    Convert media placement from a list to a string.

    Args:
        data (DataFrame): promotion data

    Returns:
        A DataFrame of promotion data with string media placements

    """
    return data.withColumn("media_placement_list", F.concat_ws(", ", F.col("media_placement_list")))


def _get_latest_promotion_entries_with_deleted_promotions_excluded(
    data: DataFrame,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """
    Get each promotions' latest entries that were not flagged as deleted.

    Three entries are obtained: Two for each Werbemittel types (INT & NAT),
    as well as the most recent disregarding Werbemittel types.

    Args:
        data (DataFrame): promotion data

    Returns:
        Three DataFrames with the latest entry for each promotion, depending on media_placement type:
        1. promotion data with only latest entries, where media_placement_type is "INT"
        2. promotion data with only latest entries, where media_placement_type is "NAT"
        3. promotion data with only latest entries, disregarding media_placement_type

    """
    _row_number = "_row_number"
    window_spec = Window.partitionBy("promotion_id").orderBy(F.desc("dm_at"))
    latest_active_promotion_entry_INT = (
        (F.col(_row_number) == 1) & (F.col("deleted_at").isNull()) & (F.col("media_placement_type") == "INT")
    )
    latest_active_promotion_entry_NAT = (
        (F.col(_row_number) == 1) & (F.col("deleted_at").isNull()) & (F.col("media_placement_type") == "NAT")
    )

    latest_active_promotion_entry = (F.col(_row_number) == 1) & (F.col("deleted_at").isNull())

    windowed_data = data.withColumn(_row_number, F.row_number().over(window_spec))
    return (
        windowed_data.filter(latest_active_promotion_entry_INT).drop(_row_number),
        windowed_data.filter(latest_active_promotion_entry_NAT).drop(_row_number),
        windowed_data.filter(latest_active_promotion_entry).drop(_row_number),
    )


def _get_media_placements(data_INT: DataFrame, data_NAT: DataFrame, data: DataFrame) -> DataFrame:
    """
    Use the two latest entries of each Werbemittel Type to create columns media_placement_NAT and media_placement_INT.

    Args:
        data_INT (DataFrame): promotion data containing last entry for each promotion
        where media_placement_type is "INT"
        data_NAT (DataFrame): promotion data containing last entry for each promotion
        where media_placement_type is "NAT"
        data (DataFrame): promotion data containing last entry for each promotion disregarding media_placement_type

    Returns:
        A DataFrame of promotion data with added media placement columns.

    """
    data = data.drop("media_placement_list")
    data = data.join(
        data_NAT.select(
            F.col("promotion_id"),
            F.col("media_placement_list").alias("media_placement_NAT"),
        ),
        on="promotion_id",
        how="left",
    )
    data = data.join(
        data_INT.select(
            F.col("promotion_id"),
            F.col("media_placement_list").alias("media_placement_INT"),
        ),
        on="promotion_id",
        how="left",
    )
    return data


def _filter_by_time_horizon(
    data: DataFrame,
    start_date: Union[datetime.date, str],
    end_date: Union[datetime.date, str],
) -> DataFrame:
    """
    Filter the data to be between start and end date.

    Args:
        data (DataFrame):
        start_date (datetime.date | str): start date to filter out promotions with earlier valid_from values
        end_date (datetime.date | str): end date to filter out promotions with later valid_to values

    Returns:
         A Dataframe of promotion data which are in a specified time horizon

    """
    time_horizon_data = data.filter(F.col("valid_from") >= start_date)
    return time_horizon_data.filter(F.col("valid_to") <= end_date)


def _explode_dates(data: DataFrame) -> DataFrame:
    """
    Split each promotion into multiple rows for each date it is active. This date is indicated in a new date column.

    Args:
        data (DataFrame): promotion data

    Returns:
        A DataFrame of promotion data, where each promotion is split into rows for each active day.

    """
    _date_range = "_date_range"
    date_sequence = data.withColumn(
        _date_range,
        F.sequence(F.col("valid_from"), F.col("valid_to"), F.expr("interval 1 day")),
    )
    return (
        date_sequence.where(F.col("valid_from") <= F.col("valid_to"))
        .select("*", F.explode(F.col(_date_range)).alias("date"))
        .drop(F.col(_date_range))
    )


def _flag_duplicate_promotions(data: DataFrame) -> DataFrame:
    """
    Check for duplicate entries for a promotion and flags those who have duplicates.

    Args:
        data (DataFrame): promotion data

    Returns:
        A DataFrame with flagged duplicate promotions.

    """
    columns = ["country_code", "item_number", "date"]
    window_spec = Window.partitionBy(columns).orderBy(F.desc("dm_at"))
    has_duplicates = F.count("item_number").over(window_spec) > 1
    windowed_data = data.withColumn(
        "_is_duplicate",
        F.when(has_duplicates, F.lit(col=True)).otherwise(F.lit(col=False)),
    )
    return windowed_data.withColumn(
        "_duplicate_count",
        F.count("_is_duplicate").over(window_spec).cast(T.IntegerType()),
    )


def _add_features(data: DataFrame) -> DataFrame:
    """
    Add additional features promotion length, days since promo start, and days to promo end.

    Args:
        data (DataFrame): promotion data

    Returns:
        A DataFrame of promotion data with added date and promotion length columns.

    """
    data = _add_promotion_length(data)
    data = _add_days_since_promo_start(data)
    data = _add_days_to_promo_end(data)

    return data


def _add_promotion_length(data: DataFrame) -> DataFrame:
    """
    Add column promotion_length, which contains length of promotion in days.

    Args:
        data (DataFrame): promotion data

    Returns:
        A DataFrame of promotion data with added promotion_length column.

    """
    promotion_length = F.datediff(F.col("valid_to"), F.col("valid_from")) + 1
    return data.withColumn(
        "promotion_length",
        F.when(promotion_length > 0, promotion_length).otherwise(F.lit(0)).cast(T.ShortType()),
    )


def _add_days_since_promo_start(data: DataFrame) -> DataFrame:
    """
    Add column days_since_promo_start, which contains the number of days that have passed since the promotion started.

    Args:
        data (DataFrame): promotion data

    Returns:
        A Dataframe with an additional column that counts days since the promotion has started.

    """
    return data.withColumn(
        "days_since_promo_start",
        F.datediff(F.col("date"), F.col("valid_from")).cast(T.ShortType()),
    )


def _add_days_to_promo_end(data: DataFrame) -> DataFrame:
    """
    Add column days_to_promo_end, which contains the number of days left until the promotion ends.

    Args:
        data (DataFrame): promotion data

    Returns:
        A Dataframe with an additional column that counts days left until the promotion ends.

    """
    return data.withColumn(
        "days_to_promo_end",
        F.datediff(F.col("valid_to"), F.col("date")).cast(T.ShortType()),
    )
