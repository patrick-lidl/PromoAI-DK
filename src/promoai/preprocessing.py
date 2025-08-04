import numpy as np
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.constants import ASSORTMENT, GENERAL_LIDL_PLUS_COUPONS, IN_OUT, LIDL_PLUS, NORMAL, SEASON
from promoai.utils import change_day_to_monday, create_year_week_from_date, full_union, get_salary_week


class Preprocessing(Pipeline):
    tables_to_save_on_snowflake = ["preprocessed_data"]

    def run_content(
        self,
        apt_promo_extract: DataFrame,
        sales_table: DataFrame,
        item_info: DataFrame,
        price_index: DataFrame,
        lidl_plus_data: DataFrame,
        lidl_plus_customer_share: DataFrame,
        promo_potential_purchases: DataFrame,
    ) -> dict[str, DataFrame]:
        """Filters data, apply item scope (based on filters) and aggregates to weekly level.
        Returns time series data that the models will be train on, as well as partitioned version of
        input tables that will be used in dashboard.
        """

        sales_table = self.windsorize_buying_price(sales_table)

        df = self.define_promo_purchases(sales_table, apt_promo_extract, lidl_plus_data)
        df = self.aggregate_to_weekly_level(df)
        df = self.add_promo_data(df, apt_promo_extract)
        df = self.join_item_info(df, item_info)
        df = self.join_promo_potential(df, promo_potential_purchases)
        df = self.add_scope_columns_sales(df)
        df = self.add_promo_features(df)

        purchases_prices_promo, non_promo_price_in_out = self.create_non_promo_price_in_out(df, price_index)

        purchases_prices_promo = self.correct_historical_lp_promos(purchases_prices_promo, lidl_plus_customer_share)

        return {
            "preprocessed_data": df,
            "purchases_prices_promo": purchases_prices_promo,
            "non_promo_price_in_out": non_promo_price_in_out,
        }

    def correct_historical_lp_promos(
        self, purchases_prices_promo: DataFrame, lidl_plus_customer_share: DataFrame
    ) -> DataFrame:
        """Correct LIDL PLUS promotions for rising user level.

        Over the past, LIDL PLUS has rising level of users.
        Therefore when using past data, the model will be biased downwards.
        Correct for this here.

        Create a correction factor, by dividing the latest median of a moving median. Correct the potential purchases of
        LP promotions (later used to calculate promotion uplift) by the correction factor.
        """

        _WINDOW = 4
        _ROLLING_LP_CUSTOMER_SHARE = "ROLLING_LP_CUSTOMER_SHARE"
        _LP_CORRECTION_FACTOR = "LP_GROWTH_CORRECTION_FACTOR"

        if purchases_prices_promo.query(f"{c.CAMPAIGN_TYPE} == '{LIDL_PLUS}'").empty or lidl_plus_customer_share.empty:
            return purchases_prices_promo

        # Calculate the rolling LP customer share and backfill missing values
        lidl_plus_customer_share = lidl_plus_customer_share.sort_values(["YEAR", "WEEK"])
        lidl_plus_customer_share[_ROLLING_LP_CUSTOMER_SHARE] = (
            lidl_plus_customer_share[c.LP_CUSTOMER_SHARE].rolling(window=_WINDOW).median().bfill()
        )

        # Calculate the LP correction factor and fill missing values with 1
        lidl_plus_customer_share[_LP_CORRECTION_FACTOR] = (
            lidl_plus_customer_share[_ROLLING_LP_CUSTOMER_SHARE].iloc[-1]
            / lidl_plus_customer_share[c.LP_CUSTOMER_SHARE]
        ).fillna(1)

        # Merge the correction factor into the purchases_prices_promo DataFrame
        df_lp_correction_factor = lidl_plus_customer_share[[c.YEAR, c.WEEK, _LP_CORRECTION_FACTOR]]
        merged_df = purchases_prices_promo.merge(
            df_lp_correction_factor,
            on=[c.YEAR, c.WEEK],
            validate="m:1",
            how="left",
        )

        # Apply the correction factor to potential purchases
        merged_df[c.POTENTIAL_PURCHASES] = np.where(
            (merged_df[c.CAMPAIGN_TYPE] == LIDL_PLUS) & ~merged_df[_LP_CORRECTION_FACTOR].isna(),
            merged_df[c.POTENTIAL_PURCHASES] * merged_df[_LP_CORRECTION_FACTOR],
            merged_df[c.POTENTIAL_PURCHASES],
        )

        # Drop the correction factor column
        merged_df = merged_df.drop(columns=[_LP_CORRECTION_FACTOR])

        return merged_df

    def join_item_info(self, df: DataFrame, item_info: DataFrame) -> DataFrame:
        """Apply item scope by joining with"""
        df = df.merge(
            item_info[
                [
                    c.SRC_ORIG_ITEM_NR,
                    c.DAT_REC_START,
                    c.DAT_REC_END,
                    c.CATEGORY_1,
                    c.CATEGORY_2,
                    c.ITEM_SHORT_DESCRIPTION,
                    c.TYPE,
                    c.ACTIVE_FLAG,
                    c.VAT,
                    c.SHELFLIFE_STORE,
                ]
            ],
            how="left",
            validate="m:m",
        )

        if df.empty:
            raise ValueError("No data after applying item scope")

        no_join = df[c.TYPE].isna()
        one_join = df.groupby([c.SRC_ORIG_ITEM_NR, c.DATE])[c.DATE].transform("size") == 1
        date_filter = (df[c.DATE] >= df[c.DAT_REC_START]) & (df[c.DATE] <= df[c.DAT_REC_END])
        df = df[no_join | one_join | date_filter]

        df[c.ACTIVE_FLAG] = df[c.ACTIVE_FLAG].fillna(False).astype(bool)

        if df.empty:
            raise ValueError("No data after applying date scope")

        return df

    def aggregate_to_weekly_level(self, df: DataFrame) -> DataFrame:
        """Aggregates the data from daily to weekly level"""

        df[c.DATE] = change_day_to_monday(df[c.DATE])

        aggregated = df.groupby([c.SRC_ORIG_ITEM_NR, c.DATE], as_index=False).agg(
            {
                c.PURCHASES: "sum",
                c.PURCHASES_PROMO: "sum",
                c.TURNOVER: "sum",
                c.TURNOVER_PROMO: "sum",
                c.TURNOVER_CAMPAIGN_PERIOD: "sum",
                c.PRICE: "mean",
                # the following columns are related to buying prices, and we use first instead of mean
                # to be robust for changing currencies (otherwise it might change sek to eur
                # and mean doesn't mean anything and currency is inconsistent)
                c.BUYING_CURRENCY: "first",
                c.PRICE_BUYING: "first",
                c.PRICE_BUYING_ORIGINAL_CURRENCY: "first",
                c.SUPPLIER: "first",
                c.DAT_VALID_UNTIL: "first",
            }
        )

        aggregated = create_year_week_from_date(aggregated)
        return aggregated

    def add_promo_features(self, df: DataFrame) -> DataFrame:
        """Add features related to promotion"""
        # Clip promo price to ordinary price, shouldn't happen but happens rarely
        df[c.PROMO_PRICE] = np.where(
            df[c.PROMO_PRICE].isna(), df[c.PROMO_PRICE], df[[c.PROMO_PRICE, c.PRICE]].min(axis=1)
        )

        df[c.PROMO_DEPTH] = np.where(
            df[c.PROMO_PRICE].isna(), df[c.PROMO_PRICE], (df[c.PROMO_PRICE] / df[c.PRICE]).fillna(1)
        )
        df[c.SALARY_WEEK] = get_salary_week(df[c.DATE])

        return df

    def filter_minimum_last_promo_data(
        self, df: DataFrame, apt_promo_extract: DataFrame, min_last_promo_date: str
    ) -> DataFrame:
        """Filters items that had no promo after min_last_promo_date"""
        return df.merge(
            apt_promo_extract[apt_promo_extract[c.DATE] >= min_last_promo_date][c.SRC_ORIG_ITEM_NR].drop_duplicates()
        )

    def windsorize_buying_price(self, df: DataFrame) -> DataFrame:
        """Limit extreme values by cutting off at quantile val"""
        margin = df[c.PRICE_BUYING] / df[c.PRICE]
        lower_margin = margin.quantile(0.01)
        upper_margin = margin.quantile(0.99)
        df[c.PRICE_BUYING] = margin.clip(lower=lower_margin, upper=upper_margin) * df[c.PRICE]

        self.log_metric("lower_margin", lower_margin)
        self.log_metric("upper_margin", upper_margin)

        return df

    def add_promo_data(self, df: DataFrame, apt_promo_extract: DataFrame) -> DataFrame:
        _APT_COLUMNS = [
            c.DATE,
            c.PROMO_PRICE,
            c.SRC_ORIG_ITEM_NR,
            c.IS_PROMO,
            c.CAMPAIGN_TYPE,
            c.CAMPAIGN_AMOUNT,
            c.IN_AD,
            c.COMMENT,
            c.START_DAY,
            c.END_DAY,
            c.LIDL_PLUS_CATEGORY,
            *self.config.get("apt_feature_columns", [c.BILLBOARD, c.GABLE, c.TV, c.PAGE_ONE]),
        ]

        df = df.merge(apt_promo_extract[_APT_COLUMNS], how="left", on=[c.SRC_ORIG_ITEM_NR, c.DATE], validate="1:1")

        df[c.IS_PROMO] = df[c.IS_PROMO].fillna(False)
        df[c.CAMPAIGN_TYPE] = df[c.CAMPAIGN_TYPE].fillna("NO_CAMPAIGN")

        # set nan for non promos
        for column in [c.PROMO_PRICE, c.CAMPAIGN_AMOUNT]:
            df[column] = df[column].where(df[c.IS_PROMO], None)

        return df

    def define_promo_purchases(
        self, df: DataFrame, apt_promo_extract: DataFrame, lidl_plus_data: DataFrame
    ) -> DataFrame:
        """
        Merges sales, apt, and lidl plus data.
        Args:
            df: The sales data
            apt_promo_extract: The APT data
            lidl_plus_data: The lidl plus data

        Returns:
        The merged data.
        """
        _MONDAY = "MONDAY"
        apt = apt_promo_extract[
            [
                c.DATE,
                c.IS_PROMO,
                c.SRC_ORIG_ITEM_NR,
                c.FIRST_PROMO_DAY,
                c.LAST_PROMO_DAY,
                c.CAMPAIGN_TYPE,
                c.PROMO_PRICE,
            ]
        ].rename(columns={c.DATE: _MONDAY})

        # filter lidl plus data and sum for each item and day
        lidl_plus_data = (
            lidl_plus_data[lidl_plus_data[c.LIDL_PLUS_CATEGORY].isin(GENERAL_LIDL_PLUS_COUPONS)]
            .groupby([c.SRC_ORIG_ITEM_NR, c.DATE])[[c.LIDL_PLUS_DISCOUNT_USES, c.TURNOVER_LIDL_PLUS]]
            .sum()
            .reset_index()
        )

        # Add lidl plus data to the sales data
        df = df.merge(lidl_plus_data, how="left", on=[c.SRC_ORIG_ITEM_NR, c.DATE], validate="1:1")

        df[_MONDAY] = change_day_to_monday(df[c.DATE])

        # m:1 since left is daily and right weekly
        df = df.merge(apt, how="left", on=[c.SRC_ORIG_ITEM_NR, _MONDAY], validate="m:1")

        df[c.IS_PROMO] = (
            df[c.IS_PROMO].fillna(0) * (df[c.DATE] >= df[c.FIRST_PROMO_DAY]) * (df[c.DATE] <= df[c.LAST_PROMO_DAY])
        ).astype(bool)

        # same as turnover promo except for LP
        df[c.TURNOVER_CAMPAIGN_PERIOD] = df[c.TURNOVER] * df[c.IS_PROMO]

        # replace purchases and turnover with LP data for LP promos
        for column_out, normal_column, lidl_plus_column in (
            (c.PURCHASES_PROMO, c.PURCHASES, c.LIDL_PLUS_DISCOUNT_USES),
            (c.TURNOVER_PROMO, c.TURNOVER, c.TURNOVER_LIDL_PLUS),
        ):
            df[column_out] = df[c.IS_PROMO] * df[normal_column].where(
                df[c.CAMPAIGN_TYPE] != LIDL_PLUS, df[lidl_plus_column]
            )

        return df

    def add_scope_columns_sales(self, df: DataFrame) -> DataFrame:
        """
        Adds a flag to df indicating whether the promo is in scope or not.
        """
        is_active = df[c.ACTIVE_FLAG]
        is_standard_promo = df[c.CAMPAIGN_TYPE] == NORMAL
        is_lp_promo = df[c.CAMPAIGN_TYPE] == LIDL_PLUS
        in_ad = df[c.IN_AD]
        has_promo_purchases = df[c.PURCHASES_PROMO] > 0
        reasonable_potential = ~(df[c.POTENTIAL_PURCHASES] / df[c.PURCHASES_PROMO] > 3)
        CATEGORY_IN_SCOPE_PROMO = [ASSORTMENT, IN_OUT, SEASON]

        category_in_scope = df[c.CATEGORY_1].str.contains("|".join(CATEGORY_IN_SCOPE_PROMO))

        include = df[c.CATEGORY_2] != "Artikel pauschal"  # not really items but rather gift cards, pant

        weeks_in_current_type = df.groupby([c.SRC_ORIG_ITEM_NR, c.TYPE])[c.DATE].rank()
        is_assortment = df[c.TYPE] == ASSORTMENT

        df[c.PROMO_MODEL_IN_SCOPE] = (
            (is_standard_promo | is_lp_promo)
            & in_ad
            & category_in_scope
            & is_active
            & has_promo_purchases
            & reasonable_potential
            & include
            & ((weeks_in_current_type > 4) | ~is_assortment)  # grace period for new assortment
        )

        return df

    def create_non_promo_price_in_out(
        self, purchases_prices_promo: DataFrame, price_index: DataFrame
    ) -> tuple[DataFrame, DataFrame]:
        """
        Calculates non-promotional prices for products in the "IN_OUT" category.
        Args:
            purchases_prices_promo: DF containing information about purchases, prices, and promotions.
            price_index: DF containing a price index for each week to adjust for inflation.

        Returns:
            A tuple containing the updated purchases_prices_promo dataframe and a dataframe with calculated prices for
            "IN_OUT" products.
        """
        purchases_prices_promo = purchases_prices_promo[purchases_prices_promo[c.PROMO_MODEL_IN_SCOPE]].drop(
            columns=[c.PROMO_MODEL_IN_SCOPE]
        )
        df = purchases_prices_promo[purchases_prices_promo[c.CATEGORY_1] == IN_OUT]

        DEFAULT_PROMO = 0.8
        _PROMO_PRICE_ADJUSTED = "PROMO_PRICE_ADJUSTED"
        _TEMP_PRICE = "TEMP_PRICE"

        df = df.merge(price_index)

        df[_PROMO_PRICE_ADJUSTED] = df[c.PROMO_PRICE] / df[c.PRICE_INDEX]
        df = (
            (df.groupby([c.SRC_ORIG_ITEM_NR])[_PROMO_PRICE_ADJUSTED].mean() / DEFAULT_PROMO).clip(
                lower=df.groupby([c.SRC_ORIG_ITEM_NR])[_PROMO_PRICE_ADJUSTED].max()
            )
        ).reset_index()
        df.columns = [c.SRC_ORIG_ITEM_NR, _TEMP_PRICE]

        df = full_union(price_index, df)

        df[_TEMP_PRICE] *= df[c.PRICE_INDEX]

        purchases_prices_promo = purchases_prices_promo.merge(df[[c.SRC_ORIG_ITEM_NR, c.DATE, _TEMP_PRICE]], how="left")

        purchases_prices_promo[c.PRICE] = purchases_prices_promo[c.PRICE].where(
            purchases_prices_promo[c.CATEGORY_1] != IN_OUT, purchases_prices_promo[_TEMP_PRICE]
        )
        purchases_prices_promo = purchases_prices_promo.drop(columns=[_TEMP_PRICE])
        df = df.rename(columns={_TEMP_PRICE: c.PRICE})

        return purchases_prices_promo, df[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PRICE]]

    @staticmethod
    def join_promo_potential(df: DataFrame, promo_potential: DataFrame) -> DataFrame:
        return df.merge(
            promo_potential[[c.DATE, c.SRC_ORIG_ITEM_NR, c.POTENTIAL_PURCHASES]],
            on=[c.DATE, c.SRC_ORIG_ITEM_NR],
            validate="1:1",
            how="left",
        )
