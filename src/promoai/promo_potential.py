import duckdb.experimental.spark.sql.functions as F
from duckdb.experimental.spark.sql.dataframe import DataFrame as DuckDataFrame
from infrastructure_api import Pipeline
from infrastructure_api.utils import SparkSessionType, get_spark_session

import promoai.columns as c


class PromoPotential(Pipeline):
    tables_to_save_on_snowflake = ["promo_potential_purchases_dashboard"]

    def run_content(
        self,
        daily_promo_sales: DuckDataFrame,
        active_item_info: DuckDataFrame,
        shelflife: DuckDataFrame,
        apt_promo_extract: DuckDataFrame,
    ) -> dict[str, "DuckDataFrame"]:
        """
        Calculates potential purchases (curve) for different levels of aggregation

        Args:
            daily_promo_sales: Daily sales data of promo items
            active_item_info: Item info data
            apt_promo_extract: Included in order to make sure this runs after ProcessApt since daily_promo_sales is
                taking apt_promo_extract from Snowflake, which is not taken into account in pipeline ordering

        Returns:
            promo_potential_purchases:
                Potential purchases for promo items in a week
            promo_potential_purchases_full:
                Potential purchases and curve for promo items in specific stores in a day
            promo_potential_purchases_curve:
                Potential purchases curve for promo items in a week
            promo_potential_purchases_curve_by_category:
                Potential purchases curve for item categories on specific days of the week
            promo_potential_purchases_curve_by_category_days:
                Potential purchases curve for item categories on specific start and end days of the week
        """

        df, curve = self.create_promo_potential(daily_promo_sales)

        output_by_week = self.create_output_by_week(df)

        item_info = (
            active_item_info.select([c.SRC_ORIG_ITEM_NR, c.CATEGORY_1, c.CATEGORY_2, "SUB_ITEM_GRP_NAME"])
            .alias("active_item_info")
            .join(
                other=shelflife.select([c.SRC_ORIG_ITEM_NR, "STORE_SHELFLIFE"]).alias("shelflife"),
                on=[c.SRC_ORIG_ITEM_NR],
                how="left",
            )
        )

        curve_by_category = self.create_curve_by_category(item_info, curve, categories=[c.CATEGORY_2])
        curve_by_category_days = self.create_curve_by_category_days(curve_by_category, categories=[c.CATEGORY_2])

        df = df.withColumn("WEEKDAY", F.expr(f"strftime('%a', {c.DATE})"))

        output_to_dashboard = (
            df.groupBy([c.YEAR_WEEK, c.SRC_ORIG_ITEM_NR, c.DATE, c.WEEKDAY])
            .agg(F.sum(c.POTENTIAL_PURCHASES).alias(c.POTENTIAL_PURCHASES))
            .join(item_info, on=[c.SRC_ORIG_ITEM_NR], how="inner")
        )

        df = df.drop("WEEKDAY")

        return {
            "promo_potential_purchases": output_by_week,
            "promo_potential_purchases_full": df,
            "promo_potential_purchases_curve": curve,
            "promo_potential_purchases_curve_by_category": curve_by_category,
            "promo_potential_purchases_curve_by_category_days": curve_by_category_days,
            "promo_potential_purchases_dashboard": output_to_dashboard,
        }

    def create_curve_by_category_days(
        self, promo_potential_purchases_curve_by_category: "DuckDataFrame", categories: list[str]
    ) -> "DuckDataFrame":
        spark = get_spark_session(SparkSessionType.duckdb)

        days_of_week_range = range(len(self.config.days_of_week_stores_opened))

        start_df = spark.createDataFrame([(i,) for i in days_of_week_range], [c.START_DAY])
        end_df = spark.createDataFrame([(i,) for i in days_of_week_range], [c.END_DAY])

        days = (
            start_df.crossJoin(end_df)
            .filter(F.col(c.START_DAY) <= F.col(c.END_DAY))
            .withColumn("DAY", F.sequence(c.START_DAY, c.END_DAY))
            .withColumn("DAY", F.expr("unnest(DAY)"))
        )

        day_index = {index: day for index, day in enumerate(self.config.days_of_week_stores_opened)}
        mapping_df = spark.createDataFrame(day_index.items(), ["INDEX", "DAY_NAME_STR"])

        # replace numeric date indices with str
        for column in [c.START_DAY, c.END_DAY, "DAY"]:
            days = (
                days.alias("days")
                .join(
                    mapping_df.alias("mapping"),
                    on=F.col(f"days.{column}") == F.col("mapping.INDEX"),
                )
                .drop("INDEX", column)
                .withColumnRenamed("DAY_NAME_STR", column)
            )

        return (
            promo_potential_purchases_curve_by_category.alias("curve")
            .join(days.alias("days"), on=["DAY"], how="inner")
            .groupBy([c.START_DAY, c.END_DAY, *categories])
            .agg(F.sum(c.CURVE).alias(c.CURVE))
        )

    def create_curve_by_category(
        self, item_info: "DuckDataFrame", curve: "DuckDataFrame", categories: list[str]
    ) -> "DuckDataFrame":
        _SUM_CURVE = "SUM_CURVE"

        return (
            curve.join(
                item_info.select([c.SRC_ORIG_ITEM_NR, *categories]),
                on=[c.SRC_ORIG_ITEM_NR],
                how="inner",
            )
            .withColumn("DAY", F.expr(f"upper(strftime('%a', {c.DATE}))"))
            .groupBy([*categories, "DAY"])
            .agg(F.mean(c.CURVE).alias(c.CURVE))
            .withColumn(_SUM_CURVE, F.expr(f"SUM({c.CURVE}) OVER (PARTITION BY {', '.join(categories)})"))
            .withColumn(c.CURVE, F.col(c.CURVE) / F.col(_SUM_CURVE))
            .drop(_SUM_CURVE)
        )

    def create_output_by_week(self, sdf: "DuckDataFrame") -> "DuckDataFrame":
        return (
            sdf
            # change day to monday (first day of week)
            .withColumn(c.DATE, F.expr(f"strptime(strftime('%G%V1', {c.DATE}),  '%G%V%w')"))
            .groupBy([c.SRC_ORIG_ITEM_NR, c.DATE])
            .agg(
                F.sum(c.PURCHASES).alias(c.PURCHASES),
                F.sum(c.POTENTIAL_PURCHASES).alias(c.POTENTIAL_PURCHASES),
            )
        )

    def create_promo_potential(self, daily_promo_sales: "DuckDataFrame") -> tuple["DuckDataFrame", "DuckDataFrame"]:
        # Add the week of year column
        daily_promo_sales = (
            daily_promo_sales.withColumn(c.PURCHASES, F.col(c.PURCHASES).cast("float"))
            .withColumn(c.YEAR_WEEK, F.expr(f"strftime('%G-W%V', {c.DATE})"))
            .withColumn(c.DATE, F.col(c.DATE).cast("datetime"))
        )

        sdf_shell_date_yw_item = daily_promo_sales.select([c.DATE, c.YEAR_WEEK, c.SRC_ORIG_ITEM_NR]).dropDuplicates()
        sdf_shell_store = daily_promo_sales.select([c.STORE_ID]).dropDuplicates()
        sdf_shell = sdf_shell_date_yw_item.crossJoin(sdf_shell_store)

        sdf = (
            sdf_shell.alias("shell")
            .join(
                daily_promo_sales.alias("data"),
                on=[c.DATE, c.YEAR_WEEK, c.SRC_ORIG_ITEM_NR, c.STORE_ID],
                how="left",
            )
            .withColumn(
                c.PURCHASES, F.when(F.col(c.PURCHASES).isNull(), 0).otherwise(F.col(c.PURCHASES))
            )  # unfortunately no fillna in duck spark api
            .withColumn(
                "HIGHEST_WEEKLY_VALUE",
                F.expr(f"MAX({c.PURCHASES}) OVER (PARTITION BY {c.YEAR_WEEK}, {c.STORE_ID}, {c.SRC_ORIG_ITEM_NR})"),
            )
            .filter(F.col("HIGHEST_WEEKLY_VALUE") > 0)
            .withColumn("CENSORED", F.col("HIGHEST_WEEKLY_VALUE") * 0.1 > F.col(c.PURCHASES))
        )

        # A country level out-of-stock situation given an item is defined as 80% of stores experiencing at least
        # one censored day during the week
        # This is to avoid having a large amount of potential purchases, even though only a small number
        # of stores experienced an OOS situation, and its most likely caused by suboptimal allocation to the stores

        censored_stores_share = (
            sdf.groupBy(c.STORE_ID, c.YEAR_WEEK, c.SRC_ORIG_ITEM_NR)
            .agg(F.max("CENSORED").alias("WEEK_IS_CENSORED"))
            .groupBy(c.YEAR_WEEK, c.SRC_ORIG_ITEM_NR)
            .agg((F.sum("WEEK_IS_CENSORED") / F.count("WEEK_IS_CENSORED")).alias("CENSORED_STORES_SHARE"))
            .withColumn(
                "COUNTRY_LEVEL_OOS",
                F.when(
                    F.col("CENSORED_STORES_SHARE") > self.config.get("censored_stores_threshold", 0),
                    1,
                ).otherwise(0),
            )
            .drop("CENSORED_STORES_SHARE")
        )

        store_promo_weeks_never_censored = (
            sdf.withColumn(
                "WEEK_IS_CENSORED",
                F.expr(f"MAX(CENSORED) OVER (PARTITION BY {c.STORE_ID}, {c.SRC_ORIG_ITEM_NR}, {c.YEAR_WEEK})") == 1,
            )
            .filter(~sdf["WEEK_IS_CENSORED"])
            .drop("WEEK_IS_CENSORED")
        )

        curve = (
            store_promo_weeks_never_censored.groupBy([c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK, c.DATE])
            .agg(F.mean(c.PURCHASES).alias(c.CURVE))
            .withColumn("CURVE_SUM", F.expr(f"SUM({c.CURVE}) OVER (PARTITION BY {c.SRC_ORIG_ITEM_NR}, {c.YEAR_WEEK})"))
            .withColumn(c.CURVE, F.col(c.CURVE) / F.col("CURVE_SUM"))
            .withColumn(
                c.CURVE, F.expr(f"CAST(ROUND({c.CURVE}, 4) as FLOAT)")
            )  # drop unnecessary decimals and cast to save memory
            .drop("CURVE_SUM")
        )

        sdf = sdf.join(curve.alias("curve"), on=[c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK, c.DATE])

        aggregated = (
            sdf.filter(~F.col("CENSORED"))
            .groupBy([c.STORE_ID, c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK])
            .agg(
                F.sum(c.CURVE).alias(c.CURVE),
                F.sum(c.PURCHASES).alias(c.PURCHASES),
            )
            .withColumn(c.POTENTIAL_PURCHASES, F.col(c.PURCHASES) / F.col(c.CURVE))
            .drop(c.CURVE, c.PURCHASES)
        )

        sdf = (
            sdf.join(aggregated.alias("aggregated"), on=[c.STORE_ID, c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK])
            .join(censored_stores_share.alias("censored_stores"), on=[c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK])
            .withColumn(
                c.POTENTIAL_PURCHASES,
                (
                    F.when(
                        F.col("CENSORED")
                        & F.col("COUNTRY_LEVEL_OOS")
                        # TODO:
                        # For weeks, where 100% of stores are censored, the potential purchases cannot be calculated
                        # For now resolve by using PURCHASES in those cases, but this should be improved,
                        # because especially in those cases, the POTENTIAL_PURCHASES are relevant
                        & ~F.col(c.POTENTIAL_PURCHASES).isNull()
                        & ~F.col(c.CURVE).isNull(),
                        F.col(c.POTENTIAL_PURCHASES) * F.col(c.CURVE),
                    ).otherwise(F.col(c.PURCHASES))
                ),
            )
            .withColumn(c.POTENTIAL_PURCHASES, F.expr(f"CAST(ROUND({c.POTENTIAL_PURCHASES}, 4) as FLOAT)"))
        )

        return sdf, curve
