import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.utils.columns as c
from promoai.utils.misc import (
    change_day_to_monday,
    create_shell,
    create_year_week_from_date,
    full_union,
)


class PromoPotential(Pipeline):
    def run_content(self, daily_promo_sales: DataFrame, active_item_info: DataFrame) -> dict[str, DataFrame]:
        """
        Calculates potential purchases (curve) for different levels of aggregation

        Args:
            daily_promo_sales: Daily sales data of promo items
            active_item_info: Item info data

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
        df = daily_promo_sales.copy()

        df = create_year_week_from_date(df, create_year_column=False, create_week_column=False)

        df = create_shell(df, [[c.DATE, c.YEAR_WEEK, c.SRC_ORIG_ITEM_NR], [c.STORE_ID]], [c.PURCHASES])

        df[c.PURCHASES] = df[c.PURCHASES].astype(float)

        df["HIGHEST_WEEKLY_VALUE"] = df.groupby([c.YEAR_WEEK, c.STORE_ID, c.SRC_ORIG_ITEM_NR])[c.PURCHASES].transform(
            "max"
        )

        df = df[df["HIGHEST_WEEKLY_VALUE"] > 0]

        # Censor rows with notable low purchases in order to not distort calculation for promo potential curve
        df["CENSORED"] = df["HIGHEST_WEEKLY_VALUE"] * 0.1 > df[c.PURCHASES]

        store_promo_weeks_never_censored = df[
            ~df.groupby([c.STORE_ID, c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK])["CENSORED"].transform("max")
        ]

        curve = (
            store_promo_weeks_never_censored.groupby([c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK, c.DATE])[c.PURCHASES]
            .mean()
            .reset_index()
            .rename(columns={c.PURCHASES: c.CURVE})
        )

        curve[c.CURVE] /= curve.groupby([c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK])[c.CURVE].transform("sum")

        df = df.merge(curve, on=[c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK, c.DATE])

        aggregated = (
            df[~df["CENSORED"]]
            .groupby([c.STORE_ID, c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK])[[c.CURVE, c.PURCHASES]]
            .sum()
            .reset_index()
        )

        aggregated[c.POTENTIAL_PURCHASES] = aggregated[c.PURCHASES] / aggregated[c.CURVE]

        aggregated = aggregated.drop(columns=[c.PURCHASES, c.CURVE])

        df = df.merge(aggregated, on=[c.STORE_ID, c.SRC_ORIG_ITEM_NR, c.YEAR_WEEK])

        df[c.POTENTIAL_PURCHASES] = df[c.PURCHASES].where(~df["CENSORED"], df[c.POTENTIAL_PURCHASES] * df[c.CURVE])

        output_by_week = df.copy()
        output_by_week[c.DATE] = change_day_to_monday(output_by_week[c.DATE])
        output_by_week = (
            output_by_week.groupby([c.SRC_ORIG_ITEM_NR, c.DATE])[[c.PURCHASES, c.POTENTIAL_PURCHASES]]
            .sum()
            .reset_index()
        )

        promo_potential_purchases_curve_by_category = curve.merge(active_item_info[[c.SRC_ORIG_ITEM_NR, c.CATEGORY_2]])
        promo_potential_purchases_curve_by_category["DAY"] = (
            promo_potential_purchases_curve_by_category[c.DATE].dt.strftime("%a").str.upper()
        )
        promo_potential_purchases_curve_by_category = (
            promo_potential_purchases_curve_by_category.groupby([c.CATEGORY_2, "DAY"])[c.CURVE].mean().reset_index()
        )
        promo_potential_purchases_curve_by_category[c.CURVE] /= promo_potential_purchases_curve_by_category.groupby(
            [c.CATEGORY_2]
        )[c.CURVE].transform("sum")

        days = full_union(
            pd.DataFrame(
                index=["START_DAY"],
                data=[range(len(self.config.days_of_week_stores_opened))],
            ).T,
            pd.DataFrame(
                index=["END_DAY"],
                data=[range(len(self.config.days_of_week_stores_opened))],
            ).T,
        ).query(f"{c.START_DAY} <= {c.END_DAY}")

        days["DAY"] = days.apply(lambda x: range(x[c.START_DAY], x[c.END_DAY] + 1), axis=1)
        days = days.explode("DAY")

        day_index = {index: day for index, day in enumerate(self.config.days_of_week_stores_opened)}
        for column in ["START_DAY", "END_DAY", "DAY"]:
            days[column] = days[column].map(day_index)

        promo_potential_purchases_curve_by_category_days = promo_potential_purchases_curve_by_category.merge(days)
        promo_potential_purchases_curve_by_category_days = (
            promo_potential_purchases_curve_by_category_days.groupby(["START_DAY", "END_DAY", c.CATEGORY_2])[c.CURVE]
            .sum()
            .reset_index()
        )

        return {
            "promo_potential_purchases": output_by_week,
            "promo_potential_purchases_full": df,
            "promo_potential_purchases_curve": curve,
            "promo_potential_purchases_curve_by_category": promo_potential_purchases_curve_by_category,
            "promo_potential_purchases_curve_by_category_days": promo_potential_purchases_curve_by_category_days,
        }
