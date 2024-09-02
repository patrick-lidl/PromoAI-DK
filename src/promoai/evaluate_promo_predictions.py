from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.utils.columns as c
from promoai.utils.misc import create_year_week_from_date


class EvaluatePromoPredictions(Pipeline):
    tables_to_save_on_snowflake = ["evaluation_promo"]

    def run_content(self, purchases_prices_promo: DataFrame, active_item_info: DataFrame) -> dict[str, DataFrame]:
        predictions = (
            self.data_manager.read_all_past_files("future_apt_predictions")
            .query(f"{c.DATE} > {c.TRAIN_DATE}")
            .query(f"{c.CAMPAIGN_TYPE} == 'NORMAL'")[
                [
                    c.DATE,
                    c.TRAIN_DATE,
                    c.SRC_ORIG_ITEM_NR,
                    c.CATEGORY_1,
                    c.CATEGORY_2,
                    c.CAMPAIGN_AMOUNT,
                    c.UNIT_PROGNOSIS,
                    c.PURCHASES_PROMO,
                    c.UNCERTAINTY,
                ]
            ]
            .rename(columns={c.UNIT_PROGNOSIS: "APT", c.PURCHASES_PROMO: "PROMOAI"})
            .melt(
                id_vars=[
                    c.DATE,
                    c.TRAIN_DATE,
                    c.SRC_ORIG_ITEM_NR,
                    c.CATEGORY_1,
                    c.CATEGORY_2,
                    c.UNCERTAINTY,
                    c.CAMPAIGN_AMOUNT,
                ],
                value_name=c.PROGNOSIS,
                var_name=c.SOURCE,
            )
        )

        actual = purchases_prices_promo[[c.DATE, c.SRC_ORIG_ITEM_NR, c.PURCHASES_PROMO]].rename(
            columns={c.PURCHASES_PROMO: c.ACTUAL}
        )

        # m:1 since we have train date in the left
        df = predictions.merge(actual, on=[c.DATE, c.SRC_ORIG_ITEM_NR], how="inner", validate="m:1")

        df = df.pivot(
            index=[
                c.DATE,
                c.TRAIN_DATE,
                c.SRC_ORIG_ITEM_NR,
                c.CATEGORY_1,
                c.CATEGORY_2,
                c.CAMPAIGN_AMOUNT,
                c.ACTUAL,
                c.UNCERTAINTY,
            ],
            columns=[c.SOURCE],
            values=c.PROGNOSIS,
        ).reset_index()

        df = df.rename(
            columns={
                "APT": "APT_PROGNOSIS",
                "PROMOAI": "PROMOAI_PROGNOSIS",
                c.ACTUAL: c.PURCHASES_PROMO,
            }
        )

        df[c.WEEK_SINCE_TRAINING] = (df[c.DATE] - df[c.TRAIN_DATE]).dt.days / 7

        df = create_year_week_from_date(df)

        df["PROMOAI_DELTA_PROGNOSIS"] = df["PROMOAI_PROGNOSIS"] - df[c.PURCHASES_PROMO]
        df["APT_DELTA_PROGNOSIS"] = df["APT_PROGNOSIS"] - df[c.PURCHASES_PROMO]

        df = df.merge(
            active_item_info[[c.SRC_ORIG_ITEM_NR, c.ITEM_SHORT_DESCRIPTION]],
            on=c.SRC_ORIG_ITEM_NR,
            how="left",
        )

        return {"evaluation_promo": df}
