from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.constants import LIDL_PLUS, NORMAL
from promoai.model_evaluation_logging import log_model_results
from promoai.utils import create_year_week_from_date


class EvaluatePromoPredictions(Pipeline):
    tables_to_save_on_snowflake = ["evaluation_promo"]

    def run_content(self, active_item_info: DataFrame, promo_potential_purchases: DataFrame) -> dict[str, DataFrame]:
        df_eval = self._evaluate_predictions(active_item_info, promo_potential_purchases)

        return {"evaluation_promo": df_eval}

    # decorator does not work on run_content, therefore implement on separate function
    @log_model_results
    def _evaluate_predictions(self, active_item_info: DataFrame, promo_potential_purchases: DataFrame) -> DataFrame:
        predictions = (
            self.data_manager.read_all_past_files("future_apt_predictions")
            .query(f"{c.DATE} > {c.TRAIN_DATE}")
            .query(f"{c.CAMPAIGN_TYPE}.isin(['{NORMAL}', '{LIDL_PLUS}'])")[
                [
                    c.DATE,
                    c.TRAIN_DATE,
                    c.SRC_ORIG_ITEM_NR,
                    c.CATEGORY_1,
                    c.CATEGORY_2,
                    c.CAMPAIGN_TYPE,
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
                    c.CAMPAIGN_TYPE,
                    c.UNCERTAINTY,
                    c.CAMPAIGN_AMOUNT,
                ],
                value_name=c.PROGNOSIS,
                var_name=c.SOURCE,
            )
        )

        actual = promo_potential_purchases.melt(
            id_vars=[c.SRC_ORIG_ITEM_NR, c.DATE], value_name=c.ACTUAL, var_name="COMPARISON_VARIABLE"
        )

        # m:m since we have train date in the left and comparison variable in the right
        df = predictions.merge(actual, on=[c.DATE, c.SRC_ORIG_ITEM_NR], how="inner", validate="m:m")

        df = df.pivot(
            index=[
                c.DATE,
                c.TRAIN_DATE,
                c.SRC_ORIG_ITEM_NR,
                c.CATEGORY_1,
                c.CATEGORY_2,
                c.CAMPAIGN_TYPE,
                c.CAMPAIGN_AMOUNT,
                c.ACTUAL,
                c.UNCERTAINTY,
                "COMPARISON_VARIABLE",
            ],
            columns=[c.SOURCE],
            values=c.PROGNOSIS,
        ).reset_index()

        df = df.rename(columns={"APT": c.APT_PROGNOSIS, "PROMOAI": c.PROMOAI_PROGNOSIS, c.ACTUAL: c.PURCHASES_PROMO})

        df[c.WEEK_SINCE_TRAINING] = (df[c.DATE] - df[c.TRAIN_DATE]).dt.days / 7

        df = create_year_week_from_date(df)

        df["PROMOAI_DELTA_PROGNOSIS"] = df[c.PROMOAI_PROGNOSIS] - df[c.PURCHASES_PROMO]
        df["APT_DELTA_PROGNOSIS"] = df[c.APT_PROGNOSIS] - df[c.PURCHASES_PROMO]

        df = df.merge(
            active_item_info[[c.SRC_ORIG_ITEM_NR, c.ITEM_SHORT_DESCRIPTION]], on=c.SRC_ORIG_ITEM_NR, how="left"
        )

        return df
