import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c


class EvaluateBaseline(Pipeline):
    tables_to_save_on_snowflake = ["baseline_evaluation"]

    def run_content(self, preprocessed_data: DataFrame):
        baseline_demand = self.data_manager.read_all_past_files("baseline_demand")
        baseline_demand[c.DATE] = pd.to_datetime(baseline_demand[c.DATE])

        df = (
            preprocessed_data.query('~IS_PROMO & CATEGORY_1 in ["ASSORTMENT", "SEASON", "FRUIT_VEG"]')[
                [c.SRC_ORIG_ITEM_NR, c.DATE, c.PURCHASES, c.CATEGORY_1, c.CATEGORY_2]
            ]
            .merge(
                baseline_demand[[c.SRC_ORIG_ITEM_NR, c.DATE, c.BASELINE, "TRAIN_DATE"]],
                on=[c.SRC_ORIG_ITEM_NR, c.DATE],
                how="inner",
            )
            .query("DATE > TRAIN_DATE")
        )

        # only keep the last 14 weeks
        df = df[df[c.DATE] >= (df[c.TRAIN_DATE] - pd.Timedelta(weeks=self.config.weeks_to_evaluate))]

        df[c.ERROR] = df[c.PURCHASES] - df[c.BASELINE]

        return {"baseline_evaluation": df}
