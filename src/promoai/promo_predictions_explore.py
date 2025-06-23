import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import numpy as np
import promoai.columns as c
from promoai.constants import ASSORTMENT, IN_OUT, LIDL_PLUS, NORMAL
from promoai.promo_model import PromoModel
from promoai.utils import full_union
from datetime import date


class PromoPredictionsExplore(Pipeline):
    def run_content(
        self, promo_model: PromoModel, baseline_demand: DataFrame, lidl_item_info: DataFrame
    ) -> dict[str, DataFrame]:
        lidl_item_info = lidl_item_info.reset_index()
        lidl_item_info = lidl_item_info[lidl_item_info["ASSORTMENT_TYPE"] != "Ausgelistet"]
        lidl_item_info = lidl_item_info[lidl_item_info["ACTIVE_FLAG"]]
        lidl_item_info = lidl_item_info[lidl_item_info["DAT_VALID_UNTIL"] >= date.today()]
        selected_date = self.change_day_to_monday(pd.Timestamp.today() + pd.DateOffset(weeks=self.config.weeks_increment[0])).strftime("%Y-%m-%d")
        lidl_item_info["DATE"] = selected_date
        lidl_item_info["BILLBOARD"] = 0
        lidl_item_info["GABLE"] = 0
        lidl_item_info["PAGE_ONE"] = 0
        lidl_item_info["TV"] = False
        lidl_item_info["LIDL_PLUS_CATEGORY"] = None
        lidl_item_info["START_DAY"] = "MON"
        lidl_item_info["END_DAY"] = "SUN"
        baseline_date = baseline_demand[baseline_demand[c.DATE] == selected_date]
        lidl_item_info = lidl_item_info[lidl_item_info[c.SRC_ORIG_ITEM_NR].isin(baseline_date[c.SRC_ORIG_ITEM_NR])]
        lidl_item_info = self.generate_all_possible_prices(lidl_item_info)
        lidl_item_info["DATE"] = pd.to_datetime(lidl_item_info["DATE"])
        batch_size = 10000
        predictions = []
        for start in range(0, len(lidl_item_info), batch_size):
            print("next", start)
            end = start + batch_size
            batch = lidl_item_info.iloc[start:end]
            batch_preds = promo_model.predict(batch, predict_quantiles=False)
            predictions.append(batch_preds)
        predictions_df = pd.concat(predictions, ignore_index=True)
        return {
            "explore_items": predictions_df
        }
    

    def change_day_to_monday(self, date: pd.Timestamp) -> pd.Timestamp:
        return date - pd.Timedelta(days=date.weekday())


    def generate_all_possible_prices(self, df):
        all_results = []
        for idx, row in df.iterrows():
            category = row[c.CATEGORY_1]
            item_prices = self.create_possible_prices(row.to_frame().T, category)
            all_results.append(item_prices)
        return pd.concat(all_results, ignore_index=True)
    
    def create_possible_prices(self, default_price, category: str = "ASSORTMENT"):
        min_promo = -0.3 if category == "IN_OUT" else 0
        max_promo = 0.5
        number_of_discounts = int((max_promo - min_promo) * 100 + 1)
        discounts = pd.DataFrame(data=np.linspace(min_promo, max_promo, number_of_discounts), columns=[c.PROMO_DEPTH])

        data = full_union(default_price, discounts)

        # TODO remove hardcoding
        VALUE_TO_ROUND_TO = 0.1

        data[c.PROMO_PRICE] = data[c.PRICE] * (1 - data[c.PROMO_DEPTH])
        data[c.PROMO_PRICE] = data[c.PROMO_PRICE].astype("Float64")
        data[c.PROMO_PRICE] = data[c.PROMO_PRICE].round().subtract(0.1)
        data = data.drop_duplicates(subset=c.PROMO_PRICE)

        return data
    

