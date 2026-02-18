import numpy as np
import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.promo_model import PromoModel
from promoai.utils import full_union


class PromoPredictionsExplore(Pipeline):
    def run_content(
        self, promo_model: PromoModel, baseline_demand: DataFrame, lidl_item_info: DataFrame
    ) -> dict[str, DataFrame]:
        lidl_item_info = lidl_item_info.reset_index()
        lidl_item_info = lidl_item_info[lidl_item_info["ASSORTMENT_TYPE"] != "Ausgelistet"]
        lidl_item_info = lidl_item_info[lidl_item_info[c.ACTIVE_FLAG]]
        lidl_item_info[c.DAT_VALID_UNTIL] = pd.to_datetime(lidl_item_info[c.DAT_VALID_UNTIL], errors="coerce")
        train_date = pd.to_datetime(self.train_date)

        lidl_item_info = lidl_item_info[lidl_item_info[c.DAT_VALID_UNTIL] >= train_date]
        selected_date = self.change_day_to_monday(
            train_date + pd.DateOffset(weeks=self.config.weeks_increment[0])
        ).strftime("%Y-%m-%d")
        top_x = self.config.top_x[0]
        lidl_item_info[c.DATE] = selected_date
        lidl_item_info[c.START_DAY] = "MON"
        lidl_item_info[c.END_DAY] = "SUN"

        default_features = {
            "BILLBOARD": 0,
            "GABLE": 0,
            "PAGE_ONE": 0,
            "TV": False,
        }

        features = self.config.get("features", default_features)
        feature_assignments = {getattr(c, col_name): value for col_name, value in features.items()}
        lidl_item_info = lidl_item_info.assign(**feature_assignments)

        baseline_date = baseline_demand[baseline_demand[c.DATE] == selected_date]
        lidl_item_info = lidl_item_info[lidl_item_info[c.SRC_ORIG_ITEM_NR].isin(baseline_date[c.SRC_ORIG_ITEM_NR])]
        lidl_item_info = self.generate_all_possible_prices(lidl_item_info)
        lidl_item_info[c.DATE] = pd.to_datetime(lidl_item_info[c.DATE])
        batch_size = 10000
        predictions = []
        for start in range(0, len(lidl_item_info), batch_size):
            end = start + batch_size
            batch = lidl_item_info.iloc[start:end]
            batch_preds = promo_model.predict(batch, predict_quantiles=False, cap_by_apt_amount=False)
            predictions.append(batch_preds)
        predictions_df = pd.concat(predictions, ignore_index=True)

        predictions_df[c.PV] = (predictions_df[c.PROMO_PRICE] - predictions_df[c.PRICE]) * predictions_df[
            c.PURCHASES_PROMO
        ]
        predictions_df[c.PV] = predictions_df[c.PV].where(predictions_df[c.CATEGORY_1] != "IN_OUT", 0)
        predictions_df["INCREMENTAL_SALES"] = predictions_df[c.PURCHASES_PROMO] - predictions_df[c.BASELINE]
        denominator_columns = [c.PRICE, c.BASELINE, c.VAT, c.PV, "INCREMENTAL_SALES"]

        # Filter out rows where any of these columns are zero
        predictions_df = predictions_df[(predictions_df[denominator_columns] != 0).all(axis=1)]

        predictions_df[c.PROMO_MARGIN] = predictions_df[c.PURCHASES_PROMO] * (
            predictions_df[c.PROMO_PRICE] / (1 + predictions_df[c.VAT]) - predictions_df[c.PRICE_BUYING]
        )
        predictions_df["BASELINE_MARGIN"] = predictions_df[c.BASELINE] * (
            predictions_df[c.PRICE] / (1 + predictions_df[c.VAT]) - predictions_df[c.PRICE_BUYING]
        )
        predictions_df["PROMO_MARGIN_PERCENTAGE"] = predictions_df[c.PROMO_MARGIN] / (
            predictions_df[c.PRICE] * predictions_df[c.BASELINE]
        )
        predictions_df["TURNOVER_BASELINE"] = (
            predictions_df[c.PRICE] * predictions_df[c.BASELINE] / (1 + predictions_df[c.VAT])
        )
        predictions_df[c.TURNOVER_PROMO] = (
            predictions_df[c.PROMO_PRICE] * predictions_df[c.PURCHASES_PROMO] / (1 + predictions_df[c.VAT])
        )
        predictions_df["INCREMENTAL_PROFIT"] = predictions_df[c.PROMO_MARGIN] - predictions_df["BASELINE_MARGIN"]
        predictions_df["PV_EFFICIENCY_SALES"] = predictions_df["INCREMENTAL_SALES"] / ((-1) * predictions_df[c.PV])
        predictions_df["PV_EFFICIENCY_PROFIT"] = (
            predictions_df["INCREMENTAL_PROFIT"] / predictions_df["INCREMENTAL_SALES"]
        )
        predictions_df = predictions_df.sort_values([c.SRC_ORIG_ITEM_NR, c.PROMO_MARGIN], ascending=[True, False])
        predictions_df = predictions_df[predictions_df.groupby(c.SRC_ORIG_ITEM_NR).cumcount() < top_x]

        return {"explore_items": predictions_df}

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

        data[c.PROMO_PRICE] = data[c.PRICE] * (1 - data[c.PROMO_DEPTH])
        data[c.PROMO_PRICE] = data[c.PROMO_PRICE].astype("Float64")
        data[c.PROMO_PRICE] = data[c.PROMO_PRICE].round().subtract(0.1)
        data = data.drop_duplicates(subset=c.PROMO_PRICE)

        return data
