import columns as c
import pandas as pd
from constants import ASSORTMENT, IN_OUT
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame
from promo_model import PromoModel


class PromoPredictions(Pipeline):
    def run_content(
        self, promo_model: PromoModel, purchases_prices_promo: DataFrame, apt_promo_extract: DataFrame
    ) -> dict[str, DataFrame]:
        historical_promo_predictions = promo_model.predict(purchases_prices_promo, predict_quantiles=False)

        future_apt = apt_promo_extract[apt_promo_extract[c.DATE] > self.train_date]
        future_apt = future_apt[future_apt[c.CAMPAIGN_TYPE] == "NORMAL"]
        future_apt = future_apt[future_apt[c.CATEGORY_1].isin([ASSORTMENT, IN_OUT])]

        future_apt_predictions = promo_model.predict(future_apt, predict_quantiles=False)
        future_apt_predictions = future_apt_predictions.dropna(subset=["PURCHASES_PROMO"])

        if hasattr(promo_model, "uncertainty_by_item"):
            uncertainty_by_item = pd.Series(promo_model.uncertainty_by_item).to_frame().reset_index()
            uncertainty_by_item.columns = [c.SRC_ORIG_ITEM_NR, "UNCERTAINTY"]
            future_apt_predictions = future_apt_predictions.merge(
                uncertainty_by_item, on=c.SRC_ORIG_ITEM_NR, how="left"
            )

        return {
            "historical_promo_predictions": historical_promo_predictions,
            "future_apt_predictions": future_apt_predictions,
        }
