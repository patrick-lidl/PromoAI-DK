import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.constants import ASSORTMENT, IN_OUT, LIDL_PLUS, NORMAL
from promoai.promo_model import PromoModel


class PromoPredictions(Pipeline):
    def run_content(
        self, promo_model: PromoModel, purchases_prices_promo: DataFrame, apt_promo_extract: DataFrame
    ) -> dict[str, DataFrame]:
        # Batch prediction to avoid memory issues with large dataframes
        batch_size = self.config.get("batch_size") or 5000
        historical_predictions_list = []
        for i in range(0, len(purchases_prices_promo), batch_size):
            batch = purchases_prices_promo.iloc[i : i + batch_size]
            batch_predictions = promo_model.predict(
                batch,
                predict_quantiles=False,
                cap_by_apt_amount=self.config.get("cap_by_apt_amount", True),
                cap_factor=self.config.get("cap_by_apt_amount", 1),
            )
            historical_predictions_list.append(batch_predictions)
        historical_promo_predictions = pd.concat(historical_predictions_list, ignore_index=True)
        future_apt = apt_promo_extract[apt_promo_extract[c.DATE] > self.train_date]
        future_apt = future_apt[future_apt[c.SRC_ORIG_ITEM_NR].str.isnumeric()]
        future_apt = future_apt[future_apt[c.CAMPAIGN_TYPE].isin([NORMAL, LIDL_PLUS])]
        future_apt = future_apt[future_apt[c.CATEGORY_1].isin([ASSORTMENT, IN_OUT])]

        future_apt_predictions = promo_model.predict(
            future_apt,
            predict_quantiles=False,
            cap_by_apt_amount=self.config.get("cap_by_apt_amount", True),
            cap_factor=self.config.get("cap_factor", 1.0),
        )
        future_apt_predictions = future_apt_predictions.dropna(subset=["PURCHASES_PROMO"])

        uncertainty_by_item = (
            pd.Series(promo_model.uncertainty_by_item)
            .to_frame()
            .reset_index()
            .rename(columns={"index": c.SRC_ORIG_ITEM_NR, 0: "UNCERTAINTY"})
        )
        future_apt_predictions = future_apt_predictions.merge(uncertainty_by_item, on=c.SRC_ORIG_ITEM_NR, how="left")

        return {
            "historical_promo_predictions": historical_promo_predictions,
            "future_apt_predictions": future_apt_predictions,
        }
