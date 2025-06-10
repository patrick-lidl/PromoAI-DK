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
        historical_promo_predictions = promo_model.predict(purchases_prices_promo, 
                                                    predict_quantiles=False,
                                                    cap_by_apt_amount=self.config.get('cap_by_apt_amount', True)
        )
        future_apt = apt_promo_extract[apt_promo_extract[c.DATE] > self.train_date]
        future_apt = future_apt[future_apt[c.SRC_ORIG_ITEM_NR].str.isnumeric()]
        future_apt = future_apt[future_apt[c.CAMPAIGN_TYPE].isin([NORMAL, LIDL_PLUS])]
        future_apt = future_apt[future_apt[c.CATEGORY_1].isin([ASSORTMENT, IN_OUT])]

        # HOTFIX: rename column until regular fix in apt data is merged in main
        future_apt.rename(columns={"PRICE_x": c.PRICE}, inplace=True)

        future_apt_predictions = promo_model.predict(future_apt, 
                                                    predict_quantiles=False,
                                                    cap_by_apt_amount=self.config.get('cap_by_apt_amount', True)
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
