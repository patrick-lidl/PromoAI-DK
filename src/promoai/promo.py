from typing import Any

from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

from promoai.promo_model import PromoModel


class Promo(Pipeline):
    def run_content(
        self,
        baseline_demand: DataFrame,
        purchases_prices_promo: DataFrame,
        promo_potential_purchases_curve_by_category_days: DataFrame,
        non_promo_price_in_out: DataFrame,
    ) -> dict[str, Any]:
        model = PromoModel(
            **self.config,
            promo_potential_purchases_curve_by_category_days=promo_potential_purchases_curve_by_category_days,
            non_promo_price_in_out=non_promo_price_in_out,
        )

        df = model.prepare_data(baseline_demand, purchases_prices_promo)

        output_by_parameter_by_category, rhat_by_category = model.train(df)

        model.prepare_parameters_for_prediction(output_by_parameter_by_category)

        return {
            "promo_model": model,
            "promoai_rhat_by_category": rhat_by_category,
            "promoai_output_by_parameter_by_category": output_by_parameter_by_category,
            "product_promo_elasticity": model.product_promo_elasticity,
            "generic_elasticity": model.generic_elasticity,
            "product_promo_elasticity_intercept": model.product_promo_elasticity_intercept,
            "generic_intercept": model.generic_intercept,
            "binary_feature_parameters": model.binary_feature_parameters,
            "thresholds_parameters": model.thresholds_parameters,
            "baseline_demand": model.baseline_demand,
            "non_promo_price_in_out": model.non_promo_price_in_out,
            "non_linearity": model.non_linearity,
            "promo_potential_purchases_curve_by_category_days": model.promo_potential_purchases_curve_by_category_days,
        }
