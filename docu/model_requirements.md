# Model Requirements

- Item & Promotion Scope

  - Food only
  - PV's on assortment items
  - NAT In/Out
  - Lidl Plus Promotions (Standard Coupon and Offer)
  - out-of-scope: overlapping promotions (normal and LP / "PV on PV") as well as other promotions, not named here (like Multibuy, ...)

- Aggregation level

  - week (but allow different start and end dates)
  - country

- Fast and dynamic prediction on a large set of prices
  - in the current setup, the prediction is being done on-the-fly for a single item, given
    multiple price points (standard price to 50% discount), since we want to display the whole price curve for an item
  - currently the user can update the marketing actions as well as calendar week (--> different baseline estimation), which for every setting requires a new set of predictions from the model
- Uplift prediction
  - we do not predict the actual promo volume, but only the uplift, which is then combined with the baseline estimate to calculate the estimated promotion volume
  - therefore the uplift models require and depend on a baseline estimation (see next chapter Baseline Demand Requirements).
- Smooth price elasticity curve
  - Due to our approach, we can estimate a smooth price elasticity curve. Big jumps for different prices will probably reduce the credibility for the planner
- Model Interpretability
  - Enhance transparency by providing clear explanations of how predictions are derived
  - Display key contributing features and uncertainty estimates to help planners understand model outputs
  - Ensure that every prediction comes with an accessible rationale, building trust in the system
- Uncertainty estimation
  - due to the bayesian modelling, we do not get a point estimate, but a whole distribution and can therefore estimate the uncertainty of the model
- In/Out specialities
  - we currently have a two model approach: we first fit the assortment model and then use the learned parameters either as priors or fixed parameters in the In/Out model. Reason being, that In/Out has a very limited number of promotions
- LIDL PLUS specialities
  - we model lidl plus promotions as a deflection on normal promotions. Therefore we can estimate the uplift for a normal promotion, even though a product only ever had LP promotions
- Transfer learning from Warengruppe
  - we employ a hierarchical model with the structure hyperprior -> WGI -> item. Therefore items with very few observations are highly influenced by the general WGI, but also show a high uncertainty. For items without any prior promotions, we use the posterior on WGI level to still be able to give an estimation.
- Features:

  - promo_price / price [float],
  - lidl plus promotion [binary],
  - psychological price thresholds [binary],
  - marketing (tv, billboard, ...) [binary],
  - salary week [binary]
  - ...could be extended in the future

- Target:
  - We do not want to train the model on the actual purchases during a promotion, but rather on the amount that we could have sold, if retrospectively we would have had optimal promo volume. As of now, we estimate the value of "potential purchases" using a heuristic, to correct the purchases for OOS situations, and are currently also working on an improvement on that heuristic.


# Baseline Demand Requirements
- Forecast horizon: 12 months (because of long-term planning), but first 5 months accuracy is most important 
- Aggregation by time: Week level
- Aggregation by location: Country level 
- Aggregation by subject: Item level

