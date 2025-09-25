[[_TOC_]]

# ML Pipeline Documentation

## General Setup

### Current Situation

The current pipeline is run on a weekly basis, storing the respective data in a date specific folder ("YYYY-MM-DD") within the "data" folder. All tables returned from the run_content method of a pipeline class are saved with the identical name as a parquet file.

### Design Decision

Although the strict separation and full data loading perhaps uses more resources than an incremental load, this setup allows for an easy access of the relevant data.

## Preprocessing

<u>Potential Purchases:</u><br>
Since we want to train our model on the unconstrained demand (actual sales corrected for out of stock / shelf situations), we calculate the potential purchases, which are also used as a target variable for the model training.

Potential Purchases Heuristic:

1. On Store-Item-Week level, the max daily sales value of a given week is selected
2. Filter out rows where the max sales value for a single day is zero
3. Mark rows as censored, where the sales are lower than 10% of the max daily sales value for the week
   <br>e.g. max sales value: 100, sales value: 9 --> censored: true
4. To calculate the general sales curve, filter out Store-Item-Week, where censoring appears
5. The sales curve is calculated the mean sales on Item-Week-Day level divided by the sum of the mean sales on Item-Week level, to calculate the ratio of mean sales per day, so for instance, Monday: 0.4, Tuesday: 0.3, Wednesday: 0.1, Thursday: 0.1, Friday: 0.05, Saturday: 0.05.<br>
6. The sales curve is then merged back to the original df (keys: item, week, day)
7. Based on the original df without censored entries, an aggregation df is calculated, summing the sales curve and sales on store, item, week level, and then calculating potential purchases by dividing the purchases by the sales curve. Because the censored rows are filtered out, the purchases are therefore scaled.<br>
   E.g. if the Monday is censored, the sum of the sales curve will only be 0.6. Therefore weekly potential purchases will be weekly_purchases / 0.6.
8. The aggregated df is merged back to the original df. The final potential purchases are set to the sales, if the censored value is false, else its calculated as potential purchases times the sales curve. This step is required to go back from week to day level. In this case, the previously calculated sales curve is used, to get the daily potential sales from the weekly potential sales.<br>
   E.g. weekly_potential_purchases \* 0.4

<u>APT Data:</u><br>
The aicorporate table "promotionitem" is used as source for APT data ([documentation](https://confluence.schwarz/display/AN/APT)).

### Limitations:
Regionalized promotions can not be evaluated correctly with the current version of promotionitem, as there are some relevant ADP elements that have not been added the table yet.

### Improvements

Identification of OOS situations and calculation of potential purchases. It should be discussed, if we should only extend the actual purchases by purchases that were caused by ordering too few items. Some OOS situations might be caused by supply chain issues, incorrect stock allocation, etc.. Ordering more items, will not improve / or worst case amplify those issues. (--> [ticket](https://dev.azure.com/schwarzit-chicago/schwarzit.uapc-promoai/_boards/board/t/schwarzit.uapc-promoai%20Team/Stories?workitem=15607))

## Feature Selection

### Current Situation

Since our focus is on modelling the price elasticity, the main feature is the price change during the promotion (promo price over base price). Moreover, psychological price thresholds are part of the model and can be set in the config. For instance a threshold of 10 would be 'true', if the base price is >= 10 and the promo price is < 10. The other features of the model are also binary features, which can be dynamically set in the config. Currently they comprise BILLBOARD, GABLE, TV, PAGE_ONE and SALARY week. Since for Sweden, the Werbemittel NAT has changed to marketing campaigns ("PV Topp 3", "PV Topp 5", ...), without a 1:1 mapping to the current features, we will most likely implement those as new binary features to cover the latest promotions. The uncertainty of the model will decrease with more observations using the marketing campaigns.

### Design Decision

The focus of the model is on price elasticities, and then controlling for other exogenous factors like the placement in the store ("GABEL") or advertisement ("TV", "BILLBOARD", ...). The current code has a very dynamic nature, as both, the psychological thresholds and binary features can be set in the config, so that countries can implement according to their requirements. Once the model is implemented, it might be benefitial to explicitly model the features.

### Improvements

Currently we dont have more features available, but new features should always be considered and tested. One caveat that has to be kept in mind is, that for promotion, especially on item level, there is not much data available. Therefore adding a lot of features increases the risk of overfitting.

## Model Granularity

### Current Situation

We train and predict on a weekly level.

### Design Decision

In the end, the business requires the predictions on a country-week level, so generally speaking, a prediction on daily level is not required. We also estimate a sales curve for all days of the week, which still makes it possible, to drill down on daily level, if required.

Plainly speaking, since we are required to predict on a weekly level, we are most likely to get the best results using a weekly granularity.

One reason for this is, that daily data comprises random variation between the days of the week, which is equalized when aggregating over the days of the week, and therefore will not bias our model.

## Model Training / Deployment / Registry

### Current Situation

The current model training is executed in the Pipeline "Promo". For both, ASSORTMENT and (nat.) IN_OUT a separate model is trained, albeit, some if the learned model features, are used as parameters / priors for the IN_OUT model (see Model Documentation for more in-depth detail). The model is trained on all past data and then pickled and stored in the date-specific data folder. A new model is trained on all past data, weighted by recency (starting 2021), so that more recent promotions have a higher impact. The most recent model is then used to make predictions in the PromoAI frontend, and calculate the predictions for past promotions, and thereby "deployed". Its important to note here, that the model is not trained on the actual sales, but rather the unconstrained demand (sales corrected for OOS --> see Preprocessing for more details). <b>TODO: add link to model documentation</b>

### Design Decision

For our product stage the simple implementation, pickling the python object and storing it in the respective data folder, was sufficient. Due to the frequent retraining, the risk of data / model drift should be negligible.

### Improvements

The versioning could be improved by using a proper deployment strategy and then calling the required model via API.

## Model Monitoring and Logging

### Current Situation

During every run, the "PromoPredictions" and "EvaluatePromoPredictions" pipelines are called. During the "PromoPredictions" Pipeline, the model is used to predict the potential purchases of all known promotions at that time, past and and future ones. In the "EvaluatePromoPredictions" pipeline, all available, past Promo Predictions are filtered for promotions, where the training data cutoff is before the promotion date, to get retrieve out-of-sample promotions. For those observations the delta between the actual value and both, APT (user) and model (PromoAI) prediction, is calculated. This is always being done for the "actual" purchases during the promotion and the "potential" purchases (the model is trained on the latter). Therefore, there exist two entries for every promotion, that can be identified by the "COMPARISON_VARIABLE" column.
In addition to this, multiple plots, visualizing the grouped errors are logged via mlflow (if available).

### Design Decision

Storing the prediction errors in the evaluation_promo.parquet is a great foundation for further monitoring. All out-of-sample promotions for all available past runs are stored here, and can be utilized.

### Improvements

The monitoring can definitely be improved. The focus should be on the actual forecasting horizon that the tool is used for. E.g. if the user plans promotions 12 weeks in the future, the monitoring should primarily focus on that (WEEK_SINCE_TRAINING == 12). Moreover, since we use a probabilistic model and return a distribution rather than a point estimate, a good result is to cover the uncertainty well, even if the point estimate (in our model the distribution median) is not on point.

# Model Documentation

## Current Situation

The focal point is modelling the price elasticity, and therefore the effect of price changes on the estimated purchases during a promotion. We employ a hierarchical bayesian approach. The model itself, apart from the price change feature, is quite dynamic as both, psychological thresholds and binary features, can be set in the config.

## Likelihood Function

![image.png](./.attachments/likelihood_function.png =1000x)

<br>

<!-- prettier-ignore -->
<i>latex format</i><br>
\begin{align*}
\text{LOG_UPLIFT} &\sim \mathcal{N}(\mu, \sigma') \\
\mu &=
\left(
\left(
\text{product_promo_elasticity}_{i} + \text{lp_product_promo_elasticity_deflection}_{i} \cdot \text{lp_promotion}
\right)
\cdot \frac{\sinh^{-1}(\text{non_linearity} \cdot \text{LOG_PROMO_DEPTH})}{\text{non_linearity}}
\right) \\
&\quad + \left(
\text{product_promo_elasticity_intercept}_{i} + \text{lp_product_promo_elasticity_intercept_deflection}_{i} \cdot \text{lp_promotion}
\right) \\
&\quad + \text{PSYCHOLOGICAL_THRESHOLDS} \cdot \text{thresholds_parameters} \\
&\quad + \text{BINARY_FEATURE_COVARIATES} \cdot \text{binary_features} \\
\sigma' &= \frac{\sigma}{\text{WEIGHT}}
\end{align*}

<!-- prettier-ignore -->
### Explanation

#### Learned Parameters

- product_promo_elasticity

  - captures price elasticity on product level for normal promotions
  - hierarchical approach: parameter distribution assumed to be centered around item category mean
  - since we use a log price change, to have a positive effect on the demand, this parameter must be negative; see the following <b>simplified</b> numeric example (disregarding other features):
    <!-- prettier-ignore -->
    - Given:

      - promo_price = 9
      - general_price = 12
      - non_linearity = 1
      - product_promo_elasticity = -2

    - LOG_PROMO_DEPTH = ln(promo_price / general_price)
    - LOG_UPLIFT = arcsinh(non_linearity * LOG_PROMO_DEPTH) / non_linearity * product_promo_elasticity
    - LOG_UPLIFT = arcsinh(1 * ln(9 / 12)) / 1 * -2
    - LOG_UPLIFT = 0.56
    - UPLIFT = e^(0.56) = 1.75

<!-- prettier-ignore -->
- lp_product_promo_elasticity_deflection
  - captures additional(!) LIDL PLUS price effect on product level. Combined with the general "product_promo_elasticity" parameter, estimates the price elasticity effect for LP promotions
  - hierarchical approach: parameter distribution assumed to be centered around item category mean
- non_linearity
  - shapes the arcsinh curve. For values approaching zero, the arcsinh curve will look like a straight line (--> constant price effect). For values approaching infinity, the arcsinh takes on a sharpe "S" curve (--> diminishing price effect).
  - generally, the thought behind this is, that the marginal additional demand decreases for higher price drops.
  - The selection of an arcsinh function to scew the price change was a little arbitrarily, but it has nice characteristics like origin-preserving (f(0) = 0), being defined between -inf and +inf, and most importantly, a diminishing marginal effect.
- product_promo_elasticity_intercept
  - general intercept term, which should capture the general "promotion" effect
  - hierarchical approach: parameter distribution assumed to be centered around item category mean
- lp_product_promo_elasticity_intercept_deflection
  - additional promotional effect of a LIDL PLUS promotion, that is added on to the general effect, captured in the "product_promo_elasticity_intercept" parameter
  - hierarchical approach: parameter distribution assumed to be centered around item category mean
- thresholds_parameters
  - psychological threshold parameters
  - not explicitly defined, since thresholds can be set in configuration
  - should generally capture the psychological effect of a price dropping below a psychological price point (e.g. 12€ -> 9€, crossing 10€)
  - hierarchical approach: parameter distribution assumed to be centered around general psychological threshold mean
- binary_features
  - parameters for binary features
  - not explicitly defined, since binary features can be set in configuration
  - mostly comprise marketing parameters, like TV, BILLBOARD, but for Sweden also SALARY WEEK

#### Features

- lp_promotion
  - binary variable, whether promotion is LIDL PLUS promotion or not
- LOG_PROMO_DEPTH
  - ln(promo_price/price)
  - natural logarithm of promo price over the normal price
  - captures price change during promotion
- PSYCHOLOGICAL_THRESHOLDS
  - psychological thresholds defined in the configuration
  - binary features
- BINARY_FEATURE_COVARIATES
  - other binary features defined in configuration
  - mostly marketing features, but for SE also SALARY WEEK

#### Temporal Weighting

- The sigma in our likelihood function is scaled by the recency of the observation. Thereby, for older observations, the model assumes more noise and tolerates more deviations, reducing the impact of older promotions.

## Design Decision

<u>Separate Models for Assortment / (nat.) In_Out:</u><br>
We opted to separate Assortment from (nat.) In_Out. Because of this, we can recycle learned parameters from the Assortment model, which is trained first, in the In_Out model, to have a knowledge transfer. In_Out has a lot less observations, therefore the variation that can be exploited is quite low. Regardless, some effects should be quite stable and therefore transferable. For instance the non-linearity parameter warping the arcsinh curve, or the psychological threshold parameters.

<u>Identical likelihood function:</u><br>
For both models, In_Out and Assortment the same likelihood function is chosen. This simplifies the prediction step, since we dont have to distinguish between the item categories. It could be argued, that some parameters like the psychological threshold are not as intuitive for In_Out. For instance for In_Out the base price is a theoretical construct that the customer might not even have in mind.

<u>In/Out design</u><br>
In the Assortment context, a clearly defined base price is available, making it straightforward to compare current prices against historical values. However, in In_Out, a base price is absent. To create consistency across datasets, we generate a synthetic base price. For example, suppose Lidl’s prices have increased by 10% over the past two years. In that case, a product sold at 20 SEK today would be recalibrated to a historical equivalent of 18 SEK. This adjustment enables the model to account not only for the relative discount but also for general pricing trends, ensuring that price elasticity estimates reflect both promotional actions and market dynamics. The synthetic base price is essential for aligning pricing measures and for making fair comparisons across time periods and datasets.

Similarly, while the Assortment model benefits from data on baseline sales, the In_Out model lacks this measure. Without a consistent benchmark, comparing sales performance and predicting outcomes can be challenging. To address this, we establish a synthetic baseline that mirrors changes in overall purchase levels over time. For instance, if sales at Lidl have risen by 30% over the past four years, a promotion's impact measured today would be compounded by this growth trend. In practice, predictions made for the current period would be adjusted upward by 30% compared to historical figures. This synthetic baseline ensures that the model correctly benchmarks current performance against past activity, allowing adjustments that reflect the natural growth or decline in sales independent of promotional actions.

<u>Hierarchical Bayesian Model:</u><br>
Bayesian Models have a lot of properties that come in handy in our use case, and most of them are required due to the low number of observations (especially on item level; sometimes there are only 2-4 promotions per year). In contrast to tree-based learners you can include your own beliefs about parameters using priors and define the likelihood function explicitly. Moreover, the model returns not a point estimate, but a distribution from which you can draw a conclusion about the uncertainty for a given estimation.
Due to the hierarchical approach, we can utilize the inherent structure in the data, item groups -> items (partial pooling within item groups). For items with very few observations, the estimation will be heavily affected by the item group. Then again, observations that do display a divergent effect will move the item-specific parameter in the given direction.

<u>Lidl Plus</u><br>
At a later point in time, we also introduced LIDL PLUS promotions to the model. Lidl Plus promotions were modelled as a deflection on the already existing price-change and intercept parameter. For instance <i>beta*price_change * price*change</i> changes to <i>(beta_price_change + beta_lidl_plus_price_change_deflection * is_lidl_plus) \* price_change</i>, where is_lidl_plus is a binary feature, 1 if it is a Lidl Plus promotion. A nice side-feature is that you can easily see, how the price elasticity for normal promotions differ from Lidl Plus promotions.

We decided against a separate model, to be able to have bi-directional learning, i.e. being able to estimate a normal promotion uplift, even though only having Lidl Plus promotions in the training data for a given article. Also, implementing it in the existing Assortment and In_Out models allows for much easier handling down the road.

<u>Dynamic Nature</u><br>
Since the model is part of a country asset, some aspects, which you might expect to be modelled explicity are dynamic, like binary features and psychological thresholds.

## Improvements

<u>Features</u><br>
New features should always be considered, although, given the low amount of observations, adding a lot of degrees of freedom to the model can facilitate overfitting.

<u>Priors</u><br>
Especially for groupings with very few observations, priors have a large impact. Therefore it should be checked, if the priors add any relevant information.

<u>Hierarchy</u><br>
Partial pooling only has a value add, if the groupings are homogeoneous. For instance if I employ a hierarchical structure for the price change parameter, but the price elasticity within a item group is super heterogeneous, there no added value.
Should be tested, whether there is a better hierarchical structure.
