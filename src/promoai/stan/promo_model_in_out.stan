data{
    int NUMBER_OF_PRODUCTS;
    int NUMBER_OF_OBSERVATIONS;
    int NUMBER_OF_THRESHOLDS;
    int NUMBER_OF_BINARY_FEATURES;
    int NUMBER_OF_PRODUCT_CATEGORIES;

    // covariates
    vector[NUMBER_OF_OBSERVATIONS] LOG_PROMO_DEPTH;
    matrix[NUMBER_OF_OBSERVATIONS, NUMBER_OF_BINARY_FEATURES] BINARY_FEATURE_COVARIATES;
    matrix[NUMBER_OF_OBSERVATIONS, NUMBER_OF_THRESHOLDS] PSCYCHOLOGICAL_THRESHOLDS;

    // mapping table
    array[NUMBER_OF_OBSERVATIONS] int<lower = 1, upper = NUMBER_OF_PRODUCTS> OBSERVATION_TO_PRODUCT;
    vector<lower = 0, upper = 1>[NUMBER_OF_PRODUCTS] IS_SIMPLIFIED;
    array[NUMBER_OF_PRODUCTS] int<lower = 1, upper = NUMBER_OF_PRODUCT_CATEGORIES> PRODUCT_TO_PRODUCT_CATEGORY;

    // target
    vector<lower = 0, upper = 1>[NUMBER_OF_OBSERVATIONS] WEIGHT;

    // target
    vector[NUMBER_OF_OBSERVATIONS] LOG_UPLIFT;

    vector[NUMBER_OF_PRODUCTS] INTERCEPT_MEAN;

    vector[NUMBER_OF_PRODUCT_CATEGORIES] OVERALL_PROMO_PRICE_ELASTICITY;
    real PROMO_PRICE_SIGMA;
    real NON_LINEARITY;
    vector[NUMBER_OF_PRODUCT_CATEGORIES] GENERIC_ELASTICITY;
    real SIGMA;

    vector[NUMBER_OF_THRESHOLDS] THRESHOLDS_PARAMETERS;
    vector[NUMBER_OF_BINARY_FEATURES] BINARY_FEATURES;
}

parameters{
    vector[NUMBER_OF_PRODUCTS] product_promo_elasticity_modelled;
    vector[NUMBER_OF_PRODUCTS] product_promo_elasticity_intercept;
    real<lower = 0.00001> sigma;
}

transformed parameters{
    vector[NUMBER_OF_PRODUCTS] product_promo_elasticity = product_promo_elasticity_modelled .* IS_SIMPLIFIED
                                                          + GENERIC_ELASTICITY[PRODUCT_TO_PRODUCT_CATEGORY] .* (1 - IS_SIMPLIFIED);
}

model{
    sigma ~ normal(SIGMA, 0.3);

    product_promo_elasticity_modelled ~ normal(OVERALL_PROMO_PRICE_ELASTICITY[NUMBER_OF_PRODUCT_CATEGORIES], PROMO_PRICE_SIGMA);
    product_promo_elasticity_intercept ~ normal(INTERCEPT_MEAN[PRODUCT_TO_PRODUCT_CATEGORY], 3);

    LOG_UPLIFT ~ normal(
                product_promo_elasticity[OBSERVATION_TO_PRODUCT] .* asinh(NON_LINEARITY * LOG_PROMO_DEPTH) / NON_LINEARITY
                + product_promo_elasticity_intercept[OBSERVATION_TO_PRODUCT]
                + PSCYCHOLOGICAL_THRESHOLDS * THRESHOLDS_PARAMETERS
                + BINARY_FEATURE_COVARIATES * BINARY_FEATURES
                , sigma / WEIGHT
                );
}
