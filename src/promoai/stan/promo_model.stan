functions{

    // The purpose of this function is to penalize elements in a vector
    // that are higher (lower) than 0. If sign is 1 it penalizes values smaller than 0, and
    // if sign is -1 it penalizes values larger than 1.
    // It does this be the function f(x) = log(1 + exp(- 500 * x)). if x > 0 the function
    // is approximately 0 while it is very negative when x < 0
    // It does this be the function log(1 + exp())
    // Void means it doesn't return anything, and _lp is required for stan syntax to affect the
    // likelihood
    void softmax_lp(vector vector_in, int sign){
        target += -sum(log((exp( -sign * 500 * vector_in) + 1)));
    }

    // Samples a non centered distribution
    void sample_non_centered_distribution_lp(
        // the mother parameter
        vector overall_parameter,
        // the standard deviation between mother and the children
        real sigma_parameter,
        // modelled chidlren (not centered around mother wi)
        vector modelled_parameter,
        // mother prior mean
        real PRIOR_OVERALL_MEAN,
        // mother prior std
        real PRIOR_OVERALL_SD,
        // standard deviation prior mean
        real PRIOR_SIGMA_MEAN,
        // standard deviation prior standard deviation
        real PRIOR_SIGMA_SD
        ){
            overall_parameter  ~ normal(PRIOR_OVERALL_MEAN, PRIOR_OVERALL_SD);
            sigma_parameter    ~ normal(PRIOR_SIGMA_MEAN, PRIOR_SIGMA_SD);
            modelled_parameter ~ std_normal();
        }


}

data{

    int NUMBER_OF_PRODUCTS;
    int NUMBER_OF_PRODUCT_CATEGORIES;
    int NUMBER_OF_OBSERVATIONS;
    int NUMBER_OF_THRESHOLDS;
    int NUMBER_OF_BINARY_FEATURES;

    // covariates
    vector[NUMBER_OF_OBSERVATIONS] LOG_PROMO_DEPTH;
    matrix[NUMBER_OF_OBSERVATIONS, NUMBER_OF_BINARY_FEATURES] BINARY_FEATURE_COVARIATES;
    matrix[NUMBER_OF_OBSERVATIONS, NUMBER_OF_THRESHOLDS] PSCYCHOLOGICAL_THRESHOLDS;

    // mapping table
    array[NUMBER_OF_OBSERVATIONS] int<lower = 1, upper = NUMBER_OF_PRODUCTS> OBSERVATION_TO_PRODUCT;
    array[NUMBER_OF_PRODUCTS] int<lower = 1, upper = NUMBER_OF_PRODUCT_CATEGORIES> PRODUCT_TO_PRODUCT_CATEGORY;

    // binary priors
    vector[NUMBER_OF_BINARY_FEATURES] BINARY_FEATURES_MEAN;
    vector[NUMBER_OF_BINARY_FEATURES] BINARY_FEATURES_SD;

    // threshold prior
    real THRESHOLD_OVERALL_MEAN;
    real<lower = 0> THRESHOLD_OVERALL_SD;
    real<lower = 0> THRESHOLD_SIGMA_MEAN;
    real<lower = 0> THRESHOLD_SIGMA_SD;

    // elasticity prior
    real ELASTICITY_OVERALL_MEAN;
    real<lower = 0> ELASTICITY_OVERALL_SD;
    real<lower = 0> ELASTICITY_SIGMA_MEAN;
    real<lower = 0> ELASTICITY_SIGMA_SD;

    // intercept prior
    real INTERCEPT_OVERALL_MEAN;
    real<lower = 0> INTERCEPT_OVERALL_SD;
    real<lower = 0> INTERCEPT_SIGMA_MEAN;
    real<lower = 0> INTERCEPT_SIGMA_SD;

    // non linearity prior
    real NON_LINEARITY_SIGMA_MEAN;
    real NON_LINEARITY_SIGMA_SD;

    // target
    vector<lower = 0, upper = 1>[NUMBER_OF_OBSERVATIONS] WEIGHT;

    // target
    vector[NUMBER_OF_OBSERVATIONS] LOG_UPLIFT;
}

parameters{

    real<lower = 0.00001> sigma;

    real<lower = 0.00001> non_linearity;
    vector<upper = 0>[NUMBER_OF_PRODUCT_CATEGORIES] overall_promo_price_elasticity;
    vector[NUMBER_OF_PRODUCTS] product_promo_elasticity_modelled;
    real<lower = 0.00001> promo_price_sigma;

    vector<lower = 0>[NUMBER_OF_PRODUCT_CATEGORIES] overall_promo_price_elasticity_intercept;
    vector[NUMBER_OF_PRODUCTS] product_promo_elasticity_modelled_intercept;
    real<lower = 0.00001> promo_price_sigma_intercept;

    vector[NUMBER_OF_THRESHOLDS] thresholds_parameters_modelled;
    real<lower = 0> overall_threshold;
    real<lower = 0.00001> threshold_sigma;

    vector<lower = 0>[NUMBER_OF_BINARY_FEATURES] binary_features;
}

transformed parameters{

    vector[NUMBER_OF_THRESHOLDS] thresholds_parameters = overall_threshold + threshold_sigma * thresholds_parameters_modelled;
    vector[NUMBER_OF_PRODUCTS] product_promo_elasticity = overall_promo_price_elasticity[PRODUCT_TO_PRODUCT_CATEGORY]
                                                        + promo_price_sigma * product_promo_elasticity_modelled;
    vector[NUMBER_OF_PRODUCTS] product_promo_elasticity_intercept = overall_promo_price_elasticity_intercept[PRODUCT_TO_PRODUCT_CATEGORY]
                                                        + product_promo_elasticity_modelled_intercept * promo_price_sigma_intercept;
}


model{

    sample_non_centered_distribution_lp(
        overall_promo_price_elasticity[PRODUCT_TO_PRODUCT_CATEGORY],
        promo_price_sigma,
        product_promo_elasticity_modelled,
        ELASTICITY_OVERALL_MEAN,
        ELASTICITY_OVERALL_SD,
        ELASTICITY_SIGMA_MEAN,
        ELASTICITY_SIGMA_SD
    );

    sample_non_centered_distribution_lp(
        overall_promo_price_elasticity_intercept[PRODUCT_TO_PRODUCT_CATEGORY],
        promo_price_sigma_intercept,
        product_promo_elasticity_modelled_intercept,
        INTERCEPT_OVERALL_MEAN,
        INTERCEPT_OVERALL_SD,
        INTERCEPT_SIGMA_MEAN,
        INTERCEPT_SIGMA_SD
    );

    sample_non_centered_distribution_lp(
        rep_vector(overall_threshold, NUMBER_OF_THRESHOLDS),
        threshold_sigma,
        thresholds_parameters_modelled,
        THRESHOLD_OVERALL_MEAN,
        THRESHOLD_OVERALL_SD,
        THRESHOLD_SIGMA_MEAN,
        THRESHOLD_SIGMA_SD
    );

    non_linearity ~ normal(NON_LINEARITY_SIGMA_MEAN, NON_LINEARITY_SIGMA_SD);
    binary_features ~ normal(BINARY_FEATURES_MEAN, BINARY_FEATURES_SD);

    sigma ~ normal(0, 0.3);

    LOG_UPLIFT ~ normal(
                product_promo_elasticity[OBSERVATION_TO_PRODUCT] .* asinh(non_linearity * LOG_PROMO_DEPTH) / non_linearity
                + product_promo_elasticity_intercept[OBSERVATION_TO_PRODUCT]
                + PSCYCHOLOGICAL_THRESHOLDS * thresholds_parameters
                + BINARY_FEATURE_COVARIATES * binary_features
                , sigma / WEIGHT);

    softmax_lp(thresholds_parameters, 1);
    softmax_lp(product_promo_elasticity, -1);
    softmax_lp(product_promo_elasticity_intercept, 1);

}

generated quantities {
   vector[NUMBER_OF_PRODUCT_CATEGORIES] generic_elasticity = overall_promo_price_elasticity + normal_rng(0, promo_price_sigma);
   vector[NUMBER_OF_PRODUCT_CATEGORIES] generic_intercept = overall_promo_price_elasticity_intercept + normal_rng(0, promo_price_sigma_intercept);
   ;
}
