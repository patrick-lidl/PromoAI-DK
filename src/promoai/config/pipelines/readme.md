# Pipeline clusters

The configs in here will be automatically loaded and available for the specific pipeline when run. For that to work,
the names need to match. So if I want the pipeline called Filter to access the configs in here called Filter, I have
to have 100% the same name.

It is generally not recommended, but for e.g. PromoBacktest it makes sense to have access to Promo configs. You can
achieve this in config/pipelines
