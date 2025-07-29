# Release Notes

## v7.2.0

### Features

- PromoPotential: Added option to set a threshold so the unconstrained demand is only utilized,
  if the OOS is assumed to be at a country level and not just due to a suboptimal item allocation to the stores (censored_stores_threshold)

## v7.1.1 (2025-07-24)

### Fix

- PromoPotential: Cast CURVE and POTENTIAL_PURCHASES from double to float and round to 4 decimals to reduce memory requirements

## v7.1.0 (2025-07-23)

### Features

- Add separarate configuration for APT features during the preprocessing, to make this selection dynamic.

## v7.0.0 (2025-07-09)

### General

- Upgrade python to 3.11 - 3.12 to match required packages

### Features

- Added support for duckdb and transitioned PromoPotential from pandas to duckdb due to very high memory requirements

## v6.3.0 (2025-06-13)

### Features

- Added artifacts to mlflow logging to contiuously track model performance
- Added evaluation for additional optional dependencies

### Documentation

- Added release_notes.md
