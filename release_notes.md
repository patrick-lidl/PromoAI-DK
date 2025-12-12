# Release Notes
## 8.0.0 (2025-12-12)

### Refactor

- Uplift is now defined as the increase in sales during the promotional period, this mainly affects promotions that are shorter than a full week.


## v7.15.2 (2025-11-26)

### Fix

- ModelEvaluationLogging: Removed promotions where APT Prognosed are equal to zero (i.e. no entry in APT)


## v7.15.0 (2025-11-24)

### Fix

- Pinned DuckDB version 1.3.1 due to out of memory errors


## v7.9.0 (2025-09-19)

### Feature

- Stock data can be utilized, to improve the sales censoring heuristic. For implementation, see the data_manager.yml and PromoPotential.yml.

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
