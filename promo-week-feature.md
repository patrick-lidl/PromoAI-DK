## Problem
Promotion weeks vary from country to country and in some countries are not even stable over time

## Aproach
Change configuration options to include a simple way to define promotional weeks

promo_week_start:
  "2020-01-01": 0
  "2023-02-16": 3
  "2025-03-26": 0

The way how to read it is starting from 2020-01-01 the promotion week will start at weekday 0 (monday), starting from 2023-02-16 promotional week will be from weekday 3 (thursday).

## Implementation

The Idea is to change the Column "DATE" (year-week-one) to a promotional week (year-promo_week-promo_day_start). _Be aware that you have to adapt train_date env variable to match the new date definition for runs_

### Files
- /config/ProcessApt.yml -> Added promo_week_start block
- /src/process_apt.py -> added new argument to run_content with default to ensure compatibility with missing promo_week_start config
- ../apt_prep_base.py -> added optional promo week handling '_transform_to_promo_week'
- preprocessing -> downstream changes due to changed in promo_extract

### Open Questions
- Missed downstream impacts ?
- Bugs ?
- Databricks run not yet completed
- Results not evaluated


### Edge cases
These things have to be tested:
- Weeks of change could be problematic. May have to be manually edited/removed
- ?