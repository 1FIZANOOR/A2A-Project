# ECMWF Run Alignment Logic (EC00 + EC06_extended)

This document describes how `xgboost_feature_alignment.py` aligns ECMWF runs to build a supervised dataset.

## Goal
Predict tomorrow’s `EC00` (`target_issue_day = D+1`) using only the information available on the previous day (`asof_day = D`):

- Feature 1: `EC00` issued on `asof_day`
- Feature 2: `EC06_extended` issued on `asof_day`
- Label: `EC00` issued on `target_issue_day`

## Inputs (after cleaning)
Long/tidy table with:

- `source`: `EC00` or `EC06_extended`
- `issue_date`: run issue datetime
- `timestamp`: valid time of the forecast (hourly)
- `values`: forecast value

## Normalization performed in `xgboost_feature_alignment.py`
- **EC00**: filters `tag == "Avg"`, renames `value → values`, sets `source = "EC00"`, keeps `timestamp/values/issue_date`.
- **EC06_extended**: converts `valid_time` to `Europe/Rome`, optionally filters `source == "EC06_extended"`, renames:
  - `valid_time → timestamp`
  - `value → values`
  - `issue_time → issue_date`
  Drops `anchor_date` / `lead_hours` if present, sets `source = "EC06_extended"`.
- **Timezones**: `timestamp` is converted to `Europe/Rome` before timezone info is dropped; the final dataset stores tz-naive timestamps.
- **Parsing & dropping**: coerces `timestamp/issue_date` via `pd.to_datetime(..., errors="coerce")` and `values` via `pd.to_numeric(..., errors="coerce")`, then drops rows with missing/invalid fields.
- **Run key**: `issue_day = issue_date.normalize()` (midnight). All joins are day-based.
  - Important: ensure each `(source, issue_day)` represents the single intended run for that day; otherwise multiple issue times will be averaged during deduplication.
- **Optional filter**: `issue_day >= 2020-01-01` (default in `build_long_df`).

## Deduplication
Duplicates are aggregated with a mean:

- key: `(source, issue_day, timestamp)`
- value: `mean(values)`

## Supervised dataset construction
1. Build labels from `EC00`:
   - `target_issue_day = issue_day`
   - `y_ec00 = values`
   - `asof_day = target_issue_day - 1 day`
2. Build features on `asof_day`:
   - `x_ec00_prev00` from `EC00(asof_day, timestamp)`
   - `x_ec06` from `EC06_extended(asof_day, timestamp)`
3. Left-join features into labels on `(asof_day, timestamp)`.
4. Compute `lead_hours = (timestamp - target_issue_day) / 1 hour`.
5. Keep `0 <= lead_hours < horizon_hours` (default: `336`).
6. If `dropna_features=True`, drop rows missing any of `x_ec00_prev00`, `x_ec06`, `y_ec00`.

## Output columns
`build_supervised_dataset(...)` returns:

- `asof_day`
- `target_issue_day`
- `timestamp`
- `lead_hours`
- `x_ec00_prev00`
- `x_ec06`
- `y_ec00`
