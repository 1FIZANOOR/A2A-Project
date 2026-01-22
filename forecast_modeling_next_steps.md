# Next Steps: Simple Forecasting (Regression -> XGBoost)

This document extends `ecmwf_alignment_logic.md` with a **high-level** modeling approach that keeps the dataset **aligned**, **leakage-free**, and **consistent with data availability**.

## 1) Problem framing (what we are predicting)

Using the current alignment scope, the supervised problem is:

- **As-of day**: `asof_day = D` (information we are allowed to use)
- **Target issue day**: `target_issue_day = D+1` (what we want to predict)
- **Label**: `y_ec00` = `EC00` issued on `target_issue_day`
- **Features (known on `asof_day`)**:
  - `x_ec00_prev00` = `EC00` issued on `asof_day`
  - `x_ec06` = `EC06_extended` issued on `asof_day`
  - `lead_hours` = `(timestamp - target_issue_day)` in hours (known from the forecast grid)

Key rule: **for every row, features must be computable using only runs available on `asof_day`**.

## 2) Data contract (alignment + consistency)

Treat the supervised dataset as a contract:

- **Primary keys**: (`target_issue_day`, `timestamp`) and (`asof_day`, `timestamp`) for feature joins.
- **Run selection is day-based**: normalize `issue_date -> issue_day` and join using `issue_day`.
- **One run per day per source**: ensure each (`source`, `issue_day`) maps to the intended run; otherwise dedup/averaging can mix runs and create inconsistency.
- **Timezone policy is stable**: convert to a single timezone *before* dropping timezone info; keep timestamps consistent across all sources.
- **Horizon filtering is explicit**: keep only `0 <= lead_hours < horizon_hours` so the model sees a consistent forecast window.

If any of these rules change, update the dataset builder first; do not "fix" misalignment inside the model code.

## 3) Minimum viable baselines (before ML)

Start with baselines that respect `asof_day`:

- **Persistence baseline**: `y_hat = x_ec00_prev00`
- **Single-source baseline**: `y_hat = x_ec06`
- **Simple blend**: `y_hat = a*x_ec00_prev00 + (1-a)*x_ec06` (fit `a` on training only)

These baselines are also your fallbacks at inference time when a feature is missing.

## 4) Train/validation/test (avoid leakage by construction)

Use **time-based splits** by `target_issue_day` (never random splits):

- Train on an initial time span, validate on the next span, test on the most recent span.
- Optional: use **rolling/expanding** evaluation windows to ensure stability over time.

Leakage guardrails:

- Do not use any feature derived from `EC00(target_issue_day)` (that is the label).
- Any engineered feature must be computable on `asof_day` (e.g., `hour_of_day`, `month`, `lead_hours` are OK; future observations are not).

## 5) First model: linear regression (keep it boring)

Goal: verify the pipeline end-to-end with the simplest model.

- **Features**: `[x_ec00_prev00, x_ec06, lead_hours]`
- **Model**: linear regression or ridge regression
- **Output**: `y_hat_ec00` for each (`target_issue_day`, `timestamp`)

Keep this stage focused on:

- correctness of joins and horizon filtering,
- consistent handling of missing values,
- stable metrics by `lead_hours` (error typically grows with lead time).

## 6) Second model: XGBoost regression (same contract, more capacity)

Once the regression baseline is stable, swap the estimator:

- **Features**: start identical to regression; add only a small set of safe time features if needed
  - examples: `hour_of_day`, `day_of_week`, `month`, and/or a binned `lead_hours`
- **Modeling choice**:
  - single global model with `lead_hours` as a feature (simplest), or
  - separate models per lead-hour bucket (more work; consider only if needed)

The critical constraint remains unchanged: **no feature may "peek" beyond `asof_day`**.

## 7) Inference workflow (mirrors training exactly)

Given today `asof_day = D`:

1. Load runs available on `D` (`EC00`, `EC06_extended`).
2. Build the feature grid for `target_issue_day = D+1` and the required `timestamp` horizon.
3. Compute `lead_hours` from (`timestamp`, `target_issue_day`).
4. Predict `y_hat_ec00` with the trained model.
5. If a feature is missing for some rows, fall back to a baseline (and log the coverage rate).

Deliverable output should always carry:

- `asof_day`, `target_issue_day`, `timestamp`
- predictions (`y_hat_ec00`)
- optional: which fallback was used (if any)

## 8) Operational checks (alignment + availability)

Before trusting metrics, add routine checks (as asserts or simple reports):

- Coverage by day: do we have both sources on each `asof_day`?
- Coverage by horizon: do we have features across the full `0..horizon_hours` window?
- Duplicate run detection: multiple `issue_date` values within the same (`source`, `issue_day`).
- "Future feature" check: verify feature `issue_day == asof_day` for every row.

If these checks fail, treat it as a data pipeline bug, not a modeling problem.

## 9) What "done" looks like for the first iteration

- A reproducible dataset build (same inputs -> same rows/columns).
- Baselines + regression trained and evaluated with time splits.
- XGBoost trained as a drop-in replacement, showing clear improvements (overall and by `lead_hours`).
- A deterministic inference step that produces forecasts using only `asof_day` data, with explicit handling for missing inputs.
