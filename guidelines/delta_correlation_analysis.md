# EC00/EC06 Delta Correlation Analysis (Pointwise; Pearson + Spearman)

## Objective
You want to quantify relationships between:

1. **True EC00 day-over-day changes** (what EC00 *actually* did from the previous day’s EC00 run to the target day’s EC00 run)
2. A second “delta-like” quantity based on **EC06_extended from the previous day**
3. The same relationships when **EC00 is replaced by model forecasts**, i.e. links between:
   - the **true deltas** (changes in EC00 run)
   - the **forecast-derived deltas** (changes implied by each forecasting model)

This document describes:
- the required datasets/artifacts
- how to construct the delta columns
- how to compute **pointwise** correlation (Pearson and Spearman)
- recommended stratifications (lead bins/regimes)
- how to handle forecaster outputs (what must be saved / joined before analysis)

---

## Data model and join keys

### Canonical supervised dataset
The aligned supervised dataset described in [ecmwf_alignment_logic.md](ecmwf_alignment_logic.md) contains (at minimum):

- `asof_day` (day D): the day whose runs are used as features
- `target_issue_day` (day D+1): the EC00 run day being predicted/evaluated
- `timestamp`: valid time (hourly)
- `lead_hours`: lead time relative to the target run day (computed from `timestamp - target_issue_day`)
- `x_ec00_prev00`: EC00 value issued on `asof_day` at `timestamp`
- `x_ec06`: EC06_extended value issued on `asof_day` at `timestamp`
- `y_ec00`: EC00 value issued on `target_issue_day` at `timestamp`

This is the most complete “ground truth + features” table for delta construction.

### Forecast artifact outputs (current behavior)
The forecaster in [train_ec00_forecast.py](train_ec00_forecast.py) writes:
- `predictions_val.parquet`
- `predictions_test.parquet`
- optionally `predictions_asof_YYYY-MM-DD.parquet`

These contain prediction columns such as `y_hat_persistence`, `y_hat_ec06`, `y_hat_blend`, `y_hat_ridge`, `y_hat_xgb`, etc.

Important: as currently written, the saved prediction parquets include keys + predictions (and `y_ec00` for val/test), but **do not guarantee** that feature columns like `x_ec00_prev00` and `x_ec06` are saved alongside. Delta analysis therefore requires a **join back** to the supervised dataset, or updating the forecaster to persist the feature columns in the prediction files.

### Required join keys
Use these keys to join predictions back to the supervised dataset:

- `asof_day`
- `target_issue_day`
- `timestamp`
- `lead_hours`

In practice, `(asof_day, target_issue_day, timestamp)` is often sufficient, but including `lead_hours` makes the join more robust to any accidental timestamp/day ambiguity.

---

## Definitions: “true” deltas and EC06-based deltas

All correlation is performed **pointwise**: each row (a specific `(asof_day, target_issue_day, timestamp, lead_hours)`) contributes one pair of values.

Let:
- $y \equiv y\_\mathrm{ec00}$ = EC00 at `target_issue_day` (the realized run)
- $x\_{00} \equiv x\_\mathrm{ec00\_prev00}$ = EC00 on the previous day (`asof_day`)
- $x\_{06} \equiv x\_\mathrm{ec06}$ = EC06_extended on the previous day (`asof_day`)

### 1) True EC00 change (day-over-day delta)
This is the “true delta” you referenced:

- `delta_true_ec00 = y_ec00 - x_ec00_prev00`

Interpretation: how much EC00 changes from the previous day’s EC00 run to today’s EC00 run, at the same valid time `timestamp`.

### 2) EC00-vs-EC06(previous-day) delta
You also want a *delta-like* quantity based purely on previous-day information:

- `delta_ec06_minus_prev00 = x_ec06 - x_ec00_prev00`

Interpretation: how much EC06_extended (previous day) differs from EC00 (previous day) at the same valid time.

### 3) Relationship of interest (baseline, no model)
Compute the association between:

- `delta_true_ec00`  **vs**  `delta_ec06_minus_prev00`

using Pearson and Spearman correlations (details below).

---

## Definitions: forecast-derived deltas

Now replace realized EC00 with forecasted EC00, then compare the forecast-implied changes to the true EC00 changes.

Let $\hat{y}^{(m)}$ be the prediction from model `m` (e.g., `y_hat_ridge`, `y_hat_xgb`, `y_hat_blend`, …).

### Forecast delta relative to previous-day EC00
For each model `m`:

- `delta_hat_ec00_vs_prev00__<m> = y_hat_<m> - x_ec00_prev00`

This is the cleanest “forecast delta” analogue to `delta_true_ec00`.

### True-vs-forecast relationship of interest
For each model `m`, quantify the link between:

- `delta_true_ec00` **vs** `delta_hat_ec00_vs_prev00__<m>`

This answers: “When EC00 truly shifts up/down vs yesterday, does the model forecast imply the same direction/magnitude shift?”

### Optional: forecast-vs-EC06(previous-day) analogue
If useful for additional diagnostics, you can also compute:

- `delta_hat_ec00_minus_ec06prev__<m> = y_hat_<m> - x_ec06`

and relate:

- `delta_ec06_minus_prev00` **vs** `delta_hat_ec00_minus_ec06prev__<m>`

---

## Correlation methodology (Pearson and Spearman)

For any two series $A$ and $B$ computed pointwise over rows:

- **Pearson** correlation: linear association
- **Spearman** correlation: rank-based monotonic association (robust to outliers / nonlinearity)

### Recommended computation rules
1. Build a mask requiring both values to be finite: `A.notna() & B.notna()` (and optionally `np.isfinite`).
2. Compute:
   - `corr_pearson = A.corr(B, method="pearson")`
   - `corr_spearman = A.corr(B, method="spearman")`
3. Record `n = mask.sum()` alongside each correlation.

### Why both?
- Pearson is sensitive to scale and outliers but interpretable for linear signal.
- Spearman captures “directional agreement” even if the relation is nonlinear.

---

## Stratifications (high value; still pointwise)

Because relationships can vary strongly by lead time, compute correlations for:

1. **Overall** (all rows in a split)
2. **By lead bin** using the same bins as evaluation tooling in [a2a_eval.py](a2a_eval.py):
   - defaults: `[0, 24, 72, 168, 336, 720, 999999]` (hours)
   - add `lead_bin = add_lead_bins(df, bins)`
3. **By lead regime** (pre/post 168h) using `add_lead_regime(df, threshold_hours=168.0)`

Within each group, compute Pearson + Spearman for the same pair(s).

---

## Handling forecaster outputs (saving + join-back)

### Problem to solve
Delta analysis requires `x_ec00_prev00` and `x_ec06`.

- The supervised dataset has them.
- Forecast prediction parquets may not.

Therefore, for **every predictions parquet**, create a “prediction+features” table before computing deltas:

1. Load predictions parquet (`predictions_val.parquet`, `predictions_test.parquet`, or `predictions_asof_*.parquet`).
2. Load the aligned supervised dataset parquet.
3. Join predictions to supervised dataset on:
   - `asof_day`, `target_issue_day`, `timestamp`, `lead_hours`
4. Validate that joined rows are near-1:1:
   - check duplicates in keys
   - check merge indicator counts (left-only/right-only)
5. Save the joined table for reuse, e.g.:
   - `artifacts/<run>/predictions_val_with_features.parquet`
   - `artifacts/<run>/predictions_test_with_features.parquet`

### Special case: `predictions_asof_*.parquet`
These may not contain `y_ec00` (because it can be “future” inference). That’s fine:
- you can still compute forecast deltas (`y_hat - x_ec00_prev00`, `y_hat - x_ec06`)
- but you cannot compute correlations against `delta_true_ec00` unless `y_ec00` exists for that asof day in the dataset.

---

## Recommended outputs

Produce both machine-readable and human-readable outputs.

### 1) A “long” delta table (parquet)
For each split/run/model, write a table with at least:

- keys: `run`, `split`, `asof_day`, `target_issue_day`, `timestamp`, `lead_hours`, `lead_bin`, `lead_regime`
- values:
  - `delta_true_ec00`
   - `delta_ec06_minus_prev00`
  - one column per model: `delta_hat_ec00_vs_prev00__<m>`

### 2) A correlation summary table (csv)
One row per `(run, split, grouping, group_value, model, pair_name)` containing:

- `corr_pearson`
- `corr_spearman`
- `n`

### 3) Optional plots
- Scatter: `delta_true_ec00` vs `delta_hat_ec00_vs_prev00__<m>` (downsample if large)
- Line/heatmap: correlation vs `lead_bin`

---

## Data quality and gotchas

- **Timezone/normalization**: the alignment logic normalizes days and stores tz-naive timestamps; ensure all joins use normalized dates (`.dt.normalize()`) consistently.
- **Duplicates**: if there are multiple rows per key (due to upstream aggregation changes), correlations can be biased; enforce uniqueness on join keys.
- **Missingness**: correlations should report `n` after masking; compare `n` across models to avoid misleading comparisons.
- **Split leakage**: keep correlations computed strictly within split (val/test), consistent with how artifacts were generated.

---

## Next implementation steps (code)

1. Add a script (suggested name: `delta_correlation_analysis.py`) that:
   - loads supervised dataset parquet
   - loads one or more `artifacts/<run>/predictions_<split>.parquet`
   - joins to get `x_ec00_prev00` and `x_ec06`
   - computes delta columns
   - computes pointwise Pearson/Spearman overall + by lead bin/regime
   - saves delta tables and correlation summaries
2. (Optional, but recommended) update [train_ec00_forecast.py](train_ec00_forecast.py) to persist `x_ec00_prev00` and `x_ec06` in `predictions_{val,test}.parquet` to remove the join-back requirement.
