# EC06-Extended -> WK+1 Opening Trend Forecast: Problem Setup & Alignment Logic

This document defines a **new supervised forecasting problem** that uses **ECMWF EC00 + EC06_extended** information to predict the **WK+1 electricity future**'s **opening-session midprice trend**.

It is meant to be a *technical appendix* to support a later training script, and it reuses:

- `guidelines/ecmwf_alignment_logic.md` for **ECMWF run normalization + day-based run keys**
- `guidelines/delta_forecast_modeling_and_reporting.md` for **train/val/test conventions** and artifact/reporting structure (ignoring the delta-specific target parts)

---

## 1) Goal (what we want to predict)

We trade the **German WK+1** product (front-week / next-week contract) and want to quantify:

- how **EC06_extended** changes relate to the **next-day** opening-session price behaviour (day-ahead forecast), and
- whether EC06_extended can forecast the **early-session trend** of the WK+1 quote.

The target is computed from **minute-level order-book best bid/ask** (midprice), restricted to the **first `h` hours** of the market session.

---

## 2) Data sources

### 2.1) Price data (WK+1 minute book)

CSV:

- `datasets/prices/Ger_WK+1_Orders (Best)_Minute1_20190101_20260130.csv`

Observed columns (first column is an unnamed row index):

- `index`: timestamp (minute)
- `prod`: product code like `Wk01-21`
- `bidPrice`, `bidQuantity`
- `askPrice`, `askQuantity`

### 2.2) ECMWF inputs (EC00 + EC06_extended)

This repo already standardizes EC00 + EC06_extended into a long format and uses `issue_day = issue_date.normalize()` as the daily run key. The same conventions should be reused here (see `guidelines/ecmwf_alignment_logic.md`).

Key expectations:

- Each day has one intended EC00 run and one intended EC06_extended run.
- Forecasts are hourly with a **~14-day horizon** (commonly 336h).

---

## 3) Terminology & calendars

### 3.1) Trading day vs calendar day

We can only trade the WK+1 product **Monday–Friday**.

Define:

- `trade_day`: a date for which we will compute an opening-session price metric (typically Mon–Fri)
- `asof_day`: the day on which features are available and the forecast is produced
- `target_day`: the day whose opening-session metric we want to forecast

**Important:** “day before” must be interpreted carefully due to weekends and ECMWF horizon limits.

#### Recommended (production-consistent) schedule

To keep the workflow consistent with:

- “forecast done on the day before”, and
- “I can run forecasts only on Mon–Fri”, and
- “features come from a 14-day ECMWF horizon but must cover exactly next week”,

the cleanest initial scope is:

- `asof_day = target_day - 1 calendar day`
- restrict **`asof_day` to Mon–Thu** (we can run forecasts only on Mon–Fri, but Fri->Sat is not a trade day)
- restrict **`target_day` to Tue–Fri**

This means:

- No Monday target is modeled initially (it would require Sunday asof, and also tends to exceed a strict 14-day “next-week” slice depending on the definition).

> If Monday forecasts are required later, add a dedicated Monday path (see §9.3).

### 3.2) What “WK+1 / next week” means

For any given `target_day`, the WK+1 product represents delivery over the **next ISO week**:

- `delivery_week_start`: Monday 00:00 (local)
- `delivery_week_end`: `delivery_week_start + 7 days`

You can infer the delivery week in two equivalent ways:

1) From the product code `prod = WkWW-YY`:
   - `delivery_week_start = Timestamp.fromisocalendar(2000+YY, WW, 1)`
2) From `target_day`:
   - `delivery_week_start = monday_of(target_day) + 7 days`

In practice, prefer **(1)** because it ties features to *what is actually quoted in the dataset* and makes roll-week QA easier.

---

## 4) Price-side target construction (from bids/asks)

### 4.1) Midprice series

For each minute record:

- keep only rows where both `bidPrice` and `askPrice` are present
- compute `mid = 0.5 * (bidPrice + askPrice)`

This yields an irregular (but usually dense) minute series of tradable midquotes.

### 4.2) Opening-session window (“first h hours”)

We need a deterministic definition of the opening window.

Recommended robust approach:

1) Choose a fixed local session start time `session_start` (configurable; start with `06:00` Europe/Berlin).
2) For each `trade_day`:
   - define `window_start = first timestamp >= trade_day + session_start` with valid midprice
   - define `window_end = window_start + h hours`
   - filter midquotes to `window_start <= ts < window_end`

Minimum data requirements (to avoid noisy labels):

- require at least `min_obs` midquotes in the window (e.g., 30–60 minutes worth)

Store window diagnostics per day (for QA):

- `window_start`, `window_end`
- `n_mid_obs`
- `%_valid = n_mid_obs / (h*60)` (if the grid is 1-min)

### 4.3) “Trend” definition inside the opening window

We want a scalar target per day that captures the opening move.

Two practical definitions:

**A) Simple within-window delta (recommended first pass)**

- `trend_h = mid_last - mid_first`
  - `mid_first`: midquote at `window_start`
  - `mid_last`: last available midquote before `window_end`

Units: price (EUR/MWh, etc.).

**B) Linear slope (more robust to noise)**

Fit `mid_t = a + b*t` on the minute points in the window:

- `trend_h = b` (price per hour if `t` is measured in hours from window_start)

This reduces sensitivity to a single last quote.

### 4.4) Target variable `y` (use `y_trend`)

Use the opening-window trend on the **target day** as the supervised label:

- `y_trend = trend_h(target_day)`

With the recommended definition in §4.3.A, `y_trend` is already a **delta with respect to the first midprice of the target day** (`mid_last - mid_first`), which is typically stationary enough to model directly.

Optional lag feature / baseline (not the label):

- `x_trend_prev = trend_h(asof_day)` (same computation on the previous trade day)

---

## 5) ECMWF feature alignment for “exactly next week”

This is the core alignment step: given an ECMWF issue day (`asof_day`) and a WK+1 contract (defined by `prod` / delivery week), build features from **only the forecast hours that fall within the delivery week**.

### 5.1) Run identity (reuse existing day-key logic)

Reuse the conventions in `guidelines/ecmwf_alignment_logic.md`:

- parse timestamps and convert to a consistent local timezone (recommend: `Europe/Berlin`)
- drop timezone info (store tz-naive timestamps) *after* converting
- define `issue_day = issue_date.normalize()`
- deduplicate by `(source, issue_day, timestamp)` using mean aggregation

### 5.2) Delivery-week slicing

For each sample keyed by `(asof_day, target_day, prod)`:

1) Compute `delivery_week_start` and `delivery_week_end` (preferably from `prod`)
2) Take the ECMWF forecasts **issued on `asof_day`**:
   - `EC00(asof_day, timestamp)`
   - `EC06_extended(asof_day, timestamp)`
3) Filter forecast timestamps to:
   - `delivery_week_start <= timestamp < delivery_week_end`

This produces a week-long hourly sequence for both sources.

### 5.3) Feature representations

There are two main “shapes” that work well.

**Option 1: Summary statistics (simplest, DST-safe)**

Compute per-run aggregates over the delivery week:

- `ec00_wk_mean`, `ec00_wk_min`, `ec00_wk_max`, `ec00_wk_std`
- `ec06_wk_mean`, `ec06_wk_min`, `ec06_wk_max`, `ec06_wk_std`
- `spread_wk_mean = ec06_wk_mean - ec00_wk_mean`
- (optional) quantiles: `q10`, `q50`, `q90`

Pros: compact, robust to missing hours and DST weeks.

**Option 2: Full 7x24 curve (richer, but needs strict QA)**

Define an hour index:

- `wk_hour = int((timestamp - delivery_week_start) / 1 hour)` in `[0, 167]`

Pivot to wide:

- `ec00_h000 ... ec00_h167`
- `ec06_h000 ... ec06_h167`
- (optional) `spread_h000 ... spread_h167`

Pros: retains full shape information; works well with ridge / tree models.
Cons: needs explicit handling for DST weeks (167/169 hours in local time) and missing timestamps.

Recommendation: start with Option 1, then add Option 2 once the pipeline is stable.

### 5.4) No-leakage rule

For each `(asof_day -> target_day)` example, **only** ECMWF rows with:

- `issue_day == asof_day`

must be used to build features.

Never use `target_day` runs, even if they exist, because that would leak information that is not available at forecast time.

---

## 6) Final supervised dataset contract (recommended)

Build a *daily* supervised table, one row per forecast event:

Key columns:

- `asof_day` (date)
- `target_day` (date)
- `prod` (WK+1 product code observed on `target_day`)
- `delivery_week_start` (date or datetime)
- `delivery_week_end` (date or datetime)

Price-derived columns:

- `y_trend` (target-day opening trend over `h` hours)
- `x_trend_prev` (optional feature: asof-day opening trend over `h` hours)
- QA: `n_mid_obs_target`, `n_mid_obs_asof`, `window_start_target`, …

ECMWF features (Option 1 example):

- `ec00_wk_mean`, `ec00_wk_min`, `ec00_wk_max`, `ec00_wk_std`
- `ec06_wk_mean`, `ec06_wk_min`, `ec06_wk_max`, `ec06_wk_std`
- `spread_wk_mean`, `spread_wk_std` (optional)
- QA: `n_ec00_wk_hours`, `n_ec06_wk_hours`

Calendar features (safe to add):

- `target_dow` (0=Mon … 6=Sun)
- `target_month`
- `days_to_delivery = (delivery_week_start - target_day).days`

> Suggested training target for a first model: **`y_trend`** (already a within-window delta, typically stationary enough).

---

## 7) Train/val/test splitting (time-based)

Mirror the approach in `guidelines/delta_forecast_modeling_and_reporting.md`:

- Split by **unique `target_day`** in chronological order.
- Recommended:
  - test = last N target days (e.g., 90)
  - val = previous N target days (e.g., 90)
  - train = everything earlier

Because this is a daily dataset, the split is clean and avoids leakage.

---

## 8) Baselines and “impact” interpretation

To isolate the “EC06_extended impact”, keep explicit baselines:

**Zero-trend baseline**

- predict `y_trend_hat = 0.0`

**Persistence (lag-1)**

- predict `y_trend_hat = x_trend_prev`

**EC06-vs-EC00 spread baseline**

Use a simple mapping from the EC06-EC00 spread to the expected price-trend:

- `x_spread = spread_wk_mean` (or a richer spread summary)
- fit `y_trend ~ alpha + beta * x_spread` on train

This provides:

- a direct “impact” coefficient (beta)
- a baseline to compare against ML models

Then incrementally add richer feature sets (full curves, time features, etc.).

---

## 9) Edge cases & required QA checks

### 9.1) Missing / sparse price windows

Drop (or flag) days where:

- `n_mid_obs` is below threshold
- the window is abnormal (e.g., window_start missing after session_start)

### 9.2) Duplicate or multiple ECMWF runs per day

As in `guidelines/ecmwf_alignment_logic.md`, deduplication averages duplicate `(source, issue_day, timestamp)` points.

Also add a QA summary per `issue_day`:

- number of distinct `issue_date` values per `source`
- if >1, decide whether to select a canonical run time instead of averaging

### 9.3) Monday targets (out-of-scope in the initial schedule)

If you later require Monday targets while still avoiding weekend runs, you must decide on one of:

1) **Run the forecast on Sunday** (breaks the “Mon–Fri only” constraint)
2) **Use Friday ECMWF** and accept that “WK+1 relative to Monday” may exceed a strict 14-day slice (requires partial-week features or a longer horizon)
3) **Change the target definition** for Monday (e.g., forecast only the first K days of the delivery week)

Do not silently include Mondays without explicitly handling horizon coverage.

### 9.4) DST weeks

If you use the “full 7x24 curve” representation, explicitly handle local DST transitions:

- either build in UTC to guarantee 168 hours, or
- allow 167/169 hour weeks and use summary stats, or
- fill missing hours / drop extra hours deterministically.

### 9.5) Contract roll weeks

Because `prod` changes weekly, ensure your join keys include `prod` and/or `delivery_week_start` so that:

- ECMWF features are built for the *correct delivery week*
- price targets are computed for the *quoted contract on target_day*

---

## 10) Implementation sketch (training script checklist)

1) Load price CSV
   - parse timestamps
   - compute `mid` where bid+ask exist
   - compute per-day opening window metrics -> `trend_h(day)`
2) Build the `asof_day -> target_day` mapping
   - `target_day = asof_day + 1 day`
   - keep `asof_day` in Mon–Thu, `target_day` in Tue–Fri
3) For each `(asof_day, target_day)` row
   - identify `prod` on `target_day` (WK+1 product code)
   - compute `delivery_week_start/end` from `prod`
4) Load ECMWF long table (or raw parquets)
   - normalize + dedupe by `issue_day`
5) Build ECMWF features for `(asof_day, delivery_week_start/end)`
6) Assemble supervised table
   - compute `y_trend` (+ optional `x_trend_prev`)
   - join features
   - enforce no-leakage (`issue_day == asof_day`)
7) Split, train, evaluate, and save artifacts
   - mirror artifact conventions (predictions + metrics + config)
