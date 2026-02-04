## ECMWF → EC00 Classification Pipeline (End-to-End)



START
│
├── A) Inputs: ECMWF forecast runs (post-cleaning)
│   ├── EC00 long table: (issue_date, timestamp, values, tag/source metadata)
│   └── EC06_extended long table: (issue_time, valid_time, value, optional anchor/lead/source)
│
├── B) Normalization (xgboost_feature_alignment.py)
│   ├── EC00 normalization
│   │   ├── Filter tag == "Avg"
│   │   └── Standardize schema → (source="EC00", issue_date, timestamp, values)
│   │
│   ├── EC06_extended normalization
│   │   ├── Convert valid_time → Europe/Rome
│   │   ├── Rename fields: valid_time→timestamp, issue_time→issue_date, value→values
│   │   ├── Drop optional columns (anchor_date, lead_hours) if present
│   │   └── Standardize schema → (source="EC06_extended", issue_date, timestamp, values)
│   │
│   ├── Timestamp policy
│   │   ├── Convert timestamp to Europe/Rome
│   │   └── Drop tz-info → final tz-naive timestamps
│   │
│   └── Type coercion + row filtering
│       ├── Parse (timestamp, issue_date) with errors="coerce"
│       ├── Parse values numeric with errors="coerce"
│       └── Drop invalid rows (missing timestamp/issue_date/values)
│
├── C) Day-keying + Deduplication
│   ├── Create run key: issue_day = normalize(issue_date)  (midnight)
│   └── Deduplicate by mean over duplicates:
│       └── groupby(source, issue_day, timestamp) → mean(values)
│
├── D) Supervised dataset construction (build_supervised_dataset)
│   ├── Create labels from EC00
│   │   ├── target_issue_day = issue_day
│   │   ├── y_ec00 = EC00 values
│   │   └── asof_day = target_issue_day - 1 day
│   │
│   ├── Create features from asof_day runs
│   │   ├── x_ec00_prev00 = EC00(asof_day, timestamp)
│   │   └── x_ec06       = EC06_extended(asof_day, timestamp)
│   │
│   ├── Join features into labels
│   │   └── left-join on (asof_day, timestamp)
│   │
│   ├── Lead-time computation + horizon filtering
│   │   ├── lead_hours = (timestamp - target_issue_day) / 1 hour
│   │   └── keep 0 ≤ lead_hours < horizon_hours  (default 336)
│   │
│   └── Missingness handling
│       └── (optional) drop rows missing x_ec00_prev00 / x_ec06 / y_ec00
│
├── E) Output: aligned supervised parquet dataset
│   └── Columns:
│       ├── asof_day, target_issue_day, timestamp, lead_hours
│       └── x_ec00_prev00, x_ec06, y_ec00
│
├── F) Classification training (train_ec00_classification.py)
│   ├── Load supervised parquet
│   ├── Validate required columns exist
│   ├── Normalize dates (asof_day/target_issue_day normalized; timestamp parsed)
│   ├── Drop rows with missing required fields
│   ├── Sort by (target_issue_day, timestamp)
│   │
│   ├── Optional data QA (if enabled)
│   │   └── Check target_issue_day == asof_day + 1 day
│   │
│   ├── Optional safe time features (if enabled)
│   │   ├── hour_of_day from timestamp
│   │   ├── day_of_week from target_issue_day
│   │   └── month from target_issue_day
│   │
│   ├── Build classification target (down/flat/up)
│   │   ├── delta_ec00 = y_ec00 - x_ec00_prev00
│   │   └── y_cls via threshold:
│   │       ├── down if delta < -flat_threshold
│   │       ├── flat if |delta| ≤ flat_threshold
│   │       └── up   if delta >  flat_threshold
│   │
│   ├── Split days (time-based by target_issue_day)
│   │   ├── Train days
│   │   ├── Val days
│   │   └── Test days
│   │
│   ├── Add classification baselines
│   │   ├── y_hat_flat = flat always
│   │   └── y_hat_ec06_dir = direction of (x_ec06 - x_ec00_prev00) using same threshold
│   │
│   ├── Feature matrix + scaling
│   │   ├── Select features: x_ec00_prev00, x_ec06, lead_hours (+ time feats optional)
│   │   └── StandardScaler fit on train; transform val/test
│   │
│   ├── Train selected models
│   │   ├── LogisticRegression (optional class_weight balanced)
│   │   └── HistGradientBoostingClassifier
│   │
│   ├── Predict + attach probabilities (baselines + models)
│   │   ├── Baselines → one-hot probabilities
│   │   └── Models → predict_proba aligned to fixed class order
│   │
│   ├── Evaluate performance
│   │   ├── accuracy, balanced_accuracy, macro-F1
│   │   └── log_loss (probability-based)
│   │   └── also by lead_hours (val/test)
│   │
│   └── Write artifacts
│       ├── metrics.csv, metrics_by_lead.csv
│       ├── predictions_val.parquet, predictions_test.parquet
│       ├── scaler.joblib, model artifacts (logreg/hgb)
│       ├── run_config.json
│       └── optional: sample-day HTML plots
│
└── END

## WK+1 Opening Trend Forecast (EC00 + EC06_extended)

Build the supervised daily dataset (writes `datasets/wk1_opening_trend_supervised.parquet`):

- `python build_ec06_wk1_opening_trend_dataset.py`

Train models and write artifacts (default `artifacts/run_wk1_trend_001/`):

- `python train_ec06_wk1_opening_trend_forecast.py --model ridge`

Generate a single-run HTML report:

- `python report_wk1_opening_trend_run.py --run-dir artifacts/run_wk1_trend_001`
