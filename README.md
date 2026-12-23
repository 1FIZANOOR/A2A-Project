
# Machine Learning for ECMWF Forecast Revision Prediction and Energy Market Analytics

## Project Overview

This project investigates the predictability of ECMWF forecast revisions using statistical modelling, machine learning, and deep learning techniques, with applications in European electricity market analytics.

The framework integrates historical EC00 and EC06 forecast runs to construct temporally aligned supervised learning datasets and anticipate subsequent forecast revisions across multiple forecast horizons.

The repository explores classification, regression, deep learning-based forecasting, uncertainty analysis, feature importance, and baseline benchmarking, supported by chronological model validation and automated analytical reporting.

## Research Objective

To evaluate whether previously available forecast information can improve the prediction of subsequent residual-load forecast revisions and provide additional predictive information for energy market applications.

# ECMWF → EC00 Classification Pipeline (End-to-End)

```text
START
│
├── A) Inputs: ECMWF forecast runs (post-cleaning)
│   ├── EC00 long table
│   │   └── issue_date, timestamp, values, tag/source metadata
│   └── EC06_extended long table
│       └── issue_time, valid_time, value, anchor/lead/source
│
├── B) Normalization (xgboost_feature_alignment.py)
│   ├── EC00 normalization
│   │   ├── Filter tag == "Avg"
│   │   └── Standardize schema
│   ├── EC06_extended normalization
│   │   ├── Convert valid_time to Europe/Rome
│   │   ├── Rename fields
│   │   ├── Drop optional columns
│   │   └── Standardize schema
│   ├── Timestamp policy
│   │   ├── Convert timestamps to Europe/Rome
│   │   └── Remove timezone information
│   └── Type coercion and row filtering
│       ├── Parse timestamps and issue dates
│       ├── Parse numeric values
│       └── Drop invalid rows
│
├── C) Day-keying and Deduplication
│   ├── Create run key: issue_day
│   └── Aggregate duplicate observations using the mean
│
├── D) Supervised Dataset Construction
│   ├── Create labels from EC00
│   │   ├── target_issue_day = issue_day
│   │   ├── y_ec00 = EC00 values
│   │   └── asof_day = target_issue_day - 1 day
│   ├── Create features from asof_day runs
│   │   ├── x_ec00_prev00
│   │   └── x_ec06
│   ├── Join features into labels
│   │   └── Left join on asof_day and timestamp
│   ├── Lead-time computation and horizon filtering
│   │   └── Default horizon: 336 hours
│   └── Missingness handling
│
├── E) Output: Aligned Supervised Parquet Dataset
│   ├── asof_day, target_issue_day, timestamp
│   ├── lead_hours
│   ├── x_ec00_prev00, x_ec06
│   └── y_ec00
│
└── F) Classification Training (train_ec00_classification.py)
    ├── Load supervised parquet
    ├── Validate required columns
    ├── Normalize dates and timestamps
    ├── Drop invalid rows and sort observations
    ├── Perform optional data quality checks
    ├── Generate safe temporal features
    └── Build classification target (down/flat/up)
```
