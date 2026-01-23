#!/usr/bin/env python
# coding: utf-8

# # XGBoost + Feature Importance
# 

# In[3]:


# === PART 1: Imports + file paths ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 00Z (EC Op) - parquet files
# BASE_DIR = Path("historical_00_06_00ens_06ens")
PAR00Z = r"C:\Users\FIZA.NOOR\Desktop\Next Steps\Updated historical data and code\wetransfer_hist_00_06_00ens_06ens-rar_2025-12-23_1114\hist_00_06_00ens_06ens\volue_residual_load_ec00_forecast_DE.parquet"

# 06Z (EC06) - parquet files
PAR06Z = r"C:\Users\FIZA.NOOR\Desktop\Next Steps\Updated historical data and code\wetransfer_hist_00_06_00ens_06ens-rar_2025-12-23_1114\EC_output\06Z_extended_0_336h_ALL.parquet"


# In[4]:


# !pip install xgboost


# In[ ]:


from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# In[9]:


# Load single parquet files directly
df00 = pd.read_parquet(PAR00Z)
df06 = pd.read_parquet(PAR06Z)

print("=== EC00 columns ===")
print(df00.columns.tolist())

print("\n=== EC06 columns ===")
print(df06.columns.tolist())


# In[10]:


# ----------------------------
# EC00: already mostly aligned
# ----------------------------
df00 = pd.read_parquet(PAR00Z)

# Keep only required columns
df00 = df00[["timestamp", "values", "issue_date"]].copy()

print("EC00 columns after cleaning:")
print(df00.columns.tolist())


# ----------------------------
# EC06: rename + drop columns
# ----------------------------
df06 = pd.read_parquet(PAR06Z)

# Rename columns
df06 = df06.rename(columns={
    "valid_time": "timestamp",
    "value": "values",
    "issue_time": "issue_date",
})

# Drop unwanted columns
drop_cols = ["anchor_date", "source", "lead_hours"]
df06 = df06.drop(columns=[c for c in drop_cols if c in df06.columns])

print("\nEC06 columns after cleaning:")
print(df06.columns.tolist())


# In[11]:


# === PART 2: Load parquet files and unify columns ===

def load_parquet_list(paths):
    dfs = []
    for p in paths:
        print("Loading:", p)
        df = pd.read_parquet(p)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

# Load raw data
df00 = load_parquet_list([PAR00Z])
df06 = load_parquet_list([PAR06Z])


print("\nShapes before cleaning:")
print("df00:", df00.shape)
print("df06:", df06.shape)

# Ensure common column name 'values'
df00.rename(columns={"value": "values"}, inplace=True)
df06.rename(columns={"value": "values"}, inplace=True)

# Keep key columns that we know exist
keep_cols_00 = [c for c in ["timestamp", "values", "issue_date"] if c in df00.columns]
keep_cols_06 = [c for c in ["timestamp", "values", "issue_date"] if c in df06.columns]

df00 = df00[keep_cols_00].copy()
df06 = df06[keep_cols_06].copy()

df00["source"] = "EC00"
df06["source"] = "EC06"

# Combine into one big dataframe
df = pd.concat([df00, df06], ignore_index=True)

print("\nCombined shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())


# In[12]:


# === PART 3: Datetime cleaning + feature engineering + split ===

# 1) Ensure timestamp is datetime
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

# 2) Drop rows without timestamp or value
df = df.dropna(subset=["timestamp", "values"]).copy()

# 3) Sort by time
df = df.sort_values("timestamp").reset_index(drop=True)

print("After cleaning:")
print("Rows:", len(df))
print("Time range:", df["timestamp"].min(), "->", df["timestamp"].max())

# 4) Time-based features
df["hour"]  = df["timestamp"].dt.hour
df["dow"]   = df["timestamp"].dt.dayofweek     # 0=Mon
df["month"] = df["timestamp"].dt.month

# Optional: encode source as 0/1
df["is_EC00"] = (df.get("source", "") == "EC00").astype(int)

# # 5) Lag features (previous hour and previous day)
df["lag1"]  = df["values"].shift(1)
df["lag24"] = df["values"].shift(24)
df["lag240"] = df["values"].shift(240)
# 6) Drop rows where lag features are NaN (the first 24 rows)
df = df.dropna(subset=[ "lag240"]).copy()

# 7) Choose feature columns
feature_cols = ["hour", "dow", "month", "lag240", "is_EC00"]
X = df[feature_cols]
y = df["values"]

print("\nFeature columns:", feature_cols)
print("X shape:", X.shape, " y shape:", y.shape)

# 8) Chronological 80/20 split
split_idx = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
time_test       = df["timestamp"].iloc[split_idx:]

print("\nSplit sizes:")
print("Train:", X_train.shape, " Test:", X_test.shape)
print("Test time range:", time_test.min(), "->", time_test.max())


# In[13]:


# === PART 4: Train XGBRegressor ===

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.5,
    colsample_bytree=1.0,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

# Predict on test
y_pred = model.predict(X_test)

# Metrics
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n=== XGBoost RESULTS (time + lags, EC00+EC06 combined) ===")
print(f"MAE : {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R2  : {r2:,.4f}")


# In[14]:


import numpy as np
import pandas as pd

def add_time_series_features(
    df,
    target_col="values",
    timestamp_col="timestamp",
    issue_date_col="issue_date",
    source_col="source",
):
    """
    Leakage-safe feature engineering for sequential prediction within each issue_date.
    Uses only past horizons (lags/rolling) and time metadata.
    """

    df = df.copy()

    # -------------------------------------------------
    # 0. Sort rows
    # -------------------------------------------------
    df = df.sort_values([source_col, issue_date_col, timestamp_col])

    # -------------------------------------------------
    # 1. Calendar / cyclic features
    # -------------------------------------------------
    ts = df[timestamp_col]
    df["hour"] = ts.dt.hour
    df["dow"] = ts.dt.dayofweek
    df["month"] = ts.dt.month

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]  = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * df["dow"] / 7)

    # -------------------------------------------------
    # 2. Lead-time features (metadata, not target-derived)
    # -------------------------------------------------
    delta = df[timestamp_col] - df[issue_date_col]
    df["lead_time_hours"] = delta.dt.total_seconds() / 3600
    df["lead_time_sin"] = np.sin(2 * np.pi * df["lead_time_hours"] / 24)
    df["lead_time_cos"] = np.cos(2 * np.pi * df["lead_time_hours"] / 24)

    # -------------------------------------------------
    # 3. Lag & rolling features (per source + issue_date)
    # -------------------------------------------------
    g = df.groupby([source_col, issue_date_col], sort=False)

    for lag in [1, 2, 3, 6, 12, 24]:
        df[f"{target_col}_lag{lag}"] = g[target_col].shift(lag)

    df[f"{target_col}_diff1"] = df[target_col] - df[f"{target_col}_lag1"]
    df[f"{target_col}_diff24"] = df[target_col] - df[f"{target_col}_lag24"]

    def _roll_mean(s, window):
        return s.shift(1).rolling(window, min_periods=1).mean()

    def _roll_std(s, window):
        return s.shift(1).rolling(window, min_periods=1).std()

    for window in [6, 12]:
        df[f"rolling_mean_{window}"] = g[target_col].apply(
            lambda s, w=window: _roll_mean(s, w)
        ).reset_index(level=[0, 1], drop=True)
        df[f"rolling_std_{window}"] = g[target_col].apply(
            lambda s, w=window: _roll_std(s, w)
        ).reset_index(level=[0, 1], drop=True)

    return df


def add_diurnal_stats_from_train(train_df, df, target_col="values"):
    train = train_df.copy()

    mean240_by_hour = (
        train.groupby("hour")[target_col]
             .mean()
             .reindex(range(24))
    )
    df["mean240_hour"] = df["hour"].map(mean240_by_hour)

    mask_short = train["lead_time_hours"] < 24
    mean24_by_hour = (
        train[mask_short]
             .groupby("hour")[target_col]
             .mean()
             .reindex(range(24))
    )
    df["mean24_hour"] = df["hour"].map(mean24_by_hour)

    train = train.copy()
    train["lead_hr"] = train["lead_time_hours"].round().astype(int)
    spread_by_lead = train.groupby("lead_hr")[target_col].agg(["min", "max"])
    spread_by_lead["spread"] = spread_by_lead["max"] - spread_by_lead["min"]

    df["spread_hour"] = (
        df["lead_time_hours"].round().astype(int).map(spread_by_lead["spread"])
    )

    return df


def leakage_audit(
    df,
    train_df,
    target_col="values",
    timestamp_col="timestamp",
    issue_date_col="issue_date",
    source_col="source",
):
    issues = []

    df_sorted = df.sort_values([source_col, issue_date_col, timestamp_col])
    g = df_sorted.groupby([source_col, issue_date_col], sort=False)

    lag1_expected = g[target_col].shift(1)
    lag1_actual = df_sorted[f"{target_col}_lag1"]
    lag1_mismatch = lag1_actual.notna() & (lag1_actual != lag1_expected)
    if lag1_mismatch.any():
        issues.append("values_lag1 mismatch within issue_date")

    roll_col = "rolling_mean_12"
    if roll_col in df_sorted.columns:
        roll_mean_expected = g[target_col].apply(
            lambda s: s.shift(1).rolling(12, min_periods=1).mean()
        ).reset_index(level=[0, 1], drop=True)
        roll_mean_actual = df_sorted[roll_col]
        roll_mismatch = roll_mean_actual.notna() & (~np.isclose(roll_mean_actual, roll_mean_expected, rtol=1e-6, atol=1e-6))
        if roll_mismatch.any():
            issues.append("rolling_mean_12 mismatch within issue_date")

    mean240_by_hour = train_df.groupby("hour")[target_col].mean().reindex(range(24))
    mean240_expected = df_sorted["hour"].map(mean240_by_hour)
    mean240_actual = df_sorted.get("mean240_hour")
    if mean240_actual is not None:
        mean240_mismatch = mean240_actual.notna() & (~np.isclose(mean240_actual, mean240_expected, rtol=1e-6, atol=1e-6))
        if mean240_mismatch.any():
            issues.append("mean240_hour not derived from training-only stats")

    mask_short = train_df["lead_time_hours"] < 24
    mean24_by_hour = train_df[mask_short].groupby("hour")[target_col].mean().reindex(range(24))
    mean24_expected = df_sorted["hour"].map(mean24_by_hour)
    mean24_actual = df_sorted.get("mean24_hour")
    if mean24_actual is not None:
        mean24_mismatch = mean24_actual.notna() & (~np.isclose(mean24_actual, mean24_expected, rtol=1e-6, atol=1e-6))
        if mean24_mismatch.any():
            issues.append("mean24_hour not derived from training-only stats")

    train_tmp = train_df.copy()
    train_tmp["lead_hr"] = train_tmp["lead_time_hours"].round().astype(int)
    spread_by_lead = train_tmp.groupby("lead_hr")[target_col].agg(["min", "max"])
    spread_by_lead["spread"] = spread_by_lead["max"] - spread_by_lead["min"]

    spread_expected = df_sorted["lead_time_hours"].round().astype(int).map(spread_by_lead["spread"])
    spread_actual = df_sorted.get("spread_hour")
    if spread_actual is not None:
        spread_mismatch = spread_actual.notna() & (~np.isclose(spread_actual, spread_expected, rtol=1e-6, atol=1e-6))
        if spread_mismatch.any():
            issues.append("spread_hour not derived from training-only stats")

    return issues


# In[15]:


# Ensure datetime types before feature engineering
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df["issue_date"] = pd.to_datetime(df["issue_date"], errors="coerce")

# Drop timezone info if present to avoid comparison issues
if getattr(df["timestamp"].dt, "tz", None) is not None:
    df["timestamp"] = df["timestamp"].dt.tz_localize(None)
if getattr(df["issue_date"].dt, "tz", None) is not None:
    df["issue_date"] = df["issue_date"].dt.tz_localize(None)


# In[17]:


# After the preprocessing step above
df_feats = add_time_series_features(df)

print("All columns in df_feats:")
print(df_feats.columns.tolist())

original_cols = ["timestamp", "values", "issue_date", "source"]
new_cols = [c for c in df_feats.columns if c not in original_cols]

print("New engineered columns:")
print(new_cols)

# -------------------------------------------------
# Split by issue_date to avoid look-ahead leakage
# -------------------------------------------------
issue_dates = sorted(df_feats["issue_date"].dropna().unique())
split_idx = int(len(issue_dates) * 0.8)

train_issue_dates = set(issue_dates[:split_idx])
test_issue_dates = set(issue_dates[split_idx:])

train_df = df_feats[df_feats["issue_date"].isin(train_issue_dates)].copy()
test_df = df_feats[df_feats["issue_date"].isin(test_issue_dates)].copy()

# Add diurnal stats using training data only
train_df = add_diurnal_stats_from_train(train_df, train_df)
test_df = add_diurnal_stats_from_train(train_df, test_df)

print("Split sizes:")
print("Train:", train_df.shape, " Test:", test_df.shape)
print("Train issue_date range:", train_df["issue_date"].min(), "->", train_df["issue_date"].max())
print("Test issue_date range:", test_df["issue_date"].min(), "->", test_df["issue_date"].max())

# Leakage audit
issues = leakage_audit(test_df, train_df)
if issues:
    print("Leakage audit issues:")
    for item in issues:
        print("-", item)
else:
    print("Leakage audit passed: no issues detected.")


# In[ ]:


# --- Diagnostics: confirm train/test created and non-empty ---
print("train_df exists:", "train_df" in globals())
print("test_df exists:", "test_df" in globals())
if "train_df" in globals():
    print("train_df shape:", train_df.shape)
    print("train_df values nunique:", train_df["values"].nunique())
if "test_df" in globals():
    print("test_df shape:", test_df.shape)


# In[16]:


import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

# -----------------------------------
# 1) Start from engineered train/test dfs
# -----------------------------------
df_imp_train = train_df.copy()
df_imp_test = test_df.copy()

# Encode categorical 'source' consistently
all_sources = pd.Series(pd.concat([df_imp_train["source"], df_imp_test["source"]])).dropna().unique()
cat_type = pd.api.types.CategoricalDtype(categories=sorted(all_sources))

df_imp_train["source"] = df_imp_train["source"].astype(cat_type).cat.codes
df_imp_test["source"] = df_imp_test["source"].astype(cat_type).cat.codes

# Exclude any datetime-like columns from features
datetime_cols = df_imp_train.select_dtypes(include=["datetime64"]).columns.tolist()

# -----------------------------------
# 2) Build X and y
# -----------------------------------
target_col = "values"

# Leakage-safe: remove any target-derived or datetime columns
features_to_exclude = ["lag1", "lag24", "lag240", 'values_lag1','values_lag2','values_lag3','values_lag6', 'values_lag12','values_diff1','values_diff24', 'rolling_mean_6', 'rolling_std_6','rolling_mean_12','rolling_std_12','spread_hour']
# features_to_exclude = df_imp_train.columns

feature_cols = [
    c for c in df_imp_train.columns
    if c != target_col
    and c not in datetime_cols
    and c not in features_to_exclude
]

print("Number of features:", len(feature_cols))
print("Feature columns:", feature_cols)

X_train = df_imp_train[feature_cols].copy()
y_train = df_imp_train[target_col].copy()

X_test = df_imp_test[feature_cols].copy()
y_test = df_imp_test[target_col].copy()

# Drop rows with NaNs due to lags/rolling
train_mask = X_train.notna().all(axis=1) & y_train.notna()
test_mask = X_test.notna().all(axis=1) & y_test.notna()

X_train = X_train[train_mask]
y_train = y_train[train_mask]

X_test = X_test[test_mask]
y_test = y_test[test_mask]

print("Final X_train shape:", X_train.shape)
print("Final X_test shape:", X_test.shape)

# normalize x_features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
X_test = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)

# -----------------------------------
# 3) Fit XGBoost model (train only)
# -----------------------------------
model = xgb.XGBRegressor(
    n_estimators=400,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(X_train, y_train)
print("Model fitted successfully.")

# Print model metrics


# -----------------------------------
# 4) Feature importance + test metrics
# -----------------------------------
importance = model.feature_importances_

imp_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": importance
}).sort_values("importance", ascending=False)

print("Top 10 features:", imp_df.head(10))

# Optional quick test check
if len(X_test) > 0:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print("Test MAE:", round(mae, 3))
    print("Test RMSE:", round(rmse, 3))
    print("Test R2:", round(r2, 4))

plt.figure(figsize=(12, 16))
plt.barh(imp_df["feature"].head(25), imp_df["importance"].head(25))
plt.gca().invert_yaxis()
plt.title("Updated Leakage-Safe Feature Importances")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.show()


# In[18]:


import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

# -----------------------------------
# 1) Start from engineered train/test dfs
# -----------------------------------
df_imp_train = train_df.copy()
df_imp_test = test_df.copy()

# Encode categorical 'source' consistently
all_sources = pd.Series(pd.concat([df_imp_train["source"], df_imp_test["source"]])).dropna().unique()
cat_type = pd.api.types.CategoricalDtype(categories=sorted(all_sources))

df_imp_train["source"] = df_imp_train["source"].astype(cat_type).cat.codes
df_imp_test["source"] = df_imp_test["source"].astype(cat_type).cat.codes

# Exclude any datetime-like columns from features
datetime_cols = df_imp_train.select_dtypes(include=["datetime64"]).columns.tolist()

# -----------------------------------
# 2) Build X and y
# -----------------------------------
target_col = "values"

# Remove EC00-EC06 and values_lag48
features_to_exclude = ["EC00-EC06", "values_lag48"]

feature_cols = [
    c for c in df_imp_train.columns
    if c != target_col
    and c not in datetime_cols
    and c not in features_to_exclude
]

print("Number of features:", len(feature_cols))
print("Feature columns:", feature_cols)

X_train = df_imp_train[feature_cols].copy()
y_train = df_imp_train[target_col].copy()

X_test = df_imp_test[feature_cols].copy()
y_test = df_imp_test[target_col].copy()

# Drop rows with NaNs due to lags/rolling
train_mask = X_train.notna().all(axis=1) & y_train.notna()
test_mask = X_test.notna().all(axis=1) & y_test.notna()

X_train = X_train[train_mask]
y_train = y_train[train_mask]

X_test = X_test[test_mask]
y_test = y_test[test_mask]

print("Final X_train shape:", X_train.shape)
print("Final X_test shape:", X_test.shape)

# -----------------------------------
# 3) Fit XGBoost model (train only)
# -----------------------------------
model = xgb.XGBRegressor(
    n_estimators=400,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(X_train, y_train)
print("Model fitted successfully.")

# -----------------------------------
# 4) Feature importance + test metrics
# -----------------------------------
importance = model.feature_importances_

imp_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": importance
}).sort_values("importance", ascending=False)

print("Top 10 features:", imp_df.head(17))

# Optional quick test check
if len(X_test) > 0:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print("Test MAE:", round(mae, 3))
    print("Test RMSE:", round(rmse, 3))
    print("Test R2:", round(r2, 4))

plt.figure(figsize=(12, 16))
plt.barh(imp_df["feature"].head(25), imp_df["importance"].head(25))
plt.gca().invert_yaxis()
plt.title("17 Updated Features Importances)")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.show()


# In[19]:


plt.figure(figsize=(12, 16))
plt.barh(imp_df["feature"], imp_df["importance"])
plt.gca().invert_yaxis()
plt.xscale("log")   # <<<<<< ADD THIS
plt.xlabel("Importance (log scale)")
plt.title("Feature Importance (Log-scaled X-axis)")
plt.tight_layout()
plt.show()


# In[66]:


try:
    import seaborn as sns
except ModuleNotFoundError:
    sns = None
    print("seaborn not installed; skipping seaborn plot.")

import matplotlib.pyplot as plt

if sns is not None:
    # Sort importances
    imp_sorted = imp_df.sort_values("importance", ascending=True)

    plt.figure(figsize=(12, 14))
    sns.set_style("whitegrid")

    ax = sns.barplot(
        data=imp_sorted,
        x="importance",
        y="feature",
        palette="viridis"
    )

    # Add numeric values on bars
    for i, v in enumerate(imp_sorted["importance"]):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)

    plt.title("XGBoost Feature Importances (Seaborn Style)", fontsize=16)
    plt.xlabel("Importance Score", fontsize=14)
    plt.ylabel("")
    plt.tight_layout()
    plt.show()


# In[ ]:


# === PART 5: Feature ablation test (configs provided) ===

import xgboost as xgb

ablation_configs = {
    # --- Leakage-free baselines ---
    "A_time_only": [
        "hour", "dow", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "lead_time_hours", "lead_time_sin", "lead_time_cos",
    ],
    "B_time_plus_source": [
        "source", "is_EC00",
        "hour", "dow", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "lead_time_hours", "lead_time_sin", "lead_time_cos",
    ],
    "C_time_plus_diurnal_stats": [
        "hour", "dow", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "lead_time_hours", "lead_time_sin", "lead_time_cos",
        "mean240_hour", "mean24_hour", "spread_hour",
    ],
    "D_time_source_diurnal": [
        "source", "is_EC00",
        "hour", "dow", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "lead_time_hours", "lead_time_sin", "lead_time_cos",
        "mean240_hour", "mean24_hour", "spread_hour",
    ],

    # --- Leaky groups (for comparison only) ---
    "E_leaky_simple_lags": [
        "lag1", "lag24", "lag240",
    ],
    "F_leaky_group_lags": [
        "values_lag1", "values_lag2", "values_lag3", "values_lag6",
        "values_lag12", "values_lag24",
    ],
    "G_leaky_diff_rolling": [
        "values_diff1", "values_diff24",
        "rolling_mean_6", "rolling_std_6", "rolling_mean_12", "rolling_std_12",
    ],

    # --- Full sets ---
    "H_all_leakage_free": [
        "source", "is_EC00",
        "hour", "dow", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "lead_time_hours", "lead_time_sin", "lead_time_cos",
        "mean240_hour", "mean24_hour", "spread_hour",
    ],
    "I_all_features_leaky": [
        "source", "is_EC00",
        "hour", "dow", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "lead_time_hours", "lead_time_sin", "lead_time_cos",
        "lag1", "lag24", "lag240",
        "values_lag1", "values_lag2", "values_lag3", "values_lag6",
        "values_lag12", "values_lag24",
        "values_diff1", "values_diff24",
        "rolling_mean_6", "rolling_std_6", "rolling_mean_12", "rolling_std_12",
        "mean240_hour", "mean24_hour", "spread_hour",
    ],
}


def run_feature_ablation(train_df, test_df, target_col="values"):
    rows = []

    for name, cols in ablation_configs.items():
        missing = [c for c in cols if c not in train_df.columns or c not in test_df.columns]
        if missing:
            print(f"[SKIP] {name}: missing columns {missing}")
            continue

        X_train = train_df[cols].copy()
        y_train = train_df[target_col].copy()
        X_test = test_df[cols].copy()
        y_test = test_df[target_col].copy()

        # Encode object 'source' consistently across train/test for XGBoost
        if "source" in X_train.columns:
            if X_train["source"].dtype == "object" or X_test["source"].dtype == "object":
                all_sources = pd.Series(
                    pd.concat([X_train["source"], X_test["source"]])
                ).dropna().unique()
                cat_type = pd.api.types.CategoricalDtype(categories=sorted(all_sources))
                X_train["source"] = X_train["source"].astype(cat_type).cat.codes
                X_test["source"] = X_test["source"].astype(cat_type).cat.codes

        train_mask = X_train.notna().all(axis=1) & y_train.notna()
        test_mask = X_test.notna().all(axis=1) & y_test.notna()

        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        X_test = X_test[test_mask]
        y_test = y_test[test_mask]

        if len(X_train) == 0 or len(X_test) == 0:
            print(f"[SKIP] {name}: empty train/test after NaN filter")
            continue

        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        rows.append(
            {
                "config": name,
                "features": cols,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            }
        )

    if not rows:
        print("No ablation results to report.")
        return pd.DataFrame()

    results = pd.DataFrame(rows).sort_values("rmse")
    return results


ablation_results = run_feature_ablation(train_df, test_df)
if not ablation_results.empty:
    print("\n=== Feature Ablation Results ===")
    print(ablation_results[["config", "n_train", "n_test", "mae", "rmse", "r2", "features"]])

    ablation_csv_path = "feature_ablation_results.csv"
    ablation_results.to_csv(ablation_csv_path, index=False)
    print(f"Saved ablation results to {ablation_csv_path}")

    plt.figure(figsize=(8, 4))
    plt.bar(ablation_results["config"], ablation_results["rmse"])
    plt.title("Feature Ablation: RMSE by Config")
    plt.ylabel("RMSE")
    plt.xlabel("Config")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.show()


