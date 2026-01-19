# -*- coding: utf-8 -*-
# Auto-converted from UPDATED ROLLING EVAL - NHITS + Climatology + SeasonalNaive.ipynb

# %% [markdown]
# # UPDATED ROLLING EVAL: NHITS + Climatology(mean24) + SeasonalNaive(lag24)
# 
# This notebook contains the extracted rolling evaluation block from `NHITS vs Baselines.ipynb`.

# %%
# ============================================================
# SETUP (from NHITS vs Baselines.ipynb)
# - loads EC00 + EC06 parquet folders
# - builds train/val/test splits
# - trains NHITS
# - prepares t_test + history for rolling eval
# ============================================================

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS

warnings.filterwarnings("ignore", category=FutureWarning)

# ---- update these paths if needed ----
PATH_06Z = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet")
PATH_00Z = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec00")

FREQ = "H"
INPUT_SIZE_H = 336
H = 24

def _pick_time_and_value_cols(cols):
    lower = {c.lower(): c for c in cols}
    if "timestamp" in lower and "value" in lower:
        return lower["timestamp"], lower["value"]
    if "valid_time" in lower and "value" in lower:
        return lower["valid_time"], lower["value"]
    if "timestamp" in lower and "values" in lower:
        return lower["timestamp"], lower["values"]
    raise ValueError(f"No time/value pair in {list(cols)}")

def _standardize_to_panel(df, label):
    tcol, vcol = _pick_time_and_value_cols(df.columns)
    out = pd.DataFrame({
        "ds": pd.to_datetime(df[tcol], errors="coerce"),
        "y": pd.to_numeric(df[vcol], errors="coerce"),
    })
    out["unique_id"] = label
    out = out.dropna(subset=["ds", "y"]).sort_values("ds").reset_index(drop=True)
    return out[["unique_id", "ds", "y"]]

def _load_folder(folder, label):
    parts = []
    for p in sorted(folder.glob("*.parquet")):
        try:
            parts.append(_standardize_to_panel(pd.read_parquet(p), label))
            print(f"Loaded {label}: {p.name}")
        except Exception as e:
            print(f"[SKIP] {label} {p.name}: {e}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["unique_id", "ds", "y"])

# ---- load and build panel ----
d06 = _load_folder(PATH_06Z, "EC06")
d00 = _load_folder(PATH_00Z, "EC00")

panel = (pd.concat([d00, d06], ignore_index=True)
           .sort_values(["unique_id", "ds"])
           .drop_duplicates(["unique_id", "ds"], keep="last")
           .reset_index(drop=True))

# ---- chronological split ----
ds_sorted = panel["ds"].sort_values().unique()
cut1 = ds_sorted[int(len(ds_sorted) * 0.70)]
cut2 = ds_sorted[int(len(ds_sorted) * 0.85)]

train = panel[panel["ds"] <= cut1].copy()
val = panel[(panel["ds"] > cut1) & (panel["ds"] <= cut2)].copy()
test = panel[panel["ds"] > cut2].copy()

def _sanitize_panel(df):
    d = df.copy()
    d["ds"] = pd.to_datetime(d["ds"], errors="coerce")
    if getattr(d["ds"].dt, "tz", None) is not None:
        d["ds"] = d["ds"].dt.tz_localize(None)
    d["y"] = pd.to_numeric(d["y"], errors="coerce")
    d = (d.dropna(subset=["unique_id", "ds", "y"])
           .astype({"ds": "datetime64[ns]"})
           .sort_values(["unique_id", "ds"])
           .drop_duplicates(["unique_id", "ds"], keep="last")
           .reset_index(drop=True))
    return d

t_train = _sanitize_panel(train)
t_val = _sanitize_panel(val)
t_test = _sanitize_panel(test)

train_val = pd.concat([t_train, t_val], ignore_index=True)
val_size = val.groupby("unique_id")["ds"].nunique().min()

model = NHITS(
    h=H,
    input_size=INPUT_SIZE_H,
    stack_types=["identity"] * 3,
    n_blocks=[1] * 3,
    mlp_units=[[256, 256]] * 3,
    n_pool_kernel_size=[2] * 3,
    n_freq_downsample=[1] * 3,
    pooling_mode="MaxPool1d",
    interpolation_mode="linear",
    max_steps=1600,
    early_stop_patience_steps=20,
    learning_rate=1e-3,
    scaler_type="robust",
    batch_size=256,
    valid_batch_size=256,
    windows_batch_size=1024,
    inference_windows_batch_size=1024,
    random_seed=42,
)

nf = NeuralForecast(models=[model], freq=FREQ)
nf.fit(train_val, val_size=int(val_size))

history = (pd.concat([t_train, t_val], ignore_index=True)
             .sort_values(["unique_id", "ds"])
             .drop_duplicates(["unique_id", "ds"], keep="last")
             .reset_index(drop=True))

# %%
# ============================================================
# UPDATED ROLLING EVAL: NHITS + Climatology(mean24) + SeasonalNaive(lag24)
# - fixes slow seasonal baseline (vectorized merge, no Python loop)
# - defines test_times if missing
# - keeps local-clock (tz-naive) ds consistency
# - prints coverage + NaN counts + heads
# ============================================================

# if you don't already have test_times:
test_times = sorted(t_test["ds"].unique())

pred_clim_blocks  = []
pred_seas_blocks  = []

i = 0
while i < len(test_times):
    block_end   = min(i + H, len(test_times))
    block_times = test_times[i:block_end]
    block_set   = set(block_times)

    # ---- NHITS (or just forecast grid) per block
    fcst_full = (nf.predict(df=history, h=H)
               .rename(columns={"NHITS": "yhat_nhits"})
               .sort_values(["unique_id","ds"])
               .reset_index(drop=True))

    # ---------------------------------------------
    # B) Climatology baseline: mean of last 24 hours
    # ---------------------------------------------
    # hist_last24 = (history.sort_values(["unique_id","ds"])
    #                      .groupby("unique_id", sort=False)
    #                      .tail(24))
    # mean24 = hist_last24.groupby("unique_id")["y"].mean()

    # fcst_clim = fcst_full[["unique_id","ds"]].copy()
    # fcst_clim["yhat_clim_mean24"] = fcst_clim["unique_id"].map(mean24).astype(float)
    # fcst_clim = fcst_clim.loc[fcst_clim["ds"].isin(block_set), ["unique_id","ds","yhat_clim_mean24"]].copy()
    # pred_clim_blocks.append(fcst_clim)

    # ------------------------------------------------------
    # C) Seasonal Naive baseline (lag-24): yhat(ds)=y(ds-24h)
    #     Vectorized merge (fast), handles missing via NaN
    # ------------------------------------------------------
    fcst_seas = fcst_full[["unique_id","ds"]].copy()
    fcst_seas["ds_lag24"] = fcst_seas["ds"] - pd.Timedelta(hours=24)

    hist_lag = history[["unique_id","ds","y"]].rename(columns={"ds":"ds_lag24", "y":"y_lag24"})
    fcst_seas = fcst_seas.merge(hist_lag, on=["unique_id","ds_lag24"], how="left")
    fcst_seas["yhat_seasonal24"] = fcst_seas["y_lag24"]

    fcst_seas = fcst_seas.loc[fcst_seas["ds"].isin(block_set), ["unique_id","ds","yhat_seasonal24"]].copy()
    pred_seas_blocks.append(fcst_seas)

    # -----------------------------
    # D) Advance history with truth
    # -----------------------------
    hist_add = t_test.loc[t_test["ds"].isin(block_set), ["unique_id","ds","y"]]
    history = (pd.concat([history, hist_add], ignore_index=True)
                 .sort_values(["unique_id","ds"])
                 .drop_duplicates(["unique_id","ds"], keep="last")
                 .reset_index(drop=True))

    i = block_end

# -----------------------------
# Concatenate all blocks
# -----------------------------

# # pred_clim  = (pd.concat(pred_clim_blocks, ignore_index=True)
#                 .sort_values(["unique_id","ds"])
#                 .reset_index(drop=True))

pred_seas  = (pd.concat(pred_seas_blocks, ignore_index=True)
                .sort_values(["unique_id","ds"])
                .reset_index(drop=True))

# -----------------------------
# Quick diagnostics
# -----------------------------
# print("| CLIM", len(pred_clim), "| SEAS", len(pred_seas))
print("Seasonal NaNs:", int(pred_seas["yhat_seasonal24"].isna().sum()))

# print("\nCLIM head:\n", pred_clim.head())
print("\nSEAS head:\n", pred_seas.head())

