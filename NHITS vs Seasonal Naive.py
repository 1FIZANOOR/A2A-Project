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
PATH_06Z = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\Updated historical data and code\wetransfer_hist_00_06_00ens_06ens-rar_2025-12-23_1114\hist_00_06_00ens_06ens\volue_residual_load_ec06_forecast_DE.parquet")
PATH_00Z = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\Updated historical data and code\wetransfer_hist_00_06_00ens_06ens-rar_2025-12-23_1114\hist_00_06_00ens_06ens\volue_residual_load_ec00ens_forecast_DE.parquet")
# EC00 Ensemble forecasts 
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
pred_nhits_blocks = []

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
    fcst_nhits = fcst_full.loc[
        fcst_full["ds"].isin(block_set), ["unique_id", "ds", "yhat_nhits"]
    ].copy()
    pred_nhits_blocks.append(fcst_nhits)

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

pred_nhits = (pd.concat(pred_nhits_blocks, ignore_index=True)
                .sort_values(["unique_id","ds"])
                .reset_index(drop=True))

# -----------------------------
# Quick diagnostics
# -----------------------------
# print("| CLIM", len(pred_clim), "| SEAS", len(pred_seas))
print("Seasonal NaNs:", int(pred_seas["yhat_seasonal24"].isna().sum()))

# print("\nCLIM head:\n", pred_clim.head())
print("\nSEAS head:\n", pred_seas.head())

# -----------------------------
# Metrics: NHITS vs SeasonalNaive
# -----------------------------
def _smape(a, f):
    a = np.asarray(a, dtype=float)
    f = np.asarray(f, dtype=float)
    denom = (np.abs(a) + np.abs(f)) / 2.0
    mask = denom != 0
    out = np.zeros_like(a, dtype=float)
    out[mask] = np.abs(f[mask] - a[mask]) / denom[mask]
    return 100 * np.mean(out)

def _metrics_table(df, pred_col):
    rows = []
    for uid, g in df.groupby("unique_id"):
        y = g["y"].to_numpy()
        yhat = g[pred_col].to_numpy()
        mae = float(np.mean(np.abs(y - yhat)))
        rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
        smape = float(_smape(y, yhat))
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else np.nan
        rows.append({
            "unique_id": uid,
            "n": len(g),
            "MAE": mae,
            "RMSE": rmse,
            "sMAPE_%": smape,
            "R2": r2,
        })
    # overall
    y_all = df["y"].to_numpy()
    yhat_all = df[pred_col].to_numpy()
    mae = float(np.mean(np.abs(y_all - yhat_all)))
    rmse = float(np.sqrt(np.mean((y_all - yhat_all) ** 2)))
    smape = float(_smape(y_all, yhat_all))
    ss_res = float(np.sum((y_all - yhat_all) ** 2))
    ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else np.nan
    rows.append({
        "unique_id": "OVERALL",
        "n": len(df),
        "MAE": mae,
        "RMSE": rmse,
        "sMAPE_%": smape,
        "R2": r2,
    })
    return pd.DataFrame(rows)

truth = t_test[["unique_id", "ds", "y"]].copy()
join_nhits = truth.merge(pred_nhits, on=["unique_id", "ds"], how="inner")
join_seas = truth.merge(pred_seas, on=["unique_id", "ds"], how="inner")

# Drop missing seasonal forecasts and align NHITS to the same timestamps
join_seas = join_seas.dropna(subset=["yhat_seasonal24"])
join_nhits = join_nhits.merge(
    join_seas[["unique_id", "ds"]],
    on=["unique_id", "ds"],
    how="inner",
)

print("\nCoverage check:")
print("  test rows :", len(truth))
print("  NHITS rows:", len(join_nhits))
print("  SEAS rows :", len(join_seas))

m_nhits = _metrics_table(join_nhits, "yhat_nhits").add_suffix("_NHITS")
m_nhits = m_nhits.rename(columns={"unique_id_NHITS": "unique_id"})
m_seas = _metrics_table(join_seas, "yhat_seasonal24").add_suffix("_SEAS")
m_seas = m_seas.rename(columns={"unique_id_SEAS": "unique_id"})

cmp = (m_nhits.merge(m_seas, on="unique_id", how="outer")
             .sort_values("unique_id", key=lambda s: s.replace({"OVERALL": "ZZZ"})))

cmp["MAE_impr_%"] = 100 * (cmp["MAE_SEAS"] - cmp["MAE_NHITS"]) / cmp["MAE_SEAS"]
cmp["RMSE_impr_%"] = 100 * (cmp["RMSE_SEAS"] - cmp["RMSE_NHITS"]) / cmp["RMSE_SEAS"]
cmp["sMAPE_impr_%"] = 100 * (cmp["sMAPE_%_SEAS"] - cmp["sMAPE_%_NHITS"]) / cmp["sMAPE_%_SEAS"]

print("\n=== NHITS vs SeasonalNaive ===")
print(cmp)

# -----------------------------
# Plots: NHITS vs SeasonalNaive
# -----------------------------
import matplotlib.pyplot as plt

plot_df = (join_nhits.merge(
    join_seas[["unique_id", "ds", "yhat_seasonal24"]],
    on=["unique_id", "ds"],
    how="inner",
).sort_values(["unique_id", "ds"]).reset_index(drop=True))

DAYS = 7 * 24
for uid, g in plot_df.groupby("unique_id"):
    g = g.sort_values("ds")
    t0 = g["ds"].min()
    t1 = t0 + pd.Timedelta(hours=DAYS)
    chunk = g[(g["ds"] >= t0) & (g["ds"] < t1)]

    plt.figure(figsize=(11, 3.6))
    plt.plot(chunk["ds"], chunk["y"], label="actual")
    plt.plot(chunk["ds"], chunk["yhat_nhits"], linestyle="--", label="NHITS")
    plt.plot(chunk["ds"], chunk["yhat_seasonal24"], linestyle=":", label="SeasonalNaive (lag24)")
    plt.title(f"NHITS vs SeasonalNaive — first {DAYS//24} days ({uid})")
    plt.xlabel("Time")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    plt.show()

for uid, g in plot_df.groupby("unique_id"):
    g = g.sort_values("ds")
    plt.figure(figsize=(11, 3.6))
    plt.plot(g["ds"], g["y"], label="actual")
    plt.plot(g["ds"], g["yhat_nhits"], linestyle="--", label="NHITS")
    plt.plot(g["ds"], g["yhat_seasonal24"], linestyle=":", label="SeasonalNaive (lag24)")
    plt.title(f"NHITS vs SeasonalNaive — full test ({uid})")
    plt.xlabel("Time")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    plt.show()
