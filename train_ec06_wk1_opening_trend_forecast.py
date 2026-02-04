#!/usr/bin/env python
# coding: utf-8

"""Train WK+1 opening-trend models from supervised parquet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from joblib import dump
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from a2a_eval import regression_metrics


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "datasets" / "wk1_opening_trend_supervised.parquet"
DEFAULT_OUT_DIR = BASE_DIR / "artifacts" / "run_wk1_trend_003"

CLI_DEFAULTS = {
    "dataset_parquet": DEFAULT_DATASET,
    "out_dir": DEFAULT_OUT_DIR,
    "model": "both",
    "seed": 42,
    "train_end": None,
    "val_end": None,
    "val_days": 90,
    "test_days": 90,
    "add_time_features": True,
    "use_x_trend_prev": True,
    "check_target_shift": True,
    "predict_asof_day": None,
    "sign_eps": 0.0,
    "make_plots": True,
    "figures_dir": None,
}

# Set to True to use DEBUG_DEFAULTS when running without CLI args (e.g., VS Code debug)
USE_DEBUG_DEFAULTS = True
DEBUG_DEFAULTS = {
    **CLI_DEFAULTS,
}

REQUIRED_COLUMNS = [
    "asof_day",
    "target_day",
    "prod",
    "delivery_week_start",
    "y_trend",
]


def _safe_plotly_import():
    try:
        import plotly.graph_objects as go
    except Exception as exc:  # pragma: no cover
        raise ImportError("plotly is required for --make-plots") from exc
    return go


def _safe_xgb_import():
    try:
        from xgboost import XGBRegressor
    except Exception as exc:  # pragma: no cover
        raise ImportError("xgboost is required for --model xgb/both") from exc
    return XGBRegressor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WK+1 opening-trend forecast models.")
    parser.add_argument("--dataset-parquet", type=Path, default=CLI_DEFAULTS["dataset_parquet"])
    parser.add_argument("--out-dir", type=Path, default=CLI_DEFAULTS["out_dir"])
    parser.add_argument("--model", choices=["ridge", "xgb", "both"], default=CLI_DEFAULTS["model"])
    parser.add_argument("--seed", type=int, default=CLI_DEFAULTS["seed"])
    parser.add_argument("--train-end", default=CLI_DEFAULTS["train_end"], help="Train end date (YYYY-MM-DD).")
    parser.add_argument("--val-end", default=CLI_DEFAULTS["val_end"], help="Validation end date (YYYY-MM-DD).")
    parser.add_argument("--val-days", type=int, default=CLI_DEFAULTS["val_days"])
    parser.add_argument("--test-days", type=int, default=CLI_DEFAULTS["test_days"])
    parser.add_argument(
        "--add-time-features",
        action="store_true",
        default=CLI_DEFAULTS["add_time_features"],
        help="Use safe calendar features (target_dow, target_month, days_to_delivery).",
    )
    parser.add_argument(
        "--use-x-trend-prev",
        dest="use_x_trend_prev",
        action="store_true",
        default=CLI_DEFAULTS["use_x_trend_prev"],
        help="Include x_trend_prev as a feature and persistence baseline (default).",
    )
    parser.add_argument(
        "--no-use-x-trend-prev",
        dest="use_x_trend_prev",
        action="store_false",
        help="Disable using x_trend_prev.",
    )
    parser.add_argument(
        "--check-target-shift",
        action="store_true",
        default=CLI_DEFAULTS["check_target_shift"],
        help="Validate target_day == asof_day + 1 before training.",
    )
    parser.add_argument(
        "--predict-asof-day",
        default=CLI_DEFAULTS["predict_asof_day"],
        help="Generate inference outputs for a specific asof_day (YYYY-MM-DD).",
    )
    parser.add_argument("--sign-eps", type=float, default=CLI_DEFAULTS["sign_eps"], help="Epsilon for sign hit rate.")
    parser.add_argument(
        "--make-plots",
        dest="make_plots",
        action="store_true",
        default=CLI_DEFAULTS["make_plots"],
        help="Generate Plotly HTML plots under figures/ (default).",
    )
    parser.add_argument(
        "--no-make-plots",
        dest="make_plots",
        action="store_false",
        help="Disable Plotly figure generation.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=CLI_DEFAULTS["figures_dir"],
        help="Output directory for HTML figures (defaults to out_dir/figures).",
    )
    return parser.parse_args()


def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["asof_day"] = pd.to_datetime(out["asof_day"], errors="coerce").dt.normalize()
    out["target_day"] = pd.to_datetime(out["target_day"], errors="coerce").dt.normalize()
    out["delivery_week_start"] = pd.to_datetime(out["delivery_week_start"], errors="coerce").dt.normalize()
    if "delivery_week_end" in out.columns:
        out["delivery_week_end"] = pd.to_datetime(out["delivery_week_end"], errors="coerce").dt.normalize()
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "target_dow" not in out.columns:
        out["target_dow"] = out["target_day"].dt.dayofweek.astype("Int64")
    if "target_month" not in out.columns:
        out["target_month"] = out["target_day"].dt.month.astype("Int64")
    if "days_to_delivery" not in out.columns:
        out["days_to_delivery"] = (out["delivery_week_start"] - out["target_day"]).dt.days.astype("Int64")
    return out


def check_target_shift(df: pd.DataFrame) -> None:
    shifted = df.dropna(subset=["asof_day", "target_day"]).copy()
    if shifted.empty:
        return
    expected = shifted["asof_day"] + pd.Timedelta(days=1)
    mismatch = shifted["target_day"] != expected
    if mismatch.any():
        bad = int(mismatch.sum())
        raise ValueError(
            f"Found {bad} rows where target_day != asof_day + 1. "
            "Disable with --check-target-shift False only if you are sure."
        )


def split_by_target_day(
    df: pd.DataFrame,
    *,
    train_end: Optional[str],
    val_end: Optional[str],
    val_days: int,
    test_days: int,
) -> Dict[str, List[pd.Timestamp]]:
    days = sorted(df["target_day"].dropna().unique())
    if len(days) == 0:
        raise ValueError("No target_day values found after normalization.")

    if train_end or val_end:
        if not (train_end and val_end):
            raise ValueError("Both --train-end and --val-end are required when using explicit cutoffs.")
        train_end_ts = pd.Timestamp(train_end).normalize()
        val_end_ts = pd.Timestamp(val_end).normalize()

        train_days = [d for d in days if d <= train_end_ts]
        val_days_list = [d for d in days if train_end_ts < d <= val_end_ts]
        test_days_list = [d for d in days if d > val_end_ts]
    else:
        if val_days <= 0 or test_days <= 0:
            raise ValueError("--val-days and --test-days must be > 0 when using rolling splits.")
        if len(days) <= (val_days + test_days):
            raise ValueError("Not enough days for requested val/test windows.")
        test_days_list = days[-test_days:]
        val_days_list = days[-(test_days + val_days) : -test_days]
        train_days = days[: -(test_days + val_days)]

    return {
        "train_days": train_days,
        "val_days": val_days_list,
        "test_days": test_days_list,
    }


def _sign(values: pd.Series, eps: float) -> np.ndarray:
    arr = pd.to_numeric(values, errors="coerce").astype(float).to_numpy()
    return np.where(np.abs(arr) <= eps, 0, np.where(arr > 0, 1, -1))


def sign_hit_rate(y_true: pd.Series, y_pred: pd.Series, eps: float) -> float:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return float("nan")
    s_true = _sign(y_true[mask], eps)
    s_pred = _sign(y_pred[mask], eps)
    return float(np.mean(s_true == s_pred))


def pearson_r(y_true: pd.Series, y_pred: pd.Series) -> float:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() < 2:
        return float("nan")
    a = y_true[mask].astype(float)
    b = y_pred[mask].astype(float)
    return float(a.corr(b))


def fit_spread_lin(train_df: pd.DataFrame) -> Tuple[float, float]:
    mask = train_df["y_trend"].notna() & train_df["spread_wk_mean"].notna()
    if mask.sum() < 5:
        return float("nan"), float("nan")
    x = train_df.loc[mask, "spread_wk_mean"].astype(float).to_numpy()
    y = train_df.loc[mask, "y_trend"].astype(float).to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha = float(beta[0])
    slope = float(beta[1])
    return alpha, slope


def add_baselines(df: pd.DataFrame, *, alpha: float, beta: float, use_x_trend_prev: bool) -> pd.DataFrame:
    out = df.copy()
    out["y_hat_zero"] = 0.0
    if use_x_trend_prev and "x_trend_prev" in out.columns:
        out["y_hat_persistence"] = out["x_trend_prev"].astype(float)
    else:
        out["y_hat_persistence"] = np.nan
    if np.isfinite(alpha) and np.isfinite(beta):
        out["y_hat_spread_lin"] = alpha + beta * out["spread_wk_mean"].astype(float)
    else:
        out["y_hat_spread_lin"] = np.nan
    return out


def build_feature_list(*, add_time_features: bool, use_x_trend_prev: bool, df_cols: Iterable[str]) -> List[str]:
    base = [
        "ec00_wk_mean",
        "ec00_wk_min",
        "ec00_wk_max",
        "ec00_wk_std",
        "ec06_wk_mean",
        "ec06_wk_min",
        "ec06_wk_max",
        "ec06_wk_std",
        "spread_wk_mean",
        "spread_wk_std",
    ]
    feats = [c for c in base if c in set(df_cols)]
    if use_x_trend_prev and "x_trend_prev" in set(df_cols):
        feats.append("x_trend_prev")
    if add_time_features:
        for c in ["target_dow", "target_month", "days_to_delivery"]:
            if c in set(df_cols):
                feats.append(c)
    return feats


def train_ridge(X: np.ndarray, y: np.ndarray, seed: int) -> Ridge:
    model = Ridge(alpha=1.0, random_state=seed)
    model.fit(X, y)
    return model


def train_xgb(X: np.ndarray, y: np.ndarray, seed: int):
    XGBRegressor = _safe_xgb_import()
    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        objective="reg:squarederror",
    )
    model.fit(X, y)
    return model


def _predict_into(df: pd.DataFrame, *, col: str, pred: np.ndarray, mask: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out[col] = np.nan
    out.loc[mask, col] = pred
    return out


def eval_models(df: pd.DataFrame, split_name: str, pred_cols: List[str], *, sign_eps: float) -> List[Dict]:
    rows: List[Dict] = []
    for col in pred_cols:
        metrics = regression_metrics(df["y_trend"], df[col])
        rows.append(
            {
                "split": split_name,
                "model": col,
                **metrics,
                "sign_hit": sign_hit_rate(df["y_trend"], df[col], eps=sign_eps),
                "pearson_r": pearson_r(df["y_trend"], df[col]),
            }
        )
    return rows


def _plot_timeseries(go, df: pd.DataFrame, title: str, cols: List[str]) -> "go.Figure":
    fig = go.Figure()
    dfp = df.sort_values("target_day")
    fig.add_trace(go.Scatter(x=dfp["target_day"], y=dfp["y_trend"], mode="lines", name="y_trend"))
    for c in cols:
        if c not in dfp.columns:
            continue
        fig.add_trace(go.Scatter(x=dfp["target_day"], y=dfp[c], mode="lines", name=c))
    fig.update_layout(title=title, xaxis_title="target_day", yaxis_title="trend", hovermode="x unified")
    return fig


def _plot_scatter(go, df: pd.DataFrame, title: str, cols: List[str]) -> "go.Figure":
    fig = go.Figure()
    for c in cols:
        if c not in df.columns:
            continue
        mask = df["y_trend"].notna() & df[c].notna()
        if mask.sum() == 0:
            continue
        fig.add_trace(go.Scatter(x=df.loc[mask, "y_trend"], y=df.loc[mask, c], mode="markers", name=c, opacity=0.6))
    fig.update_layout(title=title, xaxis_title="y_trend", yaxis_title="y_hat", hovermode="closest")
    return fig


def main() -> None:
    args = parse_args()
    if USE_DEBUG_DEFAULTS and len(sys.argv) == 1:
        args = argparse.Namespace(**DEBUG_DEFAULTS)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.figures_dir or (args.out_dir / "figures")

    df = pd.read_parquet(args.dataset_parquet)
    validate_columns(df)
    df = normalize_dates(df)
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    df = df.sort_values(["target_day"]).reset_index(drop=True)

    if args.check_target_shift:
        check_target_shift(df)

    if args.add_time_features:
        df = add_time_features(df)

    if args.use_x_trend_prev and "x_trend_prev" not in df.columns:
        print("[wk1_trend] WARNING: x_trend_prev not in dataset; disabling --use-x-trend-prev")
        args.use_x_trend_prev = False

    split_days = split_by_target_day(
        df,
        train_end=args.train_end,
        val_end=args.val_end,
        val_days=args.val_days,
        test_days=args.test_days,
    )

    train_df = df[df["target_day"].isin(split_days["train_days"])].copy()
    val_df = df[df["target_day"].isin(split_days["val_days"])].copy()
    test_df = df[df["target_day"].isin(split_days["test_days"])].copy()

    alpha, beta = fit_spread_lin(train_df)
    train_df = add_baselines(train_df, alpha=alpha, beta=beta, use_x_trend_prev=args.use_x_trend_prev)
    val_df = add_baselines(val_df, alpha=alpha, beta=beta, use_x_trend_prev=args.use_x_trend_prev)
    test_df = add_baselines(test_df, alpha=alpha, beta=beta, use_x_trend_prev=args.use_x_trend_prev)

    feature_cols = build_feature_list(
        add_time_features=args.add_time_features,
        use_x_trend_prev=args.use_x_trend_prev,
        df_cols=df.columns,
    )
    if not feature_cols:
        raise ValueError("No usable feature columns found in dataset.")

    pred_cols = ["y_hat_zero", "y_hat_persistence", "y_hat_spread_lin"]

    ridge = None
    scaler = None
    xgb_model = None

    def _prep_xy(split_df: pd.DataFrame) -> Tuple[pd.Series, np.ndarray, pd.Series]:
        mask = split_df["y_trend"].notna()
        for c in feature_cols:
            mask = mask & split_df[c].notna()
        X = split_df.loc[mask, feature_cols].astype(float).to_numpy()
        y = split_df.loc[mask, "y_trend"].astype(float)
        return mask, X, y

    train_mask, X_train, y_train = _prep_xy(train_df)
    val_mask, X_val, _ = _prep_xy(val_df)
    test_mask, X_test, _ = _prep_xy(test_df)

    if args.model in {"ridge", "both"}:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        ridge = train_ridge(X_train_scaled, y_train.to_numpy(), seed=args.seed)
        train_df = _predict_into(train_df, col="y_hat_ridge", pred=ridge.predict(X_train_scaled), mask=train_mask)
        val_df = _predict_into(val_df, col="y_hat_ridge", pred=ridge.predict(X_val_scaled), mask=val_mask)
        test_df = _predict_into(test_df, col="y_hat_ridge", pred=ridge.predict(X_test_scaled), mask=test_mask)
        pred_cols.append("y_hat_ridge")
        dump(ridge, args.out_dir / "ridge.joblib")
        dump(scaler, args.out_dir / "scaler.joblib")

    if args.model in {"xgb", "both"}:
        xgb_model = train_xgb(X_train, y_train.to_numpy(), seed=args.seed)
        train_df = _predict_into(train_df, col="y_hat_xgb", pred=xgb_model.predict(X_train), mask=train_mask)
        val_df = _predict_into(val_df, col="y_hat_xgb", pred=xgb_model.predict(X_val), mask=val_mask)
        test_df = _predict_into(test_df, col="y_hat_xgb", pred=xgb_model.predict(X_test), mask=test_mask)
        pred_cols.append("y_hat_xgb")
        dump(xgb_model, args.out_dir / "xgb.joblib")

    metrics_rows: List[Dict] = []
    metrics_rows.extend(eval_models(train_df, "train", pred_cols, sign_eps=args.sign_eps))
    metrics_rows.extend(eval_models(val_df, "val", pred_cols, sign_eps=args.sign_eps))
    metrics_rows.extend(eval_models(test_df, "test", pred_cols, sign_eps=args.sign_eps))
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(args.out_dir / "metrics.csv", index=False)

    pred_out_base = ["asof_day", "target_day", "prod", "delivery_week_start", "y_trend"]
    if "x_trend_prev" in df.columns:
        pred_out_base.append("x_trend_prev")
    pred_out_cols = pred_out_base + pred_cols

    val_df[pred_out_cols].to_parquet(args.out_dir / "predictions_val.parquet", index=False, compression="snappy")
    test_df[pred_out_cols].to_parquet(args.out_dir / "predictions_test.parquet", index=False, compression="snappy")

    run_config = {
        "dataset_parquet": str(Path(args.dataset_parquet).resolve()),
        "out_dir": str(Path(args.out_dir).resolve()),
        "model": args.model,
        "seed": args.seed,
        "train_end": args.train_end,
        "val_end": args.val_end,
        "val_days": args.val_days,
        "test_days": args.test_days,
        "features": feature_cols,
        "baselines": {
            "spread_lin_alpha": alpha,
            "spread_lin_beta": beta,
            "use_x_trend_prev": args.use_x_trend_prev,
        },
        "sign_eps": args.sign_eps,
        "make_plots": args.make_plots,
        "figures_dir": str(Path(figures_dir).resolve()),
        "rows": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
    }
    with open(args.out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    if args.predict_asof_day:
        asof_ts = pd.Timestamp(args.predict_asof_day).normalize()
        inf_df = df[df["asof_day"] == asof_ts].copy()
        inf_df = add_baselines(inf_df, alpha=alpha, beta=beta, use_x_trend_prev=args.use_x_trend_prev)

        inf_mask = pd.Series(True, index=inf_df.index)
        for c in feature_cols:
            if c in inf_df.columns:
                inf_mask = inf_mask & inf_df[c].notna()
            else:
                inf_mask = inf_mask & False
        X_inf = inf_df.loc[inf_mask, feature_cols].astype(float).to_numpy()

        if ridge is not None and scaler is not None and inf_mask.any():
            X_inf_scaled = scaler.transform(X_inf)
            inf_df = _predict_into(inf_df, col="y_hat_ridge", pred=ridge.predict(X_inf_scaled), mask=inf_mask)
        if xgb_model is not None and inf_mask.any():
            inf_df = _predict_into(inf_df, col="y_hat_xgb", pred=xgb_model.predict(X_inf), mask=inf_mask)

        out_name = f"predictions_asof_{asof_ts.date().isoformat()}.parquet"
        inf_df[pred_out_cols].to_parquet(args.out_dir / out_name, index=False, compression="snappy")

    if args.make_plots:
        go = _safe_plotly_import()
        figures_dir.mkdir(parents=True, exist_ok=True)
        plot_cols = [c for c in pred_cols if c != "y_hat_zero"]

        for split_name, split_df in [("val", val_df), ("test", test_df)]:
            ts_fig = _plot_timeseries(go, split_df, title=f"{split_name}: y_trend vs predictions", cols=plot_cols)
            ts_fig.write_html(str(figures_dir / f"timeseries_{split_name}.html"), include_plotlyjs="cdn")

            sc_fig = _plot_scatter(go, split_df, title=f"{split_name}: y_true vs y_hat", cols=plot_cols)
            sc_fig.write_html(str(figures_dir / f"scatter_{split_name}.html"), include_plotlyjs="cdn")


if __name__ == "__main__":
    main()
