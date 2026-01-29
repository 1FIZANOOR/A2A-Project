#!/usr/bin/env python
# coding: utf-8

"""Train EC00 delta-forecast models from aligned parquet."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from joblib import dump


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "datasets" / "aligned_ec00_ec06_supervised.parquet"
DEFAULT_OUT_DIR = BASE_DIR / "artifacts" / "run_delta_002"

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
    "predict_asof_day": None,
    "make_sample_plots": True,
    "sample_vline_lead_hours": 168.0,
    "n_sample_days": 5,
    "sample_seed": 42,
    "sample_splits": "both",
    "sample_x_axis": "lead_hours",
    "max_lead_hours": None,
    "figures_dir": None,
    "check_target_shift": True,
    "use_transformed_delta": True,
}
DELTA_EPS = 1e-6

# Set to True to use DEBUG_DEFAULTS when running without CLI args (e.g., VS Code debug)
USE_DEBUG_DEFAULTS = True
DEBUG_DEFAULTS = {
    **CLI_DEFAULTS,
}

REQUIRED_COLUMNS = [
    "asof_day",
    "target_issue_day",
    "timestamp",
    "lead_hours",
    "x_ec00_prev00",
    "x_ec06",
    "y_ec00",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EC00 delta-forecast models.")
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
        help="Add safe time features (hour_of_day, day_of_week, month).",
    )
    parser.add_argument(
        "--predict-asof-day",
        default=CLI_DEFAULTS["predict_asof_day"],
        help="Generate inference outputs for a specific asof_day (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--make-sample-plots",
        action="store_true",
        default=CLI_DEFAULTS["make_sample_plots"],
        help="Generate Plotly HTML plots for random sample days.",
    )
    parser.add_argument(
        "--sample-vline-lead-hours",
        type=float,
        default=CLI_DEFAULTS["sample_vline_lead_hours"],
        help="Optional vertical line (lead_hours) for sample plots; set to 0 or negative to disable.",
    )
    parser.add_argument("--n-sample-days", type=int, default=CLI_DEFAULTS["n_sample_days"])
    parser.add_argument("--sample-seed", type=int, default=CLI_DEFAULTS["sample_seed"])
    parser.add_argument(
        "--sample-splits",
        choices=["val", "test", "both"],
        default=CLI_DEFAULTS["sample_splits"],
        help="Which split(s) to plot sample days from.",
    )
    parser.add_argument(
        "--sample-x-axis",
        choices=["lead_hours", "timestamp"],
        default=CLI_DEFAULTS["sample_x_axis"],
        help="X-axis for sample plots.",
    )
    parser.add_argument(
        "--max-lead-hours",
        type=float,
        default=CLI_DEFAULTS["max_lead_hours"],
        help="Optional cap on lead_hours for plotting.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=CLI_DEFAULTS["figures_dir"],
        help="Output directory for HTML figures (defaults to out_dir/figures).",
    )
    parser.add_argument(
        "--check-target-shift",
        action="store_true",
        default=CLI_DEFAULTS["check_target_shift"],
        help="Validate target_issue_day == asof_day + 1 before training.",
    )
    parser.add_argument(
        "--use-transformed-delta",
        dest="use_transformed_delta",
        action="store_true",
        default=CLI_DEFAULTS["use_transformed_delta"],
        help="Use bounded relative delta target instead of raw delta.",
    )
    parser.add_argument(
        "--no-use-transformed-delta",
        dest="use_transformed_delta",
        action="store_false",
        help="Disable bounded relative delta target and use raw delta.",
    )
    return parser.parse_args()


def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["asof_day"] = pd.to_datetime(out["asof_day"], errors="coerce").dt.normalize()
    out["target_issue_day"] = pd.to_datetime(out["target_issue_day"], errors="coerce").dt.normalize()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour_of_day"] = out["timestamp"].dt.hour.astype("Int64")
    out["day_of_week"] = out["target_issue_day"].dt.dayofweek.astype("Int64")
    out["month"] = out["target_issue_day"].dt.month.astype("Int64")
    return out


def split_by_target_day(
    df: pd.DataFrame,
    *,
    train_end: Optional[str],
    val_end: Optional[str],
    val_days: int,
    test_days: int,
) -> Dict[str, List[pd.Timestamp]]:
    days = sorted(df["target_issue_day"].dropna().unique())
    if len(days) == 0:
        raise ValueError("No target_issue_day values found after normalization.")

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


def check_target_shift(df: pd.DataFrame) -> None:
    shifted = df.dropna(subset=["asof_day", "target_issue_day"]).copy()
    if shifted.empty:
        return
    expected = shifted["asof_day"] + pd.Timedelta(days=1)
    mismatch = shifted["target_issue_day"] != expected
    if mismatch.any():
        bad = int(mismatch.sum())
        raise ValueError(
            f"Found {bad} rows where target_issue_day != asof_day + 1. "
            "Disable with --check-target-shift False only if you are sure."
        )


def _delta_target(
    new_values: pd.Series,
    prev_values: pd.Series,
    *,
    use_transformed_delta: bool,
    eps: float = DELTA_EPS,
) -> pd.Series:
    new_series = new_values.astype(float)
    prev_series = prev_values.astype(float)
    if not use_transformed_delta:
        return new_series - prev_series
    new_arr = new_series.to_numpy()
    prev_arr = prev_series.to_numpy()
    denom = np.abs(new_arr) + np.abs(prev_arr) + eps
    return pd.Series((new_arr - prev_arr) / denom, index=new_series.index)


def fit_blend_weight(train_df: pd.DataFrame, *, use_transformed_delta: bool) -> float:
    x1 = train_df["x_ec00_prev00"].astype(float)
    x2 = train_df["x_ec06"].astype(float)
    y = train_df["y_ec00"].astype(float)
    denom = np.square(x1 - x2).sum()
    if denom == 0:
        return 0.5
    a = ((y - x2) * (x1 - x2)).sum() / denom
    return float(np.clip(a, 0.0, 1.0))


def add_baselines(df: pd.DataFrame, blend_weight: float, *, use_transformed_delta: bool) -> pd.DataFrame:
    out = df.copy()
    x1 = out["x_ec00_prev00"].astype(float)
    x2 = out["x_ec06"].astype(float)
    out["y_hat_persistence"] = 0.0
    out["y_hat_ec06"] = _delta_target(x2, x1, use_transformed_delta=use_transformed_delta, eps=DELTA_EPS)
    blend_levels = blend_weight * x1 + (1.0 - blend_weight) * x2
    out["y_hat_blend"] = _delta_target(blend_levels, x1, use_transformed_delta=use_transformed_delta, eps=DELTA_EPS)
    return out


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return {"mae": np.nan, "rmse": np.nan, "n": 0}
    mae = mean_absolute_error(y_true[mask], y_pred[mask])
    rmse = np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))
    return {"mae": float(mae), "rmse": float(rmse), "n": int(mask.sum())}


def eval_models(df: pd.DataFrame, split_name: str, pred_cols: List[str]) -> List[Dict]:
    rows = []
    for col in pred_cols:
        metrics = compute_metrics(df["y_delta"], df[col])
        rows.append(
            {
                "split": split_name,
                "model": col,
                **metrics,
            }
        )
    return rows


def eval_by_lead(df: pd.DataFrame, split_name: str, pred_cols: List[str]) -> List[Dict]:
    rows = []
    for lead, group in df.groupby("lead_hours"):
        for col in pred_cols:
            metrics = compute_metrics(group["y_delta"], group[col])
            rows.append(
                {
                    "split": split_name,
                    "lead_hours": float(lead),
                    "model": col,
                    **metrics,
                }
            )
    return rows


def train_ridge(X_train: pd.DataFrame, y_train: pd.Series) -> Ridge:
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model


def train_xgb(X_train: pd.DataFrame, y_train: pd.Series, seed: int):
    try:
        import xgboost as xgb
    except Exception as exc:  # pragma: no cover
        raise ImportError("xgboost is required for --model xgb/both") from exc

    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=max(1, (os.cpu_count() or 2) - 1),
    )
    model.fit(X_train, y_train)
    return model


def build_feature_list(add_time_feats: bool) -> List[str]:
    base = ["x_ec00_prev00", "x_ec06", "lead_hours"]
    if add_time_feats:
        base.extend(["hour_of_day", "day_of_week", "month"])
    return base


def _safe_plotly_import():
    try:
        import plotly.graph_objects as go
    except Exception as exc:  # pragma: no cover
        raise ImportError("plotly is required for --make-sample-plots") from exc
    return go


def _sample_days(days: List[pd.Timestamp], n: int, seed: int) -> List[pd.Timestamp]:
    if n <= 0 or len(days) == 0:
        return []
    rng = np.random.default_rng(seed)
    n = min(n, len(days))
    idx = rng.choice(len(days), size=n, replace=False)
    return [days[i] for i in sorted(idx)]


def _plot_sample_days(
    df: pd.DataFrame,
    *,
    split_name: str,
    pred_cols: List[str],
    out_dir: Path,
    n_days: int,
    seed: int,
    x_axis: str,
    max_lead_hours: Optional[float],
    vline_lead_hours: Optional[float],
) -> List[Path]:
    go = _safe_plotly_import()
    out_dir.mkdir(parents=True, exist_ok=True)

    day_values = sorted(df["target_issue_day"].dropna().unique())
    sampled_days = _sample_days(day_values, n_days, seed)
    written = []

    for day in sampled_days:
        day_df = df[df["target_issue_day"] == day].copy()
        if max_lead_hours is not None:
            day_df = day_df[day_df["lead_hours"] <= max_lead_hours]
        if day_df.empty:
            continue

        x_vals = day_df[x_axis]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=day_df["y_delta"],
                mode="lines",
                name="y_delta",
                line=dict(color="black", width=3),
            )
        )
        for col in pred_cols:
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=day_df[col],
                    mode="lines",
                    name=col,
                )
            )

        title = f"{split_name} - target_issue_day={pd.Timestamp(day).date().isoformat()}"
        fig.update_layout(
            title=title,
            xaxis_title=x_axis,
            yaxis_title="y_delta",
            hovermode="x unified",
            legend_title_text="series",
        )

        if x_axis == "lead_hours" and vline_lead_hours is not None and vline_lead_hours > 0:
            in_range = True
            if max_lead_hours is not None and vline_lead_hours > max_lead_hours:
                in_range = False
            else:
                lead_min = day_df["lead_hours"].min()
                lead_max = day_df["lead_hours"].max()
                if pd.notna(lead_min) and pd.notna(lead_max):
                    in_range = lead_min <= vline_lead_hours <= lead_max
            if in_range:
                fig.add_vline(
                    x=vline_lead_hours,
                    line_width=2,
                    line_dash="dash",
                    line_color="gray",
                    annotation_text=f"{vline_lead_hours:g}h",
                    annotation_position="top right",
                )

        file_name = f"day_{pd.Timestamp(day).date().isoformat()}.html"
        out_path = out_dir / file_name
        fig.write_html(str(out_path), include_plotlyjs="cdn")
        written.append(out_path)

    return written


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
    df = df.sort_values(["target_issue_day", "timestamp"]).reset_index(drop=True)

    if args.check_target_shift:
        check_target_shift(df)

    if args.add_time_features:
        df = add_time_features(df)

    df["y_delta"] = _delta_target(
        df["y_ec00"],
        df["x_ec00_prev00"],
        use_transformed_delta=args.use_transformed_delta,
        eps=DELTA_EPS,
    )

    split_days = split_by_target_day(
        df,
        train_end=args.train_end,
        val_end=args.val_end,
        val_days=args.val_days,
        test_days=args.test_days,
    )

    train_df = df[df["target_issue_day"].isin(split_days["train_days"])].copy()
    val_df = df[df["target_issue_day"].isin(split_days["val_days"])].copy()
    test_df = df[df["target_issue_day"].isin(split_days["test_days"])].copy()

    blend_weight = fit_blend_weight(train_df, use_transformed_delta=args.use_transformed_delta)
    train_df = add_baselines(train_df, blend_weight, use_transformed_delta=args.use_transformed_delta)
    val_df = add_baselines(val_df, blend_weight, use_transformed_delta=args.use_transformed_delta)
    test_df = add_baselines(test_df, blend_weight, use_transformed_delta=args.use_transformed_delta)

    feature_cols = build_feature_list(args.add_time_features)
    X_train = train_df[feature_cols].astype(float)
    y_train = train_df["y_delta"]
    X_val = val_df[feature_cols].astype(float)
    X_test = test_df[feature_cols].astype(float)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    pred_cols = ["y_hat_persistence", "y_hat_ec06", "y_hat_blend"]

    ridge = None
    xgb_model = None

    if args.model in {"ridge", "both"}:
        ridge = train_ridge(X_train_scaled, y_train)
        train_df["y_hat_ridge"] = ridge.predict(X_train_scaled)
        val_df["y_hat_ridge"] = ridge.predict(X_val_scaled)
        test_df["y_hat_ridge"] = ridge.predict(X_test_scaled)
        pred_cols.append("y_hat_ridge")
        dump(ridge, args.out_dir / "ridge.joblib")

    if args.model in {"xgb", "both"}:
        xgb_model = train_xgb(X_train_scaled, y_train, args.seed)
        train_df["y_hat_xgb"] = xgb_model.predict(X_train_scaled)
        val_df["y_hat_xgb"] = xgb_model.predict(X_val_scaled)
        test_df["y_hat_xgb"] = xgb_model.predict(X_test_scaled)
        pred_cols.append("y_hat_xgb")
        dump(xgb_model, args.out_dir / "xgb.joblib")

    metrics_rows = []
    metrics_rows.extend(eval_models(train_df, "train", pred_cols))
    metrics_rows.extend(eval_models(val_df, "val", pred_cols))
    metrics_rows.extend(eval_models(test_df, "test", pred_cols))
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(args.out_dir / "metrics.csv", index=False)

    lead_rows = []
    lead_rows.extend(eval_by_lead(val_df, "val", pred_cols))
    lead_rows.extend(eval_by_lead(test_df, "test", pred_cols))
    lead_df = pd.DataFrame(lead_rows)
    lead_df.to_csv(args.out_dir / "metrics_by_lead.csv", index=False)

    val_preds_out = val_df[
        [
            "asof_day",
            "target_issue_day",
            "timestamp",
            "lead_hours",
            "x_ec00_prev00",
            "x_ec06",
            "y_ec00",
            "y_delta",
        ]
        + pred_cols
    ].copy()
    val_preds_out.to_parquet(args.out_dir / "predictions_val.parquet", index=False)

    preds_out = test_df[
        [
            "asof_day",
            "target_issue_day",
            "timestamp",
            "lead_hours",
            "x_ec00_prev00",
            "x_ec06",
            "y_ec00",
            "y_delta",
        ]
        + pred_cols
    ].copy()
    preds_out.to_parquet(args.out_dir / "predictions_test.parquet", index=False)

    if args.make_sample_plots:
        if args.sample_splits in {"val", "both"}:
            _plot_sample_days(
                val_df,
                split_name="val",
                pred_cols=pred_cols,
                out_dir=figures_dir / "sample_days" / "val",
                n_days=args.n_sample_days,
                seed=args.sample_seed,
                x_axis=args.sample_x_axis,
                max_lead_hours=args.max_lead_hours,
                vline_lead_hours=args.sample_vline_lead_hours,
            )
        if args.sample_splits in {"test", "both"}:
            _plot_sample_days(
                test_df,
                split_name="test",
                pred_cols=pred_cols,
                out_dir=figures_dir / "sample_days" / "test",
                n_days=args.n_sample_days,
                seed=args.sample_seed + 1,
                x_axis=args.sample_x_axis,
                max_lead_hours=args.max_lead_hours,
                vline_lead_hours=args.sample_vline_lead_hours,
            )

    if args.predict_asof_day:
        asof_day = pd.Timestamp(args.predict_asof_day).normalize()
        infer_df = df[df["asof_day"] == asof_day].copy()
        infer_df = add_baselines(infer_df, blend_weight, use_transformed_delta=args.use_transformed_delta)
        infer_df["y_delta"] = _delta_target(
            infer_df["y_ec00"],
            infer_df["x_ec00_prev00"],
            use_transformed_delta=args.use_transformed_delta,
            eps=DELTA_EPS,
        )
        X_infer = infer_df[feature_cols].astype(float)
        X_infer_scaled = scaler.transform(X_infer)
        infer_cols = ["y_hat_persistence", "y_hat_ec06", "y_hat_blend"]

        if ridge is not None:
            infer_df["y_hat_ridge"] = ridge.predict(X_infer_scaled)
            infer_cols.append("y_hat_ridge")
        if xgb_model is not None:
            infer_df["y_hat_xgb"] = xgb_model.predict(X_infer_scaled)
            infer_cols.append("y_hat_xgb")

        infer_out = infer_df[
            [
                "asof_day",
                "target_issue_day",
                "timestamp",
                "lead_hours",
                "x_ec00_prev00",
                "x_ec06",
                "y_ec00",
                "y_delta",
            ]
            + infer_cols
        ].copy()
        infer_path = args.out_dir / f"predictions_asof_{asof_day.date().isoformat()}.parquet"
        infer_out.to_parquet(infer_path, index=False)

    run_config = {
        "dataset_parquet": str(args.dataset_parquet),
        "out_dir": str(args.out_dir),
        "model": args.model,
        "seed": args.seed,
        "train_end": args.train_end,
        "val_end": args.val_end,
        "val_days": args.val_days,
        "test_days": args.test_days,
        "features": feature_cols,
        "blend_weight": blend_weight,
        "target": "bounded_relative_delta(y_ec00,x_ec00_prev00)"
        if args.use_transformed_delta
        else "y_ec00_minus_x_ec00_prev00",
        "scaler": {
            "type": "StandardScaler",
            "fit_on": "train",
        },
        "predict_asof_day": args.predict_asof_day,
        "make_sample_plots": args.make_sample_plots,
        "n_sample_days": args.n_sample_days,
        "sample_seed": args.sample_seed,
        "sample_splits": args.sample_splits,
        "sample_x_axis": args.sample_x_axis,
        "sample_vline_lead_hours": args.sample_vline_lead_hours,
        "max_lead_hours": args.max_lead_hours,
        "figures_dir": str(figures_dir),
        "check_target_shift": args.check_target_shift,
        "use_transformed_delta": args.use_transformed_delta,
        "delta_eps": DELTA_EPS,
        "rows": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }
    with open(args.out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, default=str)

    dump(scaler, args.out_dir / "scaler.joblib")

    print("Training complete.")
    print(metrics_df)


if __name__ == "__main__":
    main()
