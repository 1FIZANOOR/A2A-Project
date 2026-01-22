#!/usr/bin/env python
# coding: utf-8

"""Train EC00 forecasting models from aligned parquet."""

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
from joblib import dump


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "datasets" / "aligned_ec00_ec06_supervised.parquet"
DEFAULT_OUT_DIR = BASE_DIR / "artifacts" / "run_001"

CLI_DEFAULTS = {
    "dataset_parquet": DEFAULT_DATASET,
    "out_dir": DEFAULT_OUT_DIR,
    "model": "both",
    "seed": 42,
    "train_end": None,
    "val_end": None,
    "val_days": 90,
    "test_days": 90,
    "add_time_features": False,
    "predict_asof_day": None,
}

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
    parser = argparse.ArgumentParser(description="Train EC00 forecast models.")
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


def fit_blend_weight(train_df: pd.DataFrame) -> float:
    x1 = train_df["x_ec00_prev00"].astype(float)
    x2 = train_df["x_ec06"].astype(float)
    y = train_df["y_ec00"].astype(float)
    denom = np.square(x1 - x2).sum()
    if denom == 0:
        return 0.5
    a = ((y - x2) * (x1 - x2)).sum() / denom
    return float(np.clip(a, 0.0, 1.0))


def add_baselines(df: pd.DataFrame, blend_weight: float) -> pd.DataFrame:
    out = df.copy()
    out["y_hat_persistence"] = out["x_ec00_prev00"]
    out["y_hat_ec06"] = out["x_ec06"]
    out["y_hat_blend"] = blend_weight * out["x_ec00_prev00"] + (1.0 - blend_weight) * out["x_ec06"]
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
        metrics = compute_metrics(df["y_ec00"], df[col])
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
            metrics = compute_metrics(group["y_ec00"], group[col])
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


def main() -> None:
    args = parse_args()
    if USE_DEBUG_DEFAULTS and len(sys.argv) == 1:
        args = argparse.Namespace(**DEBUG_DEFAULTS)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.dataset_parquet)
    validate_columns(df)
    df = normalize_dates(df)
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    df = df.sort_values(["target_issue_day", "timestamp"]).reset_index(drop=True)

    if args.add_time_features:
        df = add_time_features(df)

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

    blend_weight = fit_blend_weight(train_df)
    train_df = add_baselines(train_df, blend_weight)
    val_df = add_baselines(val_df, blend_weight)
    test_df = add_baselines(test_df, blend_weight)

    feature_cols = build_feature_list(args.add_time_features)
    X_train = train_df[feature_cols]
    y_train = train_df["y_ec00"]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]

    pred_cols = ["y_hat_persistence", "y_hat_ec06", "y_hat_blend"]

    ridge = None
    xgb_model = None

    if args.model in {"ridge", "both"}:
        ridge = train_ridge(X_train, y_train)
        train_df["y_hat_ridge"] = ridge.predict(X_train)
        val_df["y_hat_ridge"] = ridge.predict(X_val)
        test_df["y_hat_ridge"] = ridge.predict(X_test)
        pred_cols.append("y_hat_ridge")
        dump(ridge, args.out_dir / "ridge.joblib")

    if args.model in {"xgb", "both"}:
        xgb_model = train_xgb(X_train, y_train, args.seed)
        train_df["y_hat_xgb"] = xgb_model.predict(X_train)
        val_df["y_hat_xgb"] = xgb_model.predict(X_val)
        test_df["y_hat_xgb"] = xgb_model.predict(X_test)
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

    preds_out = test_df[
        ["asof_day", "target_issue_day", "timestamp", "lead_hours", "y_ec00"] + pred_cols
    ].copy()
    preds_out.to_parquet(args.out_dir / "predictions_test.parquet", index=False)

    if args.predict_asof_day:
        asof_day = pd.Timestamp(args.predict_asof_day).normalize()
        infer_df = df[df["asof_day"] == asof_day].copy()
        infer_df = add_baselines(infer_df, blend_weight)
        X_infer = infer_df[feature_cols]
        infer_cols = ["y_hat_persistence", "y_hat_ec06", "y_hat_blend"]

        if ridge is not None:
            infer_df["y_hat_ridge"] = ridge.predict(X_infer)
            infer_cols.append("y_hat_ridge")
        if xgb_model is not None:
            infer_df["y_hat_xgb"] = xgb_model.predict(X_infer)
            infer_cols.append("y_hat_xgb")

        infer_out = infer_df[
            ["asof_day", "target_issue_day", "timestamp", "lead_hours"] + infer_cols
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
        "predict_asof_day": args.predict_asof_day,
        "rows": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }
    with open(args.out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, default=str)

    print("Training complete.")
    print(metrics_df)


if __name__ == "__main__":
    main()
