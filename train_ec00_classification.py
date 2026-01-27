#!/usr/bin/env python
# coding: utf-8

"""Train EC00 classification models (down/flat/up) from aligned parquet."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from joblib import dump


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "datasets" / "aligned_ec00_ec06_supervised.parquet"
DEFAULT_OUT_DIR = BASE_DIR / "artifacts" / "run_cls_001"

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
    "flat_threshold": 0.1,
    "check_target_shift": True,
    "logreg_class_weight": "balanced",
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

CLASS_ORDER = [0, 1]
CLASS_LABELS = {
    0: "down",
    1: "up",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EC00 classification models.")
    parser.add_argument("--dataset-parquet", type=Path, default=CLI_DEFAULTS["dataset_parquet"])
    parser.add_argument("--out-dir", type=Path, default=CLI_DEFAULTS["out_dir"])
    parser.add_argument("--model", choices=["logreg", "hgb", "both"], default=CLI_DEFAULTS["model"])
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
        "--flat-threshold",
        type=float,
        default=CLI_DEFAULTS["flat_threshold"],
        help="Absolute delta threshold for flat class (in y units).",
    )
    parser.add_argument(
        "--check-target-shift",
        action="store_true",
        default=CLI_DEFAULTS["check_target_shift"],
        help="Validate target_issue_day == asof_day + 1 day.",
    )
    parser.add_argument(
        "--logreg-class-weight",
        choices=["balanced", "none"],
        default=CLI_DEFAULTS["logreg_class_weight"],
        help="Class weight for LogisticRegression.",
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


def validate_target_shift(df: pd.DataFrame) -> None:
    expected = df["asof_day"] + pd.Timedelta(days=1)
    mismatch = df["target_issue_day"] != expected
    mismatch = mismatch & df["asof_day"].notna() & df["target_issue_day"].notna()
    if mismatch.any():
        count = int(mismatch.sum())
        sample = df.loc[mismatch, ["asof_day", "target_issue_day"]].head(5)
        raise ValueError(f"Found {count} rows where target_issue_day != asof_day + 1. Sample:\n{sample}")


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour_of_day"] = out["timestamp"].dt.hour.astype("Int64")
    out["day_of_week"] = out["target_issue_day"].dt.dayofweek.astype("Int64")
    out["month"] = out["target_issue_day"].dt.month.astype("Int64")
    return out


def build_feature_list(add_time_feats: bool) -> List[str]:
    base = ["x_ec00_prev00", "x_ec06", "lead_hours"]
    if add_time_feats:
        base.extend(["hour_of_day", "day_of_week", "month"])
    return base


def add_class_target(df: pd.DataFrame, *, flat_threshold: float) -> pd.DataFrame:
    if flat_threshold < 0:
        raise ValueError("--flat-threshold must be >= 0")
    out = df.copy()
    delta = out["y_ec00"].astype(float) - out["x_ec00_prev00"].astype(float)
    out["delta_ec00"] = delta
    mask = delta.abs() > flat_threshold
    out = out.loc[mask].copy()
    out["y_cls"] = (delta.loc[mask] > 0).astype(int)
    return out


def add_baselines(df: pd.DataFrame, *, flat_threshold: float) -> pd.DataFrame:
    out = df.copy()
    delta_ec06 = out["x_ec06"].astype(float) - out["x_ec00_prev00"].astype(float)
    out["y_hat_ec06_dir"] = (delta_ec06 > 0).astype(int)
    return out


def report_lead_coverage(df: pd.DataFrame, *, bins: Optional[List[float]] = None) -> None:
    if "lead_hours" not in df.columns:
        print("Lead coverage: missing lead_hours column.")
        return
    lead = df["lead_hours"].dropna()
    if lead.empty:
        print("Lead coverage: no non-null lead_hours values.")
        return
    lead_min = float(lead.min())
    lead_max = float(lead.max())
    print(f"Lead coverage: n={len(lead)}, min={lead_min:.2f}h, max={lead_max:.2f}h")
    if not bins:
        bins = [0, 24, 72, 168, 336, 720, 999999]
    labels = []
    for i in range(len(bins) - 1):
        left = bins[i]
        right = bins[i + 1]
        labels.append(f">={left:g}" if right >= 999998 else f"{left:g}-{right:g}")
    cut = pd.cut(lead, bins=bins, labels=labels, right=False, include_lowest=True)
    counts = cut.value_counts(sort=False)
    print("Lead coverage by bin:")
    for label, count in counts.items():
        print(f"  {label}: {int(count)}")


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
                y=day_df["y_cls"],
                mode="lines",
                name="y_cls",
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
            yaxis_title="class",
            hovermode="x unified",
            legend_title_text="series",
            yaxis=dict(
                tickmode="array",
                tickvals=CLASS_ORDER,
                ticktext=[CLASS_LABELS[c] for c in CLASS_ORDER],
            ),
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


def _one_hot_proba(pred: pd.Series) -> np.ndarray:
    out = np.zeros((len(pred), len(CLASS_ORDER)), dtype=float)
    for i, cls in enumerate(CLASS_ORDER):
        out[:, i] = (pred.values == cls).astype(float)
    return out


def _proba_columns(prefix: str) -> List[str]:
    return [f"p_{prefix}_{CLASS_LABELS[c]}" for c in CLASS_ORDER]


def _collect_existing_proba_cols(df: pd.DataFrame, prefixes: List[str]) -> List[str]:
    seen = set()
    cols: List[str] = []
    for prefix in prefixes:
        for col in _proba_columns(prefix):
            if col in df.columns and col not in seen:
                seen.add(col)
                cols.append(col)
    return cols


def _attach_proba_columns(df: pd.DataFrame, prefix: str, proba: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    cols = _proba_columns(prefix)
    for i, col in enumerate(cols):
        out[col] = proba[:, i]
    return out


def _align_proba_to_order(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    aligned = np.zeros((proba.shape[0], len(CLASS_ORDER)), dtype=float)
    index = {int(c): i for i, c in enumerate(classes)}
    for j, cls in enumerate(CLASS_ORDER):
        if cls in index:
            aligned[:, j] = proba[:, index[cls]]
    return aligned


def compute_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_proba: Optional[np.ndarray] = None,
) -> dict:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return {"accuracy": np.nan, "balanced_accuracy": np.nan, "f1_macro": np.nan, "log_loss": np.nan, "n": 0}

    y_true_m = y_true[mask].astype(int)
    y_pred_m = y_pred[mask].astype(int)
    acc = accuracy_score(y_true_m, y_pred_m)
    bacc = balanced_accuracy_score(y_true_m, y_pred_m)
    f1 = f1_score(y_true_m, y_pred_m, average="macro")
    ll = np.nan
    if y_proba is not None:
        ll = log_loss(y_true_m, y_proba[mask], labels=CLASS_ORDER)
    return {"accuracy": float(acc), "balanced_accuracy": float(bacc), "f1_macro": float(f1), "log_loss": float(ll), "n": int(mask.sum())}


def eval_models(df: pd.DataFrame, split_name: str, specs: List[Tuple[str, str, Optional[str]]]) -> List[Dict]:
    rows = []
    for name, pred_col, proba_prefix in specs:
        proba = None
        if proba_prefix is not None:
            cols = _proba_columns(proba_prefix)
            if all(c in df.columns for c in cols):
                proba = df[cols].to_numpy()
        metrics = compute_metrics(df["y_cls"], df[pred_col], proba)
        rows.append(
            {
                "split": split_name,
                "model": name,
                **metrics,
            }
        )
    return rows


def eval_by_lead(df: pd.DataFrame, split_name: str, specs: List[Tuple[str, str, Optional[str]]]) -> List[Dict]:
    rows = []
    for lead, group in df.groupby("lead_hours"):
        for name, pred_col, proba_prefix in specs:
            proba = None
            if proba_prefix is not None:
                cols = _proba_columns(proba_prefix)
                if all(c in group.columns for c in cols):
                    proba = group[cols].to_numpy()
            metrics = compute_metrics(group["y_cls"], group[pred_col], proba)
            rows.append(
                {
                    "split": split_name,
                    "lead_hours": float(lead),
                    "model": name,
                    **metrics,
                }
            )
    return rows


def train_logreg(X_train: np.ndarray, y_train: pd.Series, *, class_weight: Optional[str]) -> LogisticRegression:
    cw = None if class_weight == "none" else "balanced"
    model = LogisticRegression(max_iter=1000, class_weight=cw, multi_class="auto")
    model.fit(X_train, y_train)
    return model


def train_hgb(X_train: np.ndarray, y_train: pd.Series, seed: int) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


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
        validate_target_shift(df)

    if args.add_time_features:
        df = add_time_features(df)

    df = add_class_target(df, flat_threshold=args.flat_threshold)

    report_lead_coverage(df)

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

    train_df = add_baselines(train_df, flat_threshold=args.flat_threshold)
    val_df = add_baselines(val_df, flat_threshold=args.flat_threshold)
    test_df = add_baselines(test_df, flat_threshold=args.flat_threshold)

    baseline_specs = [
        ("ec06_dir", "y_hat_ec06_dir", "ec06_dir"),
    ]

    train_df = _attach_proba_columns(train_df, "ec06_dir", _one_hot_proba(train_df["y_hat_ec06_dir"]))
    val_df = _attach_proba_columns(val_df, "ec06_dir", _one_hot_proba(val_df["y_hat_ec06_dir"]))
    test_df = _attach_proba_columns(test_df, "ec06_dir", _one_hot_proba(test_df["y_hat_ec06_dir"]))

    feature_cols = build_feature_list(args.add_time_features)
    X_train = train_df[feature_cols].astype(float)
    y_train = train_df["y_cls"].astype(int)
    X_val = val_df[feature_cols].astype(float)
    X_test = test_df[feature_cols].astype(float)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    pred_cols = ["y_hat_ec06_dir"]
    model_specs = baseline_specs.copy()

    logreg = None
    hgb = None

    if args.model in {"logreg", "both"}:
        logreg = train_logreg(X_train_scaled, y_train, class_weight=args.logreg_class_weight)
        train_proba = _align_proba_to_order(logreg.predict_proba(X_train_scaled), logreg.classes_)
        val_proba = _align_proba_to_order(logreg.predict_proba(X_val_scaled), logreg.classes_)
        test_proba = _align_proba_to_order(logreg.predict_proba(X_test_scaled), logreg.classes_)
        train_df["y_hat_logreg"] = np.argmax(train_proba, axis=1)
        val_df["y_hat_logreg"] = np.argmax(val_proba, axis=1)
        test_df["y_hat_logreg"] = np.argmax(test_proba, axis=1)
        train_df = _attach_proba_columns(train_df, "logreg", train_proba)
        val_df = _attach_proba_columns(val_df, "logreg", val_proba)
        test_df = _attach_proba_columns(test_df, "logreg", test_proba)
        pred_cols.append("y_hat_logreg")
        model_specs.append(("logreg", "y_hat_logreg", "logreg"))
        dump(logreg, args.out_dir / "logreg.joblib")

    if args.model in {"hgb", "both"}:
        hgb = train_hgb(X_train_scaled, y_train, args.seed)
        train_proba = _align_proba_to_order(hgb.predict_proba(X_train_scaled), hgb.classes_)
        val_proba = _align_proba_to_order(hgb.predict_proba(X_val_scaled), hgb.classes_)
        test_proba = _align_proba_to_order(hgb.predict_proba(X_test_scaled), hgb.classes_)
        train_df["y_hat_hgb"] = np.argmax(train_proba, axis=1)
        val_df["y_hat_hgb"] = np.argmax(val_proba, axis=1)
        test_df["y_hat_hgb"] = np.argmax(test_proba, axis=1)
        train_df = _attach_proba_columns(train_df, "hgb", train_proba)
        val_df = _attach_proba_columns(val_df, "hgb", val_proba)
        test_df = _attach_proba_columns(test_df, "hgb", test_proba)
        pred_cols.append("y_hat_hgb")
        model_specs.append(("hgb", "y_hat_hgb", "hgb"))
        dump(hgb, args.out_dir / "hgb.joblib")

    metrics_rows = []
    metrics_rows.extend(eval_models(train_df, "train", model_specs))
    metrics_rows.extend(eval_models(val_df, "val", model_specs))
    metrics_rows.extend(eval_models(test_df, "test", model_specs))
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(args.out_dir / "metrics.csv", index=False)

    lead_rows = []
    lead_rows.extend(eval_by_lead(val_df, "val", model_specs))
    lead_rows.extend(eval_by_lead(test_df, "test", model_specs))
    lead_df = pd.DataFrame(lead_rows)
    lead_df.to_csv(args.out_dir / "metrics_by_lead.csv", index=False)

    proba_prefixes = [p for _, _, p in model_specs if p is not None]
    val_proba_cols = _collect_existing_proba_cols(val_df, proba_prefixes)
    test_proba_cols = _collect_existing_proba_cols(test_df, proba_prefixes)

    val_preds_out = val_df[
        ["asof_day", "target_issue_day", "timestamp", "lead_hours", "y_cls"] + pred_cols + val_proba_cols
    ].copy()
    val_preds_out.to_parquet(args.out_dir / "predictions_val.parquet", index=False)

    test_preds_out = test_df[
        ["asof_day", "target_issue_day", "timestamp", "lead_hours", "y_cls"] + pred_cols + test_proba_cols
    ].copy()
    test_preds_out.to_parquet(args.out_dir / "predictions_test.parquet", index=False)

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
        infer_df = add_baselines(infer_df, flat_threshold=args.flat_threshold)
        infer_df = _attach_proba_columns(infer_df, "flat", _one_hot_proba(infer_df["y_hat_flat"]))
        infer_df = _attach_proba_columns(infer_df, "ec06_dir", _one_hot_proba(infer_df["y_hat_ec06_dir"]))
        X_infer = infer_df[feature_cols].astype(float)
        X_infer_scaled = scaler.transform(X_infer)
        infer_cols = ["y_hat_flat", "y_hat_ec06_dir"]

        if logreg is not None:
            proba = _align_proba_to_order(logreg.predict_proba(X_infer_scaled), logreg.classes_)
            infer_df["y_hat_logreg"] = np.argmax(proba, axis=1)
            infer_df = _attach_proba_columns(infer_df, "logreg", proba)
            infer_cols.append("y_hat_logreg")

        if hgb is not None:
            proba = _align_proba_to_order(hgb.predict_proba(X_infer_scaled), hgb.classes_)
            infer_df["y_hat_hgb"] = np.argmax(proba, axis=1)
            infer_df = _attach_proba_columns(infer_df, "hgb", proba)
            infer_cols.append("y_hat_hgb")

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
        "flat_threshold": args.flat_threshold,
        "check_target_shift": args.check_target_shift,
        "logreg_class_weight": args.logreg_class_weight,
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
        "rows": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "class_labels": CLASS_LABELS,
    }
    with open(args.out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, default=str)

    dump(scaler, args.out_dir / "scaler.joblib")

    print("Training complete.")
    print(metrics_df)


if __name__ == "__main__":
    main()
