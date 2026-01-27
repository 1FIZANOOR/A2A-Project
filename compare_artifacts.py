#!/usr/bin/env python
# coding: utf-8

"""Generate an HTML Plotly comparison report across artifact runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from a2a_eval import (
    add_lead_bins,
    add_lead_regime,
    calibration_curve_multiclass,
    classification_metrics,
    parse_lead_bins,
    regression_metrics,
)


def _safe_plotly_import():
    try:
        import plotly.graph_objects as go
    except Exception as exc:  # pragma: no cover
        raise ImportError("plotly is required for HTML reports") from exc
    return go


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare model artifacts and generate an HTML report.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts") / "_reports")
    parser.add_argument(
        "--lead-bins",
        default=",".join(["0", "24", "72", "168", "336", "720", "999999"]),
        help="Comma-separated lead-hour bin edges.",
    )
    parser.add_argument(
        "--splits",
        default="val,test",
        help="Comma-separated splits to include (val,test).",
    )
    parser.add_argument("--max-rows", type=int, default=5000, help="Max table rows in report.")
    return parser.parse_args()


def _discover_runs(artifacts_dir: Path) -> List[Path]:
    runs = []
    for path in artifacts_dir.iterdir():
        if path.is_dir() and (path / "run_config.json").exists():
            runs.append(path)
    return sorted(runs)


def _load_run_config(run_dir: Path) -> dict:
    with open(run_dir / "run_config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _infer_task_type(run_config: dict) -> str:
    if "class_labels" in run_config:
        return "classification"
    return "forecast"


def _prediction_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("y_hat_")]


def _proba_columns_for_prefix(prefix: str, class_labels: Dict[str, str]) -> List[str]:
    ordered = [class_labels[k] for k in sorted(class_labels.keys(), key=int)]
    return [f"p_{prefix}_{label}" for label in ordered]


def _get_proba(df: pd.DataFrame, pred_col: str, class_labels: Dict[str, str]) -> Optional[np.ndarray]:
    if not pred_col.startswith("y_hat_"):
        return None
    prefix = pred_col.replace("y_hat_", "")
    cols = _proba_columns_for_prefix(prefix, class_labels)
    if all(c in df.columns for c in cols):
        return df[cols].to_numpy()
    return None


def _lead_binned_metrics(
    df: pd.DataFrame,
    target_col: str,
    pred_cols: List[str],
    task: str,
    class_labels: Dict[str, str],
    bins: List[float],
) -> List[dict]:
    rows: List[dict] = []
    df_b = add_lead_bins(df, bins)
    for lead_bin, group in df_b.groupby("lead_bin"):
        if pd.isna(lead_bin):
            continue
        for col in pred_cols:
            if task == "forecast":
                metrics = regression_metrics(group[target_col], group[col])
            else:
                if col == "y_hat_ec06_dir":
                    proba = None
                else:
                    proba = _get_proba(group, col, class_labels)
                metrics = classification_metrics(group[target_col], group[col], proba)
            rows.append({"lead_bin": str(lead_bin), "model": col, **metrics})
    return rows


def _lead_regime_metrics(
    df: pd.DataFrame,
    target_col: str,
    pred_cols: List[str],
    task: str,
    class_labels: Dict[str, str],
    threshold_hours: float,
) -> List[dict]:
    rows: List[dict] = []
    df_b = add_lead_regime(df, threshold_hours=threshold_hours)
    for lead_regime, group in df_b.groupby("lead_regime"):
        if pd.isna(lead_regime):
            continue
        for col in pred_cols:
            if task == "forecast":
                metrics = regression_metrics(group[target_col], group[col])
            else:
                if col == "y_hat_ec06_dir":
                    proba = None
                else:
                    proba = _get_proba(group, col, class_labels)
                metrics = classification_metrics(group[target_col], group[col], proba)
            rows.append({"lead_regime": str(lead_regime), "model": col, **metrics})
    return rows


def _overall_metrics(
    df: pd.DataFrame,
    target_col: str,
    pred_cols: List[str],
    task: str,
    class_labels: Dict[str, str],
) -> List[dict]:
    rows: List[dict] = []
    for col in pred_cols:
        if task == "forecast":
            metrics = regression_metrics(df[target_col], df[col])
        else:
            if col == "y_hat_ec06_dir":
                proba = None
            else:
                proba = _get_proba(df, col, class_labels)
            metrics = classification_metrics(df[target_col], df[col], proba)
        rows.append({"model": col, **metrics})
    return rows


def _skill_vs_baseline(overall_df: pd.DataFrame, baseline: str, metric: str) -> pd.Series:
    if baseline not in overall_df["model"].values:
        return pd.Series([np.nan] * len(overall_df))
    base_val = float(overall_df.loc[overall_df["model"] == baseline, metric].iloc[0])
    if not np.isfinite(base_val) or base_val == 0:
        return pd.Series([np.nan] * len(overall_df))
    return 1.0 - (overall_df[metric] / base_val)


def _table_figure(go, df: pd.DataFrame, title: str, max_rows: int) -> object:
    df_show = df.head(max_rows).copy()
    header = dict(values=list(df_show.columns), fill_color="#f0f0f0", align="left")
    cells = dict(values=[df_show[c] for c in df_show.columns], align="left")
    fig = go.Figure(data=[go.Table(header=header, cells=cells)])
    fig.update_layout(title=title, height=300 + 20 * len(df_show))
    return fig


def _line_plot(go, df: pd.DataFrame, x: str, y: str, color: str, title: str) -> object:
    fig = go.Figure()
    for key, group in df.groupby(color):
        fig.add_trace(go.Scatter(x=group[x], y=group[y], mode="lines+markers", name=str(key)))
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, hovermode="x unified")
    return fig


def _calibration_plot(go, curves: List[Tuple[str, np.ndarray, np.ndarray]], title: str) -> object:
    fig = go.Figure()
    for name, accs, confs in curves:
        fig.add_trace(go.Scatter(x=confs, y=accs, mode="lines+markers", name=name))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="ideal", line=dict(dash="dash")))
    fig.update_layout(title=title, xaxis_title="confidence", yaxis_title="accuracy")
    return fig


def _format_float_cols(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = out[col].astype(float).round(4)
    return out


def main() -> None:
    args = parse_args()
    artifacts_dir = args.artifacts_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bins = parse_lead_bins(args.lead_bins)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    runs = _discover_runs(artifacts_dir)
    if not runs:
        raise SystemExit(f"No runs found under {artifacts_dir}")

    go = _safe_plotly_import()

    overall_rows: List[dict] = []
    lead_rows: List[dict] = []
    regime_rows: List[dict] = []
    calibration_curves: List[Tuple[str, str, str, np.ndarray, np.ndarray]] = []

    for run_dir in runs:
        run_name = run_dir.name
        run_config = _load_run_config(run_dir)
        task = _infer_task_type(run_config)
        class_labels = run_config.get("class_labels", {"0": "down", "1": "flat", "2": "up"})
        for split in splits:
            pred_path = run_dir / f"predictions_{split}.parquet"
            if not pred_path.exists():
                continue
            df = pd.read_parquet(pred_path)
            pred_cols = _prediction_columns(df)
            if not pred_cols:
                continue
            if task == "forecast":
                target_col = "y_ec00"
            else:
                target_col = "y_cls"

            overall = _overall_metrics(df, target_col, pred_cols, task, class_labels)
            overall_df = pd.DataFrame(overall)
            if task == "forecast":
                overall_df["skill_vs_persistence"] = _skill_vs_baseline(overall_df, "y_hat_persistence", "mae")
                overall_df["skill_vs_ec06"] = _skill_vs_baseline(overall_df, "y_hat_ec06", "mae")
                overall_df["skill_vs_blend"] = _skill_vs_baseline(overall_df, "y_hat_blend", "mae")
            else:
                if "y_hat_flat" in overall_df["model"].values:
                    overall_df["delta_vs_flat"] = overall_df["f1_macro"] - float(
                        overall_df.loc[overall_df["model"] == "y_hat_flat", "f1_macro"].iloc[0]
                    )
                elif "y_hat_ec06_dir" in overall_df["model"].values:
                    overall_df["delta_vs_ec06_dir"] = overall_df["f1_macro"] - float(
                        overall_df.loc[overall_df["model"] == "y_hat_ec06_dir", "f1_macro"].iloc[0]
                    )
                else:
                    overall_df["delta_vs_ec06_dir"] = np.nan

            overall_df.insert(0, "split", split)
            overall_df.insert(0, "task", task)
            overall_df.insert(0, "run", run_name)
            overall_rows.extend(overall_df.to_dict("records"))

            lead = _lead_binned_metrics(df, target_col, pred_cols, task, class_labels, bins)
            lead_df = pd.DataFrame(lead)
            lead_df.insert(0, "split", split)
            lead_df.insert(0, "task", task)
            lead_df.insert(0, "run", run_name)
            lead_rows.extend(lead_df.to_dict("records"))

            regime = _lead_regime_metrics(
                df,
                target_col,
                pred_cols,
                task,
                class_labels,
                threshold_hours=168.0,
            )
            regime_df = pd.DataFrame(regime)
            regime_df.insert(0, "split", split)
            regime_df.insert(0, "task", task)
            regime_df.insert(0, "run", run_name)
            regime_rows.extend(regime_df.to_dict("records"))

            if task == "classification":
                for col in pred_cols:
                    if col == "y_hat_ec06_dir":
                        continue
                    proba = _get_proba(df, col, class_labels)
                    if proba is None:
                        continue
                    bins_x, accs, confs = calibration_curve_multiclass(df[target_col], proba)
                    if len(accs) > 0:
                        calibration_curves.append((run_name, split, col, accs, confs))

    overall_df = pd.DataFrame(overall_rows)
    lead_df = pd.DataFrame(lead_rows)
    regime_df = pd.DataFrame(regime_rows)

    overall_df.to_csv(out_dir / "leaderboard_overall.csv", index=False)
    lead_df.to_csv(out_dir / "leaderboard_by_lead_bin.csv", index=False)
    regime_df.to_csv(out_dir / "leaderboard_by_lead_regime.csv", index=False)

    html_parts: List[str] = []
    html_parts.append("<h1>A2A Model Comparison Report</h1>")

    if not overall_df.empty:
        if "forecast" in overall_df["task"].unique():
            df_f = overall_df[overall_df["task"] == "forecast"]
            df_f = _format_float_cols(df_f, ["mae", "rmse", "bias", "skill_vs_persistence", "skill_vs_ec06", "skill_vs_blend"])
            fig = _table_figure(go, df_f, "Forecast: Overall Metrics", args.max_rows)
            html_parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn"))

        if "classification" in overall_df["task"].unique():
            df_c = overall_df[overall_df["task"] == "classification"]
            df_c = _format_float_cols(
                df_c,
                [
                    "accuracy",
                    "balanced_accuracy",
                    "f1_macro",
                    "precision_macro",
                    "recall_macro",
                    "mcc",
                    "log_loss",
                    "brier",
                    "ece",
                    "roc_auc",
                    "pr_auc",
                    "delta_vs_flat",
                    "delta_vs_ec06_dir",
                ],
            )
            fig = _table_figure(go, df_c, "Classification: Overall Metrics", args.max_rows)
            html_parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn"))

    if not lead_df.empty:
        if "forecast" in lead_df["task"].unique():
            df_f = lead_df[lead_df["task"] == "forecast"].copy()
            df_f = df_f.sort_values(["split", "run", "model", "lead_bin"])
            fig = _line_plot(go, df_f, "lead_bin", "mae", "model", "Forecast: MAE by Lead Bin")
            html_parts.append(fig.to_html(full_html=False, include_plotlyjs=False))

        if "classification" in lead_df["task"].unique():
            df_c = lead_df[lead_df["task"] == "classification"].copy()
            df_c = df_c.sort_values(["split", "run", "model", "lead_bin"])
            fig = _line_plot(go, df_c, "lead_bin", "f1_macro", "model", "Classification: Macro F1 by Lead Bin")
            html_parts.append(fig.to_html(full_html=False, include_plotlyjs=False))

    if not regime_df.empty:
        if "forecast" in regime_df["task"].unique():
            df_f = regime_df[regime_df["task"] == "forecast"].copy()
            df_f = df_f.sort_values(["split", "run", "model", "lead_regime"])
            df_f = _format_float_cols(df_f, ["mae", "rmse", "bias"])
            fig = _table_figure(go, df_f, "Forecast: Metrics by Lead Regime (pre_168/post_168)", args.max_rows)
            html_parts.append(fig.to_html(full_html=False, include_plotlyjs=False))

        if "classification" in regime_df["task"].unique():
            df_c = regime_df[regime_df["task"] == "classification"].copy()
            df_c = df_c.sort_values(["split", "run", "model", "lead_regime"])
            df_c = _format_float_cols(
                df_c,
                [
                    "accuracy",
                    "balanced_accuracy",
                    "f1_macro",
                    "precision_macro",
                    "recall_macro",
                    "mcc",
                    "log_loss",
                    "brier",
                    "ece",
                    "roc_auc",
                    "pr_auc",
                ],
            )
            fig = _table_figure(go, df_c, "Classification: Metrics by Lead Regime (pre_168/post_168)", args.max_rows)
            html_parts.append(fig.to_html(full_html=False, include_plotlyjs=False))

    if calibration_curves:
        for run_name, split, col, accs, confs in calibration_curves:
            fig = _calibration_plot(
                go,
                [(f"{run_name}/{split}/{col}", accs, confs)],
                f"Calibration: {run_name} / {split} / {col}",
            )
            html_parts.append(fig.to_html(full_html=False, include_plotlyjs=False))

    report_path = out_dir / "comparison_report.html"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))

    print(f"Wrote {report_path}")
    print(f"Wrote {out_dir / 'leaderboard_overall.csv'}")
    print(f"Wrote {out_dir / 'leaderboard_by_lead_bin.csv'}")
    print(f"Wrote {out_dir / 'leaderboard_by_lead_regime.csv'}")


if __name__ == "__main__":
    main()
