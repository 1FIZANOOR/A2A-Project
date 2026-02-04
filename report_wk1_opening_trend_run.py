#!/usr/bin/env python
# coding: utf-8

"""Generate an HTML report for a WK+1 opening-trend run folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from a2a_eval import regression_metrics


def _safe_plotly_import():
    try:
        import plotly.graph_objects as go
    except Exception as exc:  # pragma: no cover
        raise ImportError("plotly is required for HTML reports") from exc
    return go


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a WK+1 opening-trend HTML report for one run.")
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts") / "run_wk1_trend_001")
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument("--splits", default="val,test", help="Comma-separated splits (val,test).")
    parser.add_argument("--sign-eps", type=float, default=0.0)
    parser.add_argument("--top-n", type=int, default=20, help="Top-N worst absolute errors to display.")
    parser.add_argument("--max-rows", type=int, default=5000, help="Max table rows in report.")
    return parser.parse_args()


def _load_run_config(run_dir: Path) -> dict:
    path = run_dir / "run_config.json"
    if not path.exists():
        raise SystemExit(f"Missing run_config.json in {run_dir}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _prediction_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("y_hat_")]


def _load_predictions(run_dir: Path, splits: Iterable[str]) -> pd.DataFrame:
    frames = []
    for split in splits:
        path = run_dir / f"predictions_{split}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df["split"] = split
        frames.append(df)
    if not frames:
        raise SystemExit(f"No predictions found under {run_dir} for splits={list(splits)}")
    out = pd.concat(frames, ignore_index=True)
    out["asof_day"] = pd.to_datetime(out.get("asof_day"), errors="coerce").dt.normalize()
    out["target_day"] = pd.to_datetime(out.get("target_day"), errors="coerce").dt.normalize()
    return out


def _sign(values: pd.Series, eps: float) -> np.ndarray:
    arr = pd.to_numeric(values, errors="coerce").astype(float).to_numpy()
    return np.where(np.abs(arr) <= eps, 0, np.where(arr > 0, 1, -1))


def sign_hit_rate(y_true: pd.Series, y_pred: pd.Series, eps: float) -> float:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(_sign(y_true[mask], eps) == _sign(y_pred[mask], eps)))


def pearson_r(y_true: pd.Series, y_pred: pd.Series) -> float:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() < 2:
        return float("nan")
    return float(y_true[mask].astype(float).corr(y_pred[mask].astype(float)))


def _overall_metrics(df: pd.DataFrame, pred_cols: List[str], *, sign_eps: float) -> pd.DataFrame:
    rows: List[Dict] = []
    for split, group in df.groupby("split"):
        for col in pred_cols:
            metrics = regression_metrics(group["y_trend"], group[col])
            rows.append(
                {
                    "split": split,
                    "model": col,
                    **metrics,
                    "sign_hit": sign_hit_rate(group["y_trend"], group[col], eps=sign_eps),
                    "pearson_r": pearson_r(group["y_trend"], group[col]),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["split", "mae", "rmse"], na_position="last").reset_index(drop=True)
    return out


def _table_figure(go, df: pd.DataFrame, title: str, max_rows: int) -> Optional["go.Figure"]:
    if df.empty:
        return None
    df_show = df.head(max_rows).copy()
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(values=list(df_show.columns), fill_color="#f0f0f0", align="left"),
                cells=dict(values=[df_show[col].tolist() for col in df_show.columns], align="left"),
            )
        ]
    )
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _timeseries_figure(go, df: pd.DataFrame, split: str, pred_cols: List[str]) -> Optional["go.Figure"]:
    sub = df[df["split"] == split].sort_values("target_day")
    if sub.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sub["target_day"], y=sub["y_trend"], mode="lines", name="y_trend"))
    for col in pred_cols:
        if col not in sub.columns:
            continue
        fig.add_trace(go.Scatter(x=sub["target_day"], y=sub[col], mode="lines", name=col))
    fig.update_layout(
        title=f"{split}: y_trend vs predictions",
        xaxis_title="target_day",
        yaxis_title="trend",
        hovermode="x unified",
    )
    return fig


def _scatter_figure(go, df: pd.DataFrame, split: str, pred_cols: List[str]) -> Optional["go.Figure"]:
    sub = df[df["split"] == split]
    if sub.empty:
        return None
    fig = go.Figure()
    for col in pred_cols:
        if col not in sub.columns:
            continue
        mask = sub["y_trend"].notna() & sub[col].notna()
        if mask.sum() == 0:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub.loc[mask, "y_trend"].astype(float),
                y=sub.loc[mask, col].astype(float),
                mode="markers",
                name=col,
                opacity=0.6,
            )
        )
    fig.update_layout(title=f"{split}: y_true vs y_hat", xaxis_title="y_trend", yaxis_title="y_hat")
    return fig


def _error_box_figure(go, df: pd.DataFrame, split: str, pred_cols: List[str]) -> Optional["go.Figure"]:
    sub = df[df["split"] == split]
    if sub.empty:
        return None
    fig = go.Figure()
    for col in pred_cols:
        if col not in sub.columns:
            continue
        mask = sub["y_trend"].notna() & sub[col].notna()
        if mask.sum() == 0:
            continue
        err = sub.loc[mask, col].astype(float) - sub.loc[mask, "y_trend"].astype(float)
        fig.add_trace(go.Box(name=col, y=err, boxmean="sd"))
    if not fig.data:
        return None
    fig.update_layout(title=f"{split}: error distributions (y_hat - y_trend)", yaxis_title="error")
    return fig


def _top_n_errors(df: pd.DataFrame, split: str, model_col: str, top_n: int) -> pd.DataFrame:
    sub = df[df["split"] == split].copy()
    if sub.empty or model_col not in sub.columns:
        return pd.DataFrame()
    mask = sub["y_trend"].notna() & sub[model_col].notna()
    sub = sub.loc[mask].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["abs_error"] = (sub[model_col].astype(float) - sub["y_trend"].astype(float)).abs()
    cols = [c for c in ["asof_day", "target_day", "prod", "delivery_week_start", "y_trend", model_col, "abs_error"] if c in sub.columns]
    return sub.sort_values("abs_error", ascending=False).head(top_n)[cols].reset_index(drop=True)


def _fig_to_html(fig, include_js: bool) -> str:
    if fig is None:
        return "<p>No data available.</p>"
    return fig.to_html(full_html=False, include_plotlyjs="cdn" if include_js else False)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    out_path = args.out_path or (run_dir / "wk1_trend_report.html")

    run_config = _load_run_config(run_dir)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    df = _load_predictions(run_dir, splits)
    if "y_trend" not in df.columns:
        raise SystemExit("predictions parquet is missing y_trend")

    pred_cols = _prediction_columns(df)
    if not pred_cols:
        raise SystemExit("No prediction columns found (expected y_hat_*).")

    go = _safe_plotly_import()

    metrics_df = _overall_metrics(df, pred_cols, sign_eps=args.sign_eps)
    metrics_fig = _table_figure(go, metrics_df, title="Overall metrics by split/model", max_rows=args.max_rows)

    best_test_model = None
    test_metrics = metrics_df[metrics_df["split"] == "test"].copy()
    if not test_metrics.empty and "mae" in test_metrics.columns:
        test_metrics = test_metrics.sort_values(["mae", "rmse"], na_position="last")
        if not test_metrics.empty:
            best_test_model = str(test_metrics["model"].iloc[0])

    top_test_df = _top_n_errors(df, "test", best_test_model, args.top_n) if best_test_model else pd.DataFrame()
    top_test_fig = _table_figure(
        go,
        top_test_df,
        title=f"Top {args.top_n} worst abs errors (test, model={best_test_model})" if best_test_model else "Top errors",
        max_rows=args.max_rows,
    )

    sections: List[Tuple[str, str]] = []
    include_js = True

    sections.append(("Run config", f"<pre>{json.dumps(run_config, indent=2)}</pre>"))
    sections.append(("Metrics", _fig_to_html(metrics_fig, include_js=include_js)))
    include_js = False

    if top_test_fig is not None:
        sections.append(("Worst days (test)", _fig_to_html(top_test_fig, include_js=include_js)))

    for split in splits:
        ts_fig = _timeseries_figure(go, df, split, pred_cols)
        sc_fig = _scatter_figure(go, df, split, pred_cols)
        box_fig = _error_box_figure(go, df, split, pred_cols)
        sections.append((f"{split}: timeseries", _fig_to_html(ts_fig, include_js=include_js)))
        sections.append((f"{split}: scatter", _fig_to_html(sc_fig, include_js=include_js)))
        sections.append((f"{split}: errors", _fig_to_html(box_fig, include_js=include_js)))

    html_parts = [
        "<html><head><meta charset='utf-8'><title>WK+1 opening trend report</title></head><body>",
        "<h1>WK+1 opening trend report</h1>",
    ]
    for title, body in sections:
        html_parts.append(f"<h2>{title}</h2>")
        html_parts.append(body)
    html_parts.append("</body></html>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"Wrote report -> {out_path}")


if __name__ == "__main__":
    main()

