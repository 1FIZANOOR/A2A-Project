#!/usr/bin/env python
# coding: utf-8

"""Generate a lean delta-forecast HTML report for a single run folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from a2a_eval import add_lead_bins, parse_lead_bins, regression_metrics
from train_ec00_delta_forecast import CLI_DEFAULTS


def _safe_plotly_import():
    try:
        import plotly.graph_objects as go
    except Exception as exc:  # pragma: no cover
        raise ImportError("plotly is required for HTML reports") from exc
    return go


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a delta forecast HTML report for one run.")
    parser.add_argument("--run-dir", type=Path, default=CLI_DEFAULTS["out_dir"])
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument("--splits", default="val,test", help="Comma-separated splits (val,test).")
    parser.add_argument("--lead-min", type=float, default=0.0)
    parser.add_argument("--pre-max", type=float, default=168.0)
    parser.add_argument("--post-max", type=float, default=336.0)
    parser.add_argument(
        "--lead-bins",
        default="0,24,72,168,336,720,999999",
        help="Comma-separated lead-hour bin edges.",
    )
    parser.add_argument("--sign-eps", type=float, default=0.0)
    parser.add_argument(
        "--magnitude-bins",
        default="0,0.05,0.1,0.2,0.4,1.0",
        help="Comma-separated |y_delta| bins.",
    )
    parser.add_argument("--tail-thresholds", default="0.05,0.1,0.2")
    parser.add_argument("--rolling-window-days", type=int, default=30)
    parser.add_argument("--max-rows", type=int, default=5000)
    return parser.parse_args()


def _load_run_config(run_dir: Path) -> dict:
    config_path = run_dir / "run_config.json"
    if not config_path.exists():
        raise SystemExit(f"Missing run_config.json in {run_dir}")
    with open(config_path, "r", encoding="utf-8") as f:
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
        raise SystemExit(f"No predictions found under {run_dir} for splits={splits}")
    return pd.concat(frames, ignore_index=True)


def _assign_lead_part(
    lead_hours: pd.Series,
    lead_min: float,
    pre_max: float,
    post_max: float,
) -> pd.Series:
    part = np.where(
        (lead_hours >= lead_min) & (lead_hours <= pre_max),
        "pre_168",
        np.where((lead_hours > pre_max) & (lead_hours <= post_max), "post_168", np.nan),
    )
    return pd.Series(part, index=lead_hours.index)


def _sign_labels(values: pd.Series, eps: float) -> pd.Series:
    arr = values.astype(float).to_numpy()
    labels = np.where(np.abs(arr) <= eps, "flat", np.where(arr > 0, "up", "down"))
    return pd.Series(labels, index=values.index)


def _sign_hit_rate(y_true: pd.Series, y_pred: pd.Series, eps: float) -> Tuple[float, int]:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return float("nan"), 0
    s_true = _sign_labels(y_true[mask], eps)
    s_pred = _sign_labels(y_pred[mask], eps)
    hit = (s_true == s_pred).mean()
    return float(hit), int(mask.sum())


def _direction_confusion(
    y_true: pd.Series,
    y_pred: pd.Series,
    eps: float,
) -> pd.DataFrame:
    mask = y_true.notna() & y_pred.notna()
    mask = mask & (y_true.abs() > eps) & (y_pred.abs() > eps)
    if mask.sum() == 0:
        return pd.DataFrame(index=["down", "up"], columns=["down", "up"])
    true_dir = np.where(y_true[mask] > 0, "up", "down")
    pred_dir = np.where(y_pred[mask] > 0, "up", "down")
    ct = pd.crosstab(pd.Series(true_dir, name="true"), pd.Series(pred_dir, name="pred"))
    ct = ct.reindex(index=["down", "up"], columns=["down", "up"], fill_value=0)
    return ct


def _monthly_direction_accuracy(
    df: pd.DataFrame,
    model_col: str,
    eps: float,
) -> pd.DataFrame:
    mask = df["y_delta"].notna() & df[model_col].notna()
    mask = mask & (df["y_delta"].abs() > eps) & (df[model_col].abs() > eps)
    if mask.sum() == 0:
        return pd.DataFrame()
    tmp = df.loc[mask].copy()
    tmp["month"] = tmp["target_issue_day"].dt.to_period("M").astype(str)
    tmp["true_dir"] = np.where(tmp["y_delta"] > 0, "up", "down")
    tmp["pred_dir"] = np.where(tmp[model_col] > 0, "up", "down")
    tmp["hit"] = (tmp["true_dir"] == tmp["pred_dir"]).astype(int)
    pivot = (
        tmp.groupby(["true_dir", "month"])["hit"]
        .mean()
        .reset_index()
        .pivot(index="true_dir", columns="month", values="hit")
    )
    pivot = pivot.reindex(index=["down", "up"])
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)
    return pivot


def _magnitude_bins(value: Optional[str]) -> List[float]:
    if value is None or str(value).strip() == "":
        return [0.0, 0.1, 0.5, 1.0, 999999.0]
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    return [float(p) for p in parts]


def _add_magnitude_bins(df: pd.DataFrame, bins: Sequence[float]) -> pd.DataFrame:
    labels = []
    for i in range(len(bins) - 1):
        lo = bins[i]
        hi = bins[i + 1]
        if hi >= 999998:
            labels.append(f">={lo:g}")
        else:
            labels.append(f"{lo:g}-{hi:g}")
    out = df.copy()
    out["mag_bin"] = pd.cut(df["y_delta"].abs(), bins=bins, labels=labels, right=False, include_lowest=True)
    return out


def _format_float_cols(df: pd.DataFrame, cols: Iterable[str], decimals: int = 4) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(decimals)
    return out


def _table_figure(go, df: pd.DataFrame, title: str, max_rows: int) -> Optional["go.Figure"]:
    if df.empty:
        return None
    df_show = df.copy()
    if len(df_show) > max_rows:
        df_show = df_show.head(max_rows)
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


def _bar_plot(go, df: pd.DataFrame, x: str, y: str, title: str) -> Optional["go.Figure"]:
    if df.empty:
        return None
    fig = go.Figure(data=[go.Bar(x=df[x], y=df[y])])
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _line_plot(go, df: pd.DataFrame, x: str, y: str, title: str) -> Optional["go.Figure"]:
    if df.empty:
        return None
    fig = go.Figure(data=[go.Scatter(x=df[x], y=df[y], mode="lines")])
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _heatmap(go, z: np.ndarray, x: List[str], y: List[str], title: str) -> "go.Figure":
    fig = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale="Blues"))
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _box_plot(go, df: pd.DataFrame, model_cols: List[str], title: str) -> Optional["go.Figure"]:
    if df.empty:
        return None
    fig = go.Figure()
    for col in model_cols:
        if col not in df.columns:
            continue
        err = df[col].astype(float) - df["y_delta"].astype(float)
        fig.add_trace(go.Box(name=col, y=err, boxmean="sd"))
    if not fig.data:
        return None
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _best_model(metrics_df: pd.DataFrame, split: str, part: str) -> Optional[str]:
    sub = metrics_df[(metrics_df["split"] == split) & (metrics_df["lead_part"] == part)]
    if sub.empty:
        return None
    sub = sub.sort_values(["mae", "rmse"])
    return sub["model"].iloc[0]


def _fig_to_html(fig, include_js: bool) -> str:
    if fig is None:
        return "<p>No data available.</p>"
    return fig.to_html(full_html=False, include_plotlyjs="cdn" if include_js else False)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    out_path = args.out_path or (run_dir / "delta_report.html")

    run_config = _load_run_config(run_dir)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    df = _load_predictions(run_dir, splits)

    if "y_delta" not in df.columns:
        raise SystemExit("predictions parquet is missing y_delta")

    pred_cols = _prediction_columns(df)
    if not pred_cols:
        raise SystemExit("no prediction columns found (y_hat_*)")

    df["target_issue_day"] = pd.to_datetime(df["target_issue_day"], errors="coerce").dt.normalize()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["lead_hours"] = pd.to_numeric(df["lead_hours"], errors="coerce")
    df["y_delta"] = pd.to_numeric(df["y_delta"], errors="coerce")
    for col in pred_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["lead_part"] = _assign_lead_part(df["lead_hours"], args.lead_min, args.pre_max, args.post_max)
    df = df[df["lead_part"].notna()].copy()
    if df.empty:
        raise SystemExit("no rows within the requested lead-hour range")

    lead_bins = parse_lead_bins(args.lead_bins)
    df = add_lead_bins(df, lead_bins)

    magnitude_bins = _magnitude_bins(args.magnitude_bins)
    df_mag = _add_magnitude_bins(df, magnitude_bins)

    metrics_rows = []
    for (split, part), group in df.groupby(["split", "lead_part"]):
        for col in pred_cols:
            metrics = regression_metrics(group["y_delta"], group[col])
            metrics_rows.append({"split": split, "lead_part": part, "model": col, **metrics})
    metrics_df = pd.DataFrame(metrics_rows)

    lead_rows = []
    for (split, part, lead_bin), group in df.groupby(["split", "lead_part", "lead_bin"]):
        for col in pred_cols:
            metrics = regression_metrics(group["y_delta"], group[col])
            lead_rows.append(
                {"split": split, "lead_part": part, "lead_bin": str(lead_bin), "model": col, **metrics}
            )
    lead_df = pd.DataFrame(lead_rows)

    sign_rows = []
    for (split, part), group in df.groupby(["split", "lead_part"]):
        for col in pred_cols:
            hit, n = _sign_hit_rate(group["y_delta"], group[col], args.sign_eps)
            sign_rows.append({"split": split, "lead_part": part, "model": col, "sign_hit_rate": hit, "n": n})
    sign_df = pd.DataFrame(sign_rows)

    mag_rows = []
    for (split, part, mag_bin), group in df_mag.groupby(["split", "lead_part", "mag_bin"]):
        for col in pred_cols:
            metrics = regression_metrics(group["y_delta"], group[col])
            mag_rows.append(
                {"split": split, "lead_part": part, "mag_bin": str(mag_bin), "model": col, **metrics}
            )
    mag_df = pd.DataFrame(mag_rows)

    tail_thresholds = [float(p.strip()) for p in args.tail_thresholds.split(",") if p.strip()]

    go = _safe_plotly_import()

    html_parts: List[str] = []
    html_parts.append(f"<h1>Delta Forecast Report: {run_dir.name}</h1>")
    html_parts.append("<h2>Run summary</h2>")
    target_note = run_config.get("target", "y_delta")
    html_parts.append("<ul>")
    html_parts.append(f"<li>Target: {target_note}</li>")
    html_parts.append(f"<li>Models: {', '.join(run_config.get('model', '').split(',')) or run_config.get('model')}</li>")
    html_parts.append(f"<li>Lead range: {args.lead_min:g}–{args.post_max:g} hours (split at {args.pre_max:g})</li>")
    html_parts.append(f"<li>Splits: {', '.join(splits)}</li>")
    html_parts.append("</ul>")

    include_js = True
    parts = [
        ("pre_168", f"Part 1: Lead {args.lead_min:g}–{args.pre_max:g}"),
        ("post_168", f"Part 2: Lead {args.pre_max:g}–{args.post_max:g} (post_168)"),
    ]

    for part_key, part_title in parts:
        html_parts.append(f"<h2>{part_title}</h2>")

        part_metrics = metrics_df[metrics_df["lead_part"] == part_key].copy()
        part_sign = sign_df[sign_df["lead_part"] == part_key].copy()
        part_lead = lead_df[lead_df["lead_part"] == part_key].copy()
        part_mag = mag_df[mag_df["lead_part"] == part_key].copy()

        best_rows = []
        for split in splits:
            best_model = _best_model(metrics_df, split, part_key)
            if best_model is None:
                continue
            best = part_metrics[(part_metrics["split"] == split) & (part_metrics["model"] == best_model)]
            if best.empty:
                continue
            best_row = best.iloc[0].to_dict()
            row = {
                "split": split,
                "best_model": best_model,
                "mae": best_row.get("mae"),
                "rmse": best_row.get("rmse"),
                "bias": best_row.get("bias"),
                "n": best_row.get("n"),
            }
            for baseline in ["y_hat_persistence", "y_hat_ec06", "y_hat_blend"]:
                base = part_metrics[(part_metrics["split"] == split) & (part_metrics["model"] == baseline)]
                if not base.empty:
                    row[f"delta_vs_{baseline}"] = float(row["mae"]) - float(base.iloc[0]["mae"])
                else:
                    row[f"delta_vs_{baseline}"] = np.nan
            best_rows.append(row)

        exec_df = pd.DataFrame(best_rows)
        exec_df = _format_float_cols(
            exec_df,
            ["mae", "rmse", "bias", "delta_vs_y_hat_persistence", "delta_vs_y_hat_ec06", "delta_vs_y_hat_blend"],
        )
        exec_df = exec_df.rename(
            columns={
                "delta_vs_y_hat_persistence": "mae_vs_persistence",
                "delta_vs_y_hat_ec06": "mae_vs_ec06",
                "delta_vs_y_hat_blend": "mae_vs_blend",
            }
        )

        html_parts.append("<h3>Executive summary</h3>")
        fig = _table_figure(go, exec_df, "Best model by split (MAE)", args.max_rows)
        html_parts.append(_fig_to_html(fig, include_js))
        include_js = False

        html_parts.append("<h3>Core accuracy tables</h3>")
        core_df = _format_float_cols(part_metrics, ["mae", "rmse", "bias"])
        fig = _table_figure(go, core_df, "Overall metrics by model", args.max_rows)
        html_parts.append(_fig_to_html(fig, include_js))

        html_parts.append("<h3>Lead-bin accuracy</h3>")
        lead_tbl = _format_float_cols(part_lead, ["mae", "rmse", "bias"])
        fig = _table_figure(go, lead_tbl, "Metrics by lead bin", args.max_rows)
        html_parts.append(_fig_to_html(fig, include_js))

        html_parts.append("<h3>Direction (sign) accuracy</h3>")
        sign_tbl = _format_float_cols(part_sign, ["sign_hit_rate"])
        fig = _table_figure(go, sign_tbl, "Sign hit rate by model", args.max_rows)
        html_parts.append(_fig_to_html(fig, include_js))

        best_model = _best_model(metrics_df, "test" if "test" in splits else splits[0], part_key)
        if best_model is not None:
            part_df = df[(df["lead_part"] == part_key) & (df["split"] == ("test" if "test" in splits else splits[0]))]
            conf = _direction_confusion(part_df["y_delta"], part_df[best_model], args.sign_eps)
            conf = conf.reset_index().rename(columns={"index": "true"})
            fig = _table_figure(go, conf, f"Direction confusion (best model: {best_model})", args.max_rows)
            html_parts.append(_fig_to_html(fig, include_js))

            month_acc = _monthly_direction_accuracy(part_df, best_model, args.sign_eps)
            if not month_acc.empty:
                fig = _heatmap(
                    go,
                    month_acc.to_numpy(),
                    list(month_acc.columns),
                    list(month_acc.index),
                    f"Direction hit rate by month (best model: {best_model})",
                )
                html_parts.append(_fig_to_html(fig, include_js))

        html_parts.append("<h3>Magnitude skill</h3>")
        mag_best = part_mag[part_mag["model"] == best_model] if best_model else part_mag
        mag_best = _format_float_cols(mag_best, ["mae", "rmse", "bias"])
        fig = _table_figure(go, mag_best, "Metrics by |y_delta| bin", args.max_rows)
        html_parts.append(_fig_to_html(fig, include_js))

        if best_model is not None:
            part_df = df[(df["lead_part"] == part_key) & (df["split"] == ("test" if "test" in splits else splits[0]))]
            tail_rows = []
            err = part_df[best_model].astype(float) - part_df["y_delta"].astype(float)
            for t in tail_thresholds:
                mask = err.notna()
                prob = float((err.abs()[mask] > t).mean()) if mask.any() else float("nan")
                tail_rows.append({"threshold": t, "p_abs_error_gt_t": prob})
            tail_df = _format_float_cols(pd.DataFrame(tail_rows), ["threshold", "p_abs_error_gt_t"])
            fig = _bar_plot(go, tail_df, "threshold", "p_abs_error_gt_t", "Tail risk")
            html_parts.append(_fig_to_html(fig, include_js))

        html_parts.append("<h3>Bias and distribution diagnostics</h3>")
        if best_model is not None:
            part_df = df[(df["lead_part"] == part_key) & (df["split"] == ("test" if "test" in splits else splits[0]))]
            bias_rows = []
            for lead_bin, group in part_df.groupby("lead_bin"):
                err = group[best_model].astype(float) - group["y_delta"].astype(float)
                bias_rows.append(
                    {
                        "lead_bin": str(lead_bin),
                        "mean_error": float(err.mean()) if len(err) else np.nan,
                        "median_error": float(err.median()) if len(err) else np.nan,
                        "n": int(err.notna().sum()),
                    }
                )
            bias_df = _format_float_cols(pd.DataFrame(bias_rows), ["mean_error", "median_error"])
            fig = _table_figure(go, bias_df, f"Bias by lead bin (best model: {best_model})", args.max_rows)
            html_parts.append(_fig_to_html(fig, include_js))

        part_df = df[df["lead_part"] == part_key]
        fig = _box_plot(go, part_df, pred_cols, "Error distribution by model")
        html_parts.append(_fig_to_html(fig, include_js))

        html_parts.append("<h3>Stability over time</h3>")
        if best_model is not None:
            part_df = df[(df["lead_part"] == part_key) & (df["split"] == ("test" if "test" in splits else splits[0]))]
            day_rows = []
            for day, group in part_df.groupby("target_issue_day"):
                err = group[best_model].astype(float) - group["y_delta"].astype(float)
                mae = float(err.abs().mean()) if len(err) else np.nan
                day_rows.append({"day": day, "mae": mae})
            day_df = pd.DataFrame(day_rows).sort_values("day")
            if not day_df.empty:
                day_df["rolling_mae"] = day_df["mae"].rolling(args.rolling_window_days, min_periods=1).mean()
                fig = _line_plot(go, day_df, "day", "rolling_mae", "Rolling MAE (best model)")
                html_parts.append(_fig_to_html(fig, include_js))

        html_parts.append("<h3>Sample-day storyboard</h3>")
        sample_links = []
        figures_dir = run_dir / "figures" / "sample_days"
        if figures_dir.exists():
            for split in splits:
                for path in sorted((figures_dir / split).glob("day_*.html")):
                    rel = path.relative_to(run_dir)
                    sample_links.append(f'<li><a href="{rel}">{rel}</a></li>')
        if sample_links:
            html_parts.append("<ul>")
            html_parts.extend(sample_links)
            html_parts.append("</ul>")
        else:
            html_parts.append("<p>No sample-day figures found.</p>")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))

    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
