#!/usr/bin/env python
# coding: utf-8

"""Compute EC00/EC06 delta correlations for forecast outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from a2a_eval import add_lead_bins, add_lead_regime, parse_lead_bins


DEFAULT_DATASET = Path("datasets") / "aligned_ec00_ec06_supervised.parquet"
DEFAULT_RUN_DIR = Path("artifacts") / "run_001"
DEFAULT_LEAD_BINS = "0,24,72,168,336,720,999999"

KEY_COLS = ["asof_day", "target_issue_day", "timestamp", "lead_hours"]
FEATURE_COLS = ["x_ec00_prev00", "x_ec06"]
TRUE_COLS = ["y_ec00"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Delta correlation analysis for EC00/EC06.")
    parser.add_argument("--dataset-parquet", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--splits",
        default="val,test",
        help="Comma-separated splits to load (val,test).",
    )
    parser.add_argument(
        "--lead-bins",
        default=DEFAULT_LEAD_BINS,
        help="Comma-separated lead-hour bin edges.",
    )
    parser.add_argument(
        "--lead-regime-threshold",
        type=float,
        default=168.0,
        help="Lead-hour threshold for lead_regime.",
    )
    parser.add_argument(
        "--include-forecast-minus-ec06",
        action="store_true",
        help="Also compute delta_hat_ec00_minus_ec06prev and correlations.",
    )
    parser.add_argument(
        "--include-asof",
        action="store_true",
        help="Also process predictions_asof_*.parquet files (deltas only if y_ec00 missing).",
    )
    parser.add_argument(
        "--save-joined",
        action="store_true",
        default=True,
        help="Save predictions_*_with_features.parquet after joining (default: True).",
    )
    return parser.parse_args()


def _normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["asof_day"] = pd.to_datetime(out["asof_day"], errors="coerce").dt.normalize()
    out["target_issue_day"] = pd.to_datetime(out["target_issue_day"], errors="coerce").dt.normalize()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    return out


def _prediction_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("y_hat_")]


def _check_duplicates(df: pd.DataFrame, keys: List[str], label: str) -> None:
    dupes = df.duplicated(keys).sum()
    if dupes > 0:
        print(f"Warning: {label} has {dupes} duplicate key rows on {keys}.")


def _combine_sup_columns(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        sup_col = f"{col}_sup"
        if sup_col in out.columns:
            if col in out.columns:
                out[col] = out[col].combine_first(out[sup_col])
            else:
                out[col] = out[sup_col]
            out = out.drop(columns=[sup_col])
    return out


def _join_features(
    pred_df: pd.DataFrame, supervised_df: pd.DataFrame, *, keys: List[str]
) -> Tuple[pd.DataFrame, bool]:
    needs_join = any(c not in pred_df.columns for c in (FEATURE_COLS + TRUE_COLS))
    if not needs_join:
        return pred_df, False

    sup_cols = list(dict.fromkeys(keys + FEATURE_COLS + TRUE_COLS))
    sup_small = supervised_df[sup_cols].copy()

    _check_duplicates(pred_df, keys, "predictions")
    _check_duplicates(sup_small, keys, "supervised")

    merged = pred_df.merge(sup_small, on=keys, how="left", suffixes=("", "_sup"), indicator=True)
    merge_counts = merged["_merge"].value_counts(dropna=False).to_dict()
    print(f"Join indicator counts: {merge_counts}")
    merged = merged.drop(columns=["_merge"])
    merged = _combine_sup_columns(merged, FEATURE_COLS + TRUE_COLS)
    return merged, True


def _compute_corr(a: pd.Series, b: pd.Series) -> Dict[str, float]:
    mask = a.notna() & b.notna()
    if mask.sum() == 0:
        return {"corr_pearson": np.nan, "corr_spearman": np.nan, "n": 0}
    a_m = a[mask].astype(float)
    b_m = b[mask].astype(float)
    finite_mask = np.isfinite(a_m) & np.isfinite(b_m)
    if finite_mask.sum() == 0:
        return {"corr_pearson": np.nan, "corr_spearman": np.nan, "n": 0}
    a_f = a_m[finite_mask]
    b_f = b_m[finite_mask]
    return {
        "corr_pearson": float(a_f.corr(b_f, method="pearson")),
        "corr_spearman": float(a_f.corr(b_f, method="spearman")),
        "n": int(finite_mask.sum()),
    }


def _add_deltas(df: pd.DataFrame, pred_cols: List[str], include_hat_minus_ec06: bool) -> pd.DataFrame:
    out = df.copy()
    if "y_ec00" in out.columns:
        out["delta_true_ec00"] = out["y_ec00"] - out["x_ec00_prev00"]
        out["delta_ec06_minus_prev00"] = out["x_ec06"] - out["x_ec00_prev00"]

    for col in pred_cols:
        suffix = col.replace("y_hat_", "")
        out[f"delta_hat_ec00_vs_prev00__{suffix}"] = out[col] - out["x_ec00_prev00"]
        if include_hat_minus_ec06:
            out[f"delta_hat_ec00_minus_ec06prev__{suffix}"] = out[col] - out["x_ec06"]

    return out


def _correlation_rows(
    df: pd.DataFrame,
    *,
    run_name: str,
    split_name: str,
    pred_cols: List[str],
    include_hat_minus_ec06: bool,
) -> List[Dict]:
    rows: List[Dict] = []

    has_true = "delta_true_ec00" in df.columns and df["delta_true_ec00"].notna().any()
    if not has_true:
        return rows

    pair_specs: List[Tuple[str, str, str, str]] = []
    pair_specs.append((
        "baseline",
        "true_vs_ec06_minus_prev00",
        "delta_true_ec00",
        "delta_ec06_minus_prev00",
    ))

    for col in pred_cols:
        suffix = col.replace("y_hat_", "")
        pair_specs.append((
            suffix,
            f"true_vs_hat_prev00__{suffix}",
            "delta_true_ec00",
            f"delta_hat_ec00_vs_prev00__{suffix}",
        ))
        if include_hat_minus_ec06:
            pair_specs.append((
                suffix,
                f"ec06_minus_prev00_vs_hat_minus_ec06prev__{suffix}",
                "delta_ec06_minus_prev00",
                f"delta_hat_ec00_minus_ec06prev__{suffix}",
            ))

    def _append_rows(group_df: pd.DataFrame, grouping: str, group_value: str) -> None:
        for model, pair_name, col_a, col_b in pair_specs:
            if col_a not in group_df.columns or col_b not in group_df.columns:
                continue
            stats = _compute_corr(group_df[col_a], group_df[col_b])
            rows.append(
                {
                    "run": run_name,
                    "split": split_name,
                    "grouping": grouping,
                    "group_value": group_value,
                    "model": model,
                    "pair_name": pair_name,
                    **stats,
                }
            )

    _append_rows(df, "overall", "all")

    if "lead_bin" in df.columns:
        for lead_bin, group in df.groupby("lead_bin"):
            if pd.isna(lead_bin):
                continue
            _append_rows(group, "lead_bin", str(lead_bin))

    if "lead_regime" in df.columns:
        for lead_regime, group in df.groupby("lead_regime"):
            if pd.isna(lead_regime):
                continue
            _append_rows(group, "lead_regime", str(lead_regime))

    return rows


def _process_predictions_file(
    pred_path: Path,
    supervised_df: pd.DataFrame,
    *,
    run_name: str,
    split_name: str,
    out_dir: Path,
    lead_bins: List[float],
    lead_regime_threshold: float,
    include_hat_minus_ec06: bool,
    save_joined: bool,
) -> Tuple[Optional[Path], List[Dict]]:
    pred_df = pd.read_parquet(pred_path)
    pred_df = _normalize_dates(pred_df)

    merged_df, did_join = _join_features(pred_df, supervised_df, keys=KEY_COLS)
    if did_join and save_joined:
        join_out = out_dir / f"{pred_path.stem}_with_features.parquet"
        merged_df.to_parquet(join_out, index=False)

    pred_cols = _prediction_columns(merged_df)
    if not pred_cols:
        print(f"No prediction columns found in {pred_path}")
        return None, []

    merged_df = _add_deltas(merged_df, pred_cols, include_hat_minus_ec06)
    merged_df = add_lead_bins(merged_df, lead_bins)
    merged_df = add_lead_regime(merged_df, threshold_hours=lead_regime_threshold)

    delta_cols = [
        "delta_true_ec00",
        "delta_ec06_minus_prev00",
    ]
    if "delta_true_ec00" not in merged_df.columns:
        delta_cols = [c for c in delta_cols if c in merged_df.columns]

    for col in pred_cols:
        suffix = col.replace("y_hat_", "")
        delta_cols.append(f"delta_hat_ec00_vs_prev00__{suffix}")
        if include_hat_minus_ec06:
            delta_cols.append(f"delta_hat_ec00_minus_ec06prev__{suffix}")

    delta_table = merged_df[
        KEY_COLS + ["lead_bin", "lead_regime"] + delta_cols
    ].copy()
    delta_table["run"] = run_name
    delta_table["split"] = split_name

    delta_path = out_dir / f"delta_table_{split_name}.parquet"
    delta_table.to_parquet(delta_path, index=False)

    corr_rows = _correlation_rows(
        merged_df,
        run_name=run_name,
        split_name=split_name,
        pred_cols=pred_cols,
        include_hat_minus_ec06=include_hat_minus_ec06,
    )

    return delta_path, corr_rows


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or args.run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    supervised_df = pd.read_parquet(args.dataset_parquet)
    supervised_df = _normalize_dates(supervised_df)

    lead_bins = parse_lead_bins(args.lead_bins)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    run_name = args.run_dir.name

    all_corr_rows: List[Dict] = []
    processed_any = False

    for split in splits:
        pred_path = args.run_dir / f"predictions_{split}.parquet"
        if not pred_path.exists():
            print(f"Skipping missing predictions file: {pred_path}")
            continue

        processed_any = True
        _, corr_rows = _process_predictions_file(
            pred_path,
            supervised_df,
            run_name=run_name,
            split_name=split,
            out_dir=out_dir,
            lead_bins=lead_bins,
            lead_regime_threshold=args.lead_regime_threshold,
            include_hat_minus_ec06=args.include_forecast_minus_ec06,
            save_joined=args.save_joined,
        )
        all_corr_rows.extend(corr_rows)

    if args.include_asof:
        for pred_path in sorted(args.run_dir.glob("predictions_asof_*.parquet")):
            processed_any = True
            split_name = pred_path.stem.replace("predictions_", "")
            _, corr_rows = _process_predictions_file(
                pred_path,
                supervised_df,
                run_name=run_name,
                split_name=split_name,
                out_dir=out_dir,
                lead_bins=lead_bins,
                lead_regime_threshold=args.lead_regime_threshold,
                include_hat_minus_ec06=args.include_forecast_minus_ec06,
                save_joined=args.save_joined,
            )
            all_corr_rows.extend(corr_rows)

    if not processed_any:
        raise SystemExit(f"No predictions files found in {args.run_dir}")

    if all_corr_rows:
        corr_df = pd.DataFrame(all_corr_rows)
        corr_path = out_dir / "delta_correlations.csv"
        corr_df.to_csv(corr_path, index=False)
        print(f"Wrote {corr_path}")
    else:
        print("No correlation rows computed (missing y_ec00?).")


if __name__ == "__main__":
    main()
