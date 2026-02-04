#!/usr/bin/env python
# coding: utf-8

"""Build supervised WK+1 opening-trend dataset using EC00 + EC06_extended.

Target:
  y_trend = opening-session midprice trend on target_day (next trading day).

Features:
  EC00 + EC06_extended forecasts issued on asof_day, aggregated over the
  delivery week of the quoted WK+1 contract on target_day.

This follows:
  - guidelines/ec06_wk1_opening_trend_forecast.md
  - guidelines/ecmwf_alignment_logic.md (issue_day keying, dedupe, tz policy)
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

DEFAULT_PRICE_CSV = BASE_DIR / "datasets" / "prices" / "Ger_WK+1_Orders (Best)_Minute1_20190101_20260130.csv"
DEFAULT_PRICE_SNIPPET_CSV = (
    BASE_DIR / "datasets" / "prices" / "Ger_WK+1_Orders (Best)_Minute1_20190101_20260130_snippet.csv"
)
DEFAULT_EC00_PARQUET = BASE_DIR / "historicals" / "volue_residual_load_ec00ens_forecast_DE.parquet"
DEFAULT_EC06_PARQUET = BASE_DIR / "EC_output" / "06Z_extended_0_336h_ALL.parquet"
DEFAULT_OUT_PARQUET = BASE_DIR / "datasets" / "wk1_opening_trend_supervised.parquet"
DEFAULT_QA_OUT_CSV = BASE_DIR / "datasets" / "wk1_opening_trend_qa.csv"

CLI_DEFAULTS = {
    "price_csv": DEFAULT_PRICE_CSV,
    "ec00_parquet": DEFAULT_EC00_PARQUET,
    "ec06_parquet": DEFAULT_EC06_PARQUET,
    "out_parquet": DEFAULT_OUT_PARQUET,
    "tz": "Europe/Berlin",
    "session_start": "06:00",
    "h_hours": 3.0,
    "min_obs": 30,
    "min_week_hours": 160,
    "drop_ambiguous_prod": True,
    "require_x_trend_prev": False,
    "keep_na_features": False,
    "use_price_snippet": False,
    "no_export": False,
    "qa_out_csv": None,
}

# Set to True to use DEBUG_DEFAULTS when running without CLI args (e.g., VS Code debug)
USE_DEBUG_DEFAULTS = True
DEBUG_DEFAULTS = {
    **CLI_DEFAULTS,
}


PROD_RE = re.compile(r"^Wk(?P<week>\d{2})-(?P<year>\d{2})$")


@dataclass(frozen=True)
class PriceWindowConfig:
    session_start: pd.Timedelta
    window_hours: pd.Timedelta
    min_obs: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build WK+1 opening-trend supervised dataset.")
    parser.add_argument("--price-csv", type=Path, default=CLI_DEFAULTS["price_csv"])
    parser.add_argument("--ec00-parquet", type=Path, default=CLI_DEFAULTS["ec00_parquet"])
    parser.add_argument("--ec06-parquet", type=Path, default=CLI_DEFAULTS["ec06_parquet"])
    parser.add_argument("--out-parquet", type=Path, default=CLI_DEFAULTS["out_parquet"])
    parser.add_argument("--tz", default=CLI_DEFAULTS["tz"], help="Timezone for ECMWF normalization.")
    parser.add_argument("--session-start", default=CLI_DEFAULTS["session_start"], help="Local session start (HH:MM).")
    parser.add_argument("--h-hours", type=float, default=CLI_DEFAULTS["h_hours"], help="Opening window length in hours.")
    parser.add_argument("--min-obs", type=int, default=CLI_DEFAULTS["min_obs"], help="Min midquotes in window.")
    parser.add_argument(
        "--min-week-hours",
        type=int,
        default=CLI_DEFAULTS["min_week_hours"],
        help="Min hourly points in delivery-week slice (per source).",
    )
    parser.add_argument(
        "--drop-ambiguous-prod",
        dest="drop_ambiguous_prod",
        action="store_true",
        default=CLI_DEFAULTS["drop_ambiguous_prod"],
        help="Drop days where multiple prod values appear (default).",
    )
    parser.add_argument(
        "--no-drop-ambiguous-prod",
        dest="drop_ambiguous_prod",
        action="store_false",
        help="Keep days with multiple prod values (uses mode prod).",
    )
    parser.add_argument(
        "--require-x-trend-prev",
        action="store_true",
        default=CLI_DEFAULTS["require_x_trend_prev"],
        help="Drop rows missing x_trend_prev (default keeps).",
    )
    parser.add_argument(
        "--keep-na-features",
        action="store_true",
        default=CLI_DEFAULTS["keep_na_features"],
        help="Keep rows with missing ECMWF features (QA mode).",
    )
    parser.add_argument(
        "--use-price-snippet",
        action="store_true",
        default=CLI_DEFAULTS["use_price_snippet"],
        help="Use the small price snippet CSV for a fast sanity-check.",
    )
    parser.add_argument(
        "--qa-out-csv",
        type=Path,
        default=CLI_DEFAULTS["qa_out_csv"],
        help="Optional path to write ECMWF run QA summary CSV.",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        default=CLI_DEFAULTS["no_export"],
        help="Build dataset without writing parquet.",
    )
    return parser.parse_args()


def _parse_session_start(value: str) -> pd.Timedelta:
    s = str(value).strip()
    if not re.match(r"^\d{1,2}:\d{2}$", s):
        raise ValueError(f"Invalid --session-start '{value}'. Expected HH:MM.")
    hours, minutes = s.split(":")
    h = int(hours)
    m = int(minutes)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Invalid --session-start '{value}'. Expected 00:00..23:59.")
    return pd.Timedelta(hours=h, minutes=m)


def _mode_or_nan(values: pd.Series) -> object:
    s = values.dropna().astype(str)
    if s.empty:
        return np.nan
    counts = s.value_counts()
    return counts.index[0]


def load_price_midquotes(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["index", "prod", "bidPrice", "askPrice"])
    df = df.rename(columns={"index": "ts"}).copy()
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts"]).copy()
    df["bidPrice"] = pd.to_numeric(df["bidPrice"], errors="coerce")
    df["askPrice"] = pd.to_numeric(df["askPrice"], errors="coerce")
    df["mid"] = 0.5 * (df["bidPrice"] + df["askPrice"])
    df["trade_day"] = df["ts"].dt.normalize()
    return df[["trade_day", "ts", "prod", "mid"]].copy()


def compute_daily_prod_stats(df: pd.DataFrame) -> pd.DataFrame:
    prod_stats = (
        df.groupby("trade_day", as_index=False)
        .agg(
            prod_day=("prod", _mode_or_nan),
            n_unique_prods_day=("prod", lambda s: int(pd.Series(s).dropna().nunique())),
        )
        .copy()
    )
    prod_stats["prod_is_ambiguous"] = prod_stats["n_unique_prods_day"] > 1
    return prod_stats


def compute_daily_opening_trend(
    df: pd.DataFrame,
    *,
    cfg: PriceWindowConfig,
) -> pd.DataFrame:
    df_sorted = df.sort_values(["trade_day", "ts"]).copy()

    def per_day(day_df: pd.DataFrame) -> pd.Series:
        day = pd.Timestamp(day_df.name).normalize()
        session_cut = day + cfg.session_start
        cand = day_df[(day_df["ts"] >= session_cut) & day_df["mid"].notna()]
        if cand.empty:
            return pd.Series(
                {"trend_h": np.nan, "window_start": pd.NaT, "window_end": pd.NaT, "n_mid_obs": 0}
            )
        window_start = cand["ts"].iloc[0]
        window_end = window_start + cfg.window_hours
        window = day_df[(day_df["ts"] >= window_start) & (day_df["ts"] < window_end) & day_df["mid"].notna()]
        n_obs = int(len(window))
        if n_obs < cfg.min_obs:
            return pd.Series(
                {"trend_h": np.nan, "window_start": window_start, "window_end": window_end, "n_mid_obs": n_obs}
            )
        mid_first = float(window["mid"].iloc[0])
        mid_last = float(window["mid"].iloc[-1])
        return pd.Series(
            {
                "trend_h": float(mid_last - mid_first),
                "window_start": window_start,
                "window_end": window_end,
                "n_mid_obs": n_obs,
            }
        )

    daily = df_sorted.groupby("trade_day", sort=True).apply(per_day).reset_index().rename(columns={"trade_day": "day"})
    daily = daily.rename(columns={"day": "trade_day"}).copy()
    return daily


def parse_delivery_week(prod: object) -> Tuple[pd.Timestamp, pd.Timestamp]:
    if pd.isna(prod):
        raise ValueError("prod is NaN")
    m = PROD_RE.match(str(prod).strip())
    if not m:
        raise ValueError(f"Invalid prod '{prod}'. Expected format WkWW-YY (e.g., Wk01-21).")
    week = int(m.group("week"))
    year = 2000 + int(m.group("year"))
    start = pd.Timestamp.fromisocalendar(year, week, 1).normalize()
    end = start + pd.Timedelta(days=7)
    return start, end


def _to_local_naive(series: pd.Series, tz: str) -> pd.Series:
    ts = pd.to_datetime(series, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert(tz).dt.tz_localize(None)
    # Force a consistent resolution to avoid pandas concat issues across sources.
    try:
        ts = ts.astype("datetime64[ns]")
    except Exception:
        ts = pd.to_datetime(ts, errors="coerce")
    return ts


def load_ec00_long(path: Path, *, tz: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["timestamp", "values", "tag", "issue_date"])
    df = df[df["tag"] == "Avg"].copy()
    df["source"] = "EC00"
    df = df[["source", "timestamp", "issue_date", "values"]].copy()
    df["timestamp"] = _to_local_naive(df["timestamp"], tz=tz)
    df["issue_date"] = _to_local_naive(df["issue_date"], tz=tz)
    df["values"] = pd.to_numeric(df["values"], errors="coerce")
    df = df.dropna(subset=["timestamp", "issue_date", "values"]).copy()
    df["issue_day"] = df["issue_date"].dt.normalize().astype("datetime64[ns]")
    return df


def load_ec06_long(path: Path, *, tz: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["valid_time", "issue_time", "value", "source"])
    df = df[df["source"] == "EC06_extended"].copy()
    df = df.rename(columns={"valid_time": "timestamp", "issue_time": "issue_date", "value": "values"}).copy()
    df["source"] = "EC06_extended"
    df = df[["source", "timestamp", "issue_date", "values"]].copy()
    df["timestamp"] = _to_local_naive(df["timestamp"], tz=tz)
    df["issue_date"] = _to_local_naive(df["issue_date"], tz=tz)
    df["values"] = pd.to_numeric(df["values"], errors="coerce")
    df = df.dropna(subset=["timestamp", "issue_date", "values"]).copy()
    df["issue_day"] = df["issue_date"].dt.normalize().astype("datetime64[ns]")
    return df


def _week_start(ts: pd.Series) -> pd.Series:
    tsn = pd.to_datetime(ts, errors="coerce")
    day = tsn.dt.normalize()
    return day - pd.to_timedelta(tsn.dt.dayofweek, unit="D")


def ecmwf_run_qa(df_long: pd.DataFrame) -> pd.DataFrame:
    qa = (
        df_long.groupby(["source", "issue_day"], as_index=False)
        .agg(n_distinct_issue_date=("issue_date", lambda s: int(pd.Series(s).nunique())))
        .copy()
    )
    qa["has_multiple_issue_times"] = qa["n_distinct_issue_date"] > 1
    return qa.sort_values(["source", "issue_day"]).reset_index(drop=True)


def deduplicate_long(df_long: pd.DataFrame) -> pd.DataFrame:
    return (
        df_long.groupby(["source", "issue_day", "timestamp"], as_index=False)
        .agg(values=("values", "mean"))
        .sort_values(["source", "issue_day", "timestamp"])
        .reset_index(drop=True)
    )


def week_features(df_long_dedup: pd.DataFrame) -> pd.DataFrame:
    df = df_long_dedup.copy()
    df["week_start"] = _week_start(df["timestamp"])
    agg = (
        df.groupby(["source", "issue_day", "week_start"], as_index=False)
        .agg(
            wk_mean=("values", "mean"),
            wk_min=("values", "min"),
            wk_max=("values", "max"),
            wk_std=("values", "std"),
            n_hours=("values", "size"),
        )
        .copy()
    )
    return agg


def spread_week_features(df_long_dedup: pd.DataFrame) -> pd.DataFrame:
    ec00 = df_long_dedup[df_long_dedup["source"] == "EC00"][["issue_day", "timestamp", "values"]].rename(
        columns={"values": "ec00"}
    )
    ec06 = df_long_dedup[df_long_dedup["source"] == "EC06_extended"][["issue_day", "timestamp", "values"]].rename(
        columns={"values": "ec06"}
    )
    merged = ec00.merge(ec06, on=["issue_day", "timestamp"], how="inner")
    if merged.empty:
        return pd.DataFrame(columns=["issue_day", "week_start", "spread_wk_std", "n_spread_wk_hours"])
    merged["spread"] = merged["ec06"].astype(float) - merged["ec00"].astype(float)
    merged["week_start"] = _week_start(merged["timestamp"])
    agg = (
        merged.groupby(["issue_day", "week_start"], as_index=False)
        .agg(spread_wk_std=("spread", "std"), n_spread_wk_hours=("spread", "size"))
        .copy()
    )
    return agg


def _print_summary(title: str, values: Dict[str, object]) -> None:
    items = ", ".join([f"{k}={v}" for k, v in values.items()])
    print(f"[wk1_trend] {title}: {items}")


def main() -> None:
    args = parse_args()
    if USE_DEBUG_DEFAULTS and len(sys.argv) == 1:
        args = argparse.Namespace(**DEBUG_DEFAULTS)

    price_path = DEFAULT_PRICE_SNIPPET_CSV if args.use_price_snippet else args.price_csv
    cfg = PriceWindowConfig(
        session_start=_parse_session_start(args.session_start),
        window_hours=pd.Timedelta(hours=float(args.h_hours)),
        min_obs=int(args.min_obs),
    )

    _print_summary("inputs", {"price_csv": str(price_path), "ec00": str(args.ec00_parquet), "ec06": str(args.ec06_parquet)})

    price_df = load_price_midquotes(price_path)
    _print_summary("price_rows", {"rows": len(price_df), "days": int(price_df["trade_day"].nunique())})

    prod_stats = compute_daily_prod_stats(price_df)
    daily_trend = compute_daily_opening_trend(price_df, cfg=cfg)
    daily = daily_trend.merge(prod_stats, on="trade_day", how="left")

    n_before = len(daily)
    daily = daily[daily["trend_h"].notna()].copy()
    _print_summary("daily_trend_kept", {"kept_days": len(daily), "dropped_days": n_before - len(daily)})

    if args.drop_ambiguous_prod:
        n0 = len(daily)
        daily = daily[~daily["prod_is_ambiguous"].fillna(False)].copy()
        _print_summary("drop_ambiguous_prod", {"kept_days": len(daily), "dropped_days": n0 - len(daily)})

    # Build asof -> target mapping (fixed initial schedule: asof Mon-Thu, target Tue-Fri).
    daily_idx = daily.set_index("trade_day").sort_index()
    events = pd.DataFrame({"asof_day": daily_idx.index})
    events["target_day"] = events["asof_day"] + pd.Timedelta(days=1)
    events = events[events["asof_day"].dt.dayofweek.isin([0, 1, 2, 3])].copy()
    events = events[events["target_day"].dt.dayofweek.isin([1, 2, 3, 4])].copy()

    asof_cols = ["trend_h", "window_start", "window_end", "n_mid_obs"]
    target_cols = asof_cols + ["prod_day", "n_unique_prods_day", "prod_is_ambiguous"]

    events = events.merge(
        daily_idx[asof_cols].rename(
            columns={
                "trend_h": "x_trend_prev",
                "window_start": "window_start_asof",
                "window_end": "window_end_asof",
                "n_mid_obs": "n_mid_obs_asof",
            }
        ),
        left_on="asof_day",
        right_index=True,
        how="left",
    )
    events = events.merge(
        daily_idx[target_cols].rename(
            columns={
                "trend_h": "y_trend",
                "window_start": "window_start_target",
                "window_end": "window_end_target",
                "n_mid_obs": "n_mid_obs_target",
                "prod_day": "prod",
                "n_unique_prods_day": "n_unique_prods_target",
                "prod_is_ambiguous": "prod_is_ambiguous_target",
            }
        ),
        left_on="target_day",
        right_index=True,
        how="left",
    )

    n0 = len(events)
    events = events[events["y_trend"].notna()].copy()
    _print_summary("events_with_label", {"rows": len(events), "dropped": n0 - len(events)})

    if args.require_x_trend_prev:
        n1 = len(events)
        events = events[events["x_trend_prev"].notna()].copy()
        _print_summary("require_x_trend_prev", {"rows": len(events), "dropped": n1 - len(events)})

    # Parse delivery weeks from prod (ties to what is quoted).
    delivery_starts = []
    delivery_ends = []
    bad_prod = 0
    for prod in events["prod"].tolist():
        try:
            start, end = parse_delivery_week(prod)
        except Exception:
            start, end = (pd.NaT, pd.NaT)
            bad_prod += 1
        delivery_starts.append(start)
        delivery_ends.append(end)
    events["delivery_week_start"] = pd.to_datetime(pd.Series(delivery_starts, index=events.index), errors="coerce")
    events["delivery_week_end"] = pd.to_datetime(pd.Series(delivery_ends, index=events.index), errors="coerce")
    if bad_prod:
        _print_summary("bad_prod", {"rows_with_bad_prod": bad_prod})
    events = events.dropna(subset=["delivery_week_start", "delivery_week_end"]).copy()

    # Calendar features
    events["target_dow"] = events["target_day"].dt.dayofweek.astype("Int64")
    events["target_month"] = events["target_day"].dt.month.astype("Int64")
    events["days_to_delivery"] = (events["delivery_week_start"] - events["target_day"]).dt.days.astype("Int64")

    if not events.empty:
        # Load ECMWF long tables, filtered to the relevant issue_day and timestamp range.
        min_asof = pd.Timestamp(events["asof_day"].min()).normalize()
        max_asof = pd.Timestamp(events["asof_day"].max()).normalize()
        min_week_start = pd.Timestamp(events["delivery_week_start"].min()).normalize()
        max_week_end = pd.Timestamp(events["delivery_week_end"].max()).normalize()
        _print_summary(
            "ecmwf_filter",
            {
                "issue_day_min": min_asof.date().isoformat(),
                "issue_day_max": max_asof.date().isoformat(),
                "ts_min": min_week_start.date().isoformat(),
                "ts_max": max_week_end.date().isoformat(),
            },
        )

        ec00 = load_ec00_long(args.ec00_parquet, tz=args.tz)
        ec06 = load_ec06_long(args.ec06_parquet, tz=args.tz)
        long_df = pd.concat([ec00, ec06], ignore_index=True)

        qa_df = ecmwf_run_qa(long_df)
        multi = qa_df[qa_df["has_multiple_issue_times"]]
        _print_summary(
            "ecmwf_run_qa",
            {
                "issue_days": int(qa_df["issue_day"].nunique()),
                "days_with_multiple_issue_times": int(multi["issue_day"].nunique()),
            },
        )
        if args.qa_out_csv:
            out_path = Path(args.qa_out_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            qa_df.to_csv(out_path, index=False)
            _print_summary("qa_written", {"path": str(out_path)})

        # Filter to relevant range for features.
        long_df = long_df[(long_df["issue_day"] >= min_asof) & (long_df["issue_day"] <= max_asof)].copy()
        long_df = long_df[(long_df["timestamp"] >= min_week_start) & (long_df["timestamp"] < max_week_end)].copy()
        _print_summary("ecmwf_long_filtered", {"rows": len(long_df)})

        long_dedup = deduplicate_long(long_df)
        _print_summary("ecmwf_long_dedup", {"rows": len(long_dedup)})

        wk = week_features(long_dedup)
        ec00_wk = wk[wk["source"] == "EC00"].copy()
        ec06_wk = wk[wk["source"] == "EC06_extended"].copy()

        ec00_wk = ec00_wk.rename(
            columns={
                "wk_mean": "ec00_wk_mean",
                "wk_min": "ec00_wk_min",
                "wk_max": "ec00_wk_max",
                "wk_std": "ec00_wk_std",
                "n_hours": "n_ec00_wk_hours",
            }
        )
        ec06_wk = ec06_wk.rename(
            columns={
                "wk_mean": "ec06_wk_mean",
                "wk_min": "ec06_wk_min",
                "wk_max": "ec06_wk_max",
                "wk_std": "ec06_wk_std",
                "n_hours": "n_ec06_wk_hours",
            }
        )

        spread_wk = spread_week_features(long_dedup)

        events = events.merge(
            ec00_wk[["issue_day", "week_start", "ec00_wk_mean", "ec00_wk_min", "ec00_wk_max", "ec00_wk_std", "n_ec00_wk_hours"]],
            left_on=["asof_day", "delivery_week_start"],
            right_on=["issue_day", "week_start"],
            how="left",
        ).drop(columns=["issue_day", "week_start"])
        events = events.merge(
            ec06_wk[["issue_day", "week_start", "ec06_wk_mean", "ec06_wk_min", "ec06_wk_max", "ec06_wk_std", "n_ec06_wk_hours"]],
            left_on=["asof_day", "delivery_week_start"],
            right_on=["issue_day", "week_start"],
            how="left",
        ).drop(columns=["issue_day", "week_start"])
        events = events.merge(
            spread_wk,
            left_on=["asof_day", "delivery_week_start"],
            right_on=["issue_day", "week_start"],
            how="left",
        ).drop(columns=["issue_day", "week_start"])

        events["spread_wk_mean"] = events["ec06_wk_mean"].astype(float) - events["ec00_wk_mean"].astype(float)

        # Coverage enforcement (DST-safe): require enough hours for each source and spread intersection.
        if not args.keep_na_features:
            n2 = len(events)
            need_cols = ["n_ec00_wk_hours", "n_ec06_wk_hours", "n_spread_wk_hours"]
            for c in need_cols:
                if c not in events.columns:
                    events[c] = np.nan
            mask = (
                (pd.to_numeric(events["n_ec00_wk_hours"], errors="coerce") >= args.min_week_hours)
                & (pd.to_numeric(events["n_ec06_wk_hours"], errors="coerce") >= args.min_week_hours)
                & (pd.to_numeric(events["n_spread_wk_hours"], errors="coerce") >= args.min_week_hours)
            )
            events = events[mask].copy()
            _print_summary("coverage_filter", {"rows": len(events), "dropped": n2 - len(events)})

    # Contract checks (even if empty)
    if not events.empty:
        expected = events["asof_day"] + pd.Timedelta(days=1)
        mismatch = events["target_day"] != expected
        if mismatch.any():
            raise ValueError("Found rows where target_day != asof_day + 1 day.")

    out_cols = [
        "asof_day",
        "target_day",
        "prod",
        "delivery_week_start",
        "delivery_week_end",
        "y_trend",
        "x_trend_prev",
        "window_start_target",
        "window_end_target",
        "n_mid_obs_target",
        "window_start_asof",
        "window_end_asof",
        "n_mid_obs_asof",
        "ec00_wk_mean",
        "ec00_wk_min",
        "ec00_wk_max",
        "ec00_wk_std",
        "n_ec00_wk_hours",
        "ec06_wk_mean",
        "ec06_wk_min",
        "ec06_wk_max",
        "ec06_wk_std",
        "n_ec06_wk_hours",
        "spread_wk_mean",
        "spread_wk_std",
        "n_spread_wk_hours",
        "target_dow",
        "target_month",
        "days_to_delivery",
    ]
    for col in out_cols:
        if col not in events.columns:
            events[col] = np.nan
    out_df = events[out_cols].sort_values(["target_day"]).reset_index(drop=True)

    _print_summary("final", {"rows": len(out_df), "cols": len(out_df.columns)})

    if not args.no_export and args.out_parquet:
        out_path = Path(args.out_parquet)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(out_path, index=False, compression="snappy")
        _print_summary("written", {"path": str(out_path)})


if __name__ == "__main__":
    main()
