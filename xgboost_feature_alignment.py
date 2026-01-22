#!/usr/bin/env python
# coding: utf-8

"""Lean EC00/EC06 alignment to build a supervised dataset."""

import argparse
import sys
import pandas as pd
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parent
PAR00Z = BASE_DIR / "historicals" / "volue_residual_load_ec00ens_forecast_DE.parquet"
PAR06Z = BASE_DIR / "EC_output" / "06Z_extended_0_336h_ALL.parquet"
ALIGNED_PARQUET = BASE_DIR / "datasets" / "aligned_ec00_ec06_supervised.parquet"
ALIGNED_COLUMNS = [
    "asof_day",
    "target_issue_day",
    "timestamp",
    "lead_hours",
    "x_ec00_prev00",
    "x_ec06",
    "y_ec00",
]

CLI_DEFAULTS = {
    "par00": PAR00Z,
    "par06": PAR06Z,
    "min_issue_day": "2020-01-01",
    "tz": "Europe/Berlin",
    "horizon_hours": 336,
    "keep_na_features": False,
    "out_parquet": ALIGNED_PARQUET,
    "no_export": False,
}

# Set to True to use DEBUG_DEFAULTS when running without CLI args (e.g., VS Code debug)
USE_DEBUG_DEFAULTS = True
DEBUG_DEFAULTS = {
    **CLI_DEFAULTS,
}


def load_clean_ec00ens(path: Path) -> pd.DataFrame:
    df00 = pd.read_parquet(path)
    df00 = df00[df00["tag"] == "Avg"].copy()
    df00 = df00.rename(columns={"value": "values", "tag": "source"})
    df00 = df00[["timestamp", "values", "issue_date"]].copy()
    df00["source"] = "EC00"

    # convert timestamp to Europe/Rome timezone
    df00["timestamp"] = df00["timestamp"].dt.tz_convert("Europe/Rome")

    # print type of timestamp column
    print(df00["timestamp"].dtype)

    return df00


def load_clean_ec06(path: Path) -> pd.DataFrame:
    df06 = pd.read_parquet(path)
        
    df06["valid_time"] = df06["valid_time"].dt.tz_convert("Europe/Rome")

    if "source" in df06.columns:
        df06 = df06[df06["source"] == "EC06_extended"].copy()
    df06 = df06.rename(
        columns={
            "valid_time": "timestamp",
            "value": "values",
            "issue_time": "issue_date",
        }
    )
    drop_cols = ["anchor_date", "lead_hours"]
    df06 = df06.drop(columns=[c for c in drop_cols if c in df06.columns])
    df06 = df06[["timestamp", "values", "issue_date", "source"]].copy()

    df06["source"] = "EC06_extended"

    print(df06["timestamp"].dtype)
    return df06


def to_local_naive(series: pd.Series, tz: str) -> pd.Series:
    ts = pd.to_datetime(series, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert(tz).dt.tz_localize(None)
    return ts


def normalize_long_df(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    out = df.copy()
    # out["source"] = out["source"].astype(str).str.strip()

    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.tz_localize(None)

    out["timestamp"] = to_local_naive(out["timestamp"], tz)
    out["issue_date"] = to_local_naive(out["issue_date"], tz)
    out["values"] = pd.to_numeric(out["values"], errors="coerce")
    out = out.dropna(subset=["timestamp", "issue_date", "values"]).copy()
    out["issue_day"] = out["issue_date"].dt.normalize()
    return out


def validate_sources(df: pd.DataFrame, required_sources: list) -> None:
    sources = set(df["source"].unique())
    missing = [s for s in required_sources if s not in sources]
    if missing:
        raise ValueError(f"Missing required sources: {missing}")


def deduplicate_keys(df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["source", "issue_day", "timestamp"]
    return df.groupby(key_cols, as_index=False).agg(values=("values", "mean"))


def build_long_df(
    par00: Path,
    par06: Path,
    min_issue_day: str = "2020-01-01",
    tz: str = "Europe/Berlin",
) -> pd.DataFrame:
    df00 = load_clean_ec00ens(par00)
    df06 = load_clean_ec06(par06)
    df = pd.concat([df00, df06], ignore_index=True)
    df = normalize_long_df(df, tz=tz)
    if min_issue_day:
        df = df[df["issue_day"] >= pd.Timestamp(min_issue_day)].copy()
    return df.sort_values(["issue_day", "timestamp"]).reset_index(drop=True)


def build_supervised_dataset(
    df_long: pd.DataFrame,
    horizon_hours: int = 336,
    dropna_features: bool = True,
) -> pd.DataFrame:
    validate_sources(df_long, ["EC00", "EC06_extended"])
    df = deduplicate_keys(df_long)

    ec00 = df[df["source"] == "EC00"][["issue_day", "timestamp", "values"]].rename(
        columns={"values": "x_ec00_prev00"}
    )
    ec06 = df[df["source"] == "EC06_extended"][
        ["issue_day", "timestamp", "values"]
    ].rename(columns={"values": "x_ec06"})
    labels = df[df["source"] == "EC00"][["issue_day", "timestamp", "values"]].rename(
        columns={"issue_day": "target_issue_day", "values": "y_ec00"}
    )
    labels["asof_day"] = labels["target_issue_day"] - pd.Timedelta(days=1)

    dataset = labels.merge(
        ec00.rename(columns={"issue_day": "asof_day"}),
        on=["asof_day", "timestamp"],
        how="left",
    )
    dataset = dataset.merge(
        ec06.rename(columns={"issue_day": "asof_day"}),
        on=["asof_day", "timestamp"],
        how="left",
    )

    target_issue_dt = dataset["target_issue_day"]
    dataset["lead_hours"] = (
        (dataset["timestamp"] - target_issue_dt) / pd.Timedelta(hours=1)
    )
    dataset = dataset[
        (dataset["lead_hours"] >= 0) & (dataset["lead_hours"] < horizon_hours)
    ].copy()

    if dropna_features:
        dataset = dataset.dropna(subset=["x_ec00_prev00", "x_ec06", "y_ec00"]).copy()

    return dataset.sort_values(["target_issue_day", "timestamp"]).reset_index(drop=True)


def save_aligned_parquet(dataset_df: pd.DataFrame, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    aligned = dataset_df[ALIGNED_COLUMNS].copy()
    aligned.to_parquet(out_path, index=False, compression="snappy")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build aligned EC00/EC06 supervised dataset.")
    parser.add_argument("--par00", type=Path, default=CLI_DEFAULTS["par00"], help="EC00 parquet path.")
    parser.add_argument("--par06", type=Path, default=CLI_DEFAULTS["par06"], help="EC06_extended parquet path.")
    parser.add_argument(
        "--min-issue-day",
        default=CLI_DEFAULTS["min_issue_day"],
        help="Minimum issue day (YYYY-MM-DD).",
    )
    parser.add_argument("--tz", default=CLI_DEFAULTS["tz"], help="Timezone for normalization.")
    parser.add_argument(
        "--horizon-hours",
        type=int,
        default=CLI_DEFAULTS["horizon_hours"],
        help="Forecast horizon in hours.",
    )
    parser.add_argument(
        "--keep-na-features",
        action="store_true",
        help="Keep rows with missing features (default drops NaNs).",
    )
    parser.add_argument(
        "--out-parquet",
        type=Path,
        default=CLI_DEFAULTS["out_parquet"],
        help="Output parquet path for aligned dataset.",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Build dataset without writing parquet.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if USE_DEBUG_DEFAULTS and len(sys.argv) == 1:
        args = argparse.Namespace(**DEBUG_DEFAULTS)
    long_df = build_long_df(
        args.par00,
        args.par06,
        min_issue_day=args.min_issue_day,
        tz=args.tz,
    )
    dataset_df = build_supervised_dataset(
        long_df,
        horizon_hours=args.horizon_hours,
        dropna_features=not args.keep_na_features,
    )

    if not args.no_export and args.out_parquet:
        out_path = save_aligned_parquet(dataset_df, args.out_parquet)
        print(f"Saved aligned parquet -> {out_path}")

    print(f"Aligned dataset rows: {len(dataset_df)}")
    print(dataset_df[ALIGNED_COLUMNS].head())


if __name__ == "__main__":
    main()
