# --- code cell ---
import pandas as pd
from pathlib import Path
from typing import Iterable, Union

def to_cest(df: pd.DataFrame, cols=("valid_time", "issue_time")) -> pd.DataFrame:
    """Convert given datetime columns from UTC to Europe/Berlin (CET/CEST)."""
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        s = pd.to_datetime(out[c], errors="coerce")  # parse to datetime
        # If tz-naive, assume current data is UTC; if tz-aware, normalize to UTC first.
        if s.dt.tz is None:
            s = s.dt.tz_localize("UTC")
        else:
            s = s.dt.tz_convert("UTC")
        # Convert to Europe/Berlin (handles CET/CEST automatically)
        out[c] = s.dt.tz_convert("Europe/Berlin")
    return out

def process_parquet(
    paths: Union[str, Path, Iterable[Union[str, Path]]],
    out_dir: Union[str, Path, None] = None,
    suffix: str = "_CEST.parquet",
    columns=("valid_time", "issue_time"),
):
    """
    Convert time zone of columns from UTC to Europe/Berlin for one or many parquet files.
    Saves new parquet files with a suffix or into out_dir.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]

    for p in paths:
        p = Path(p)
        df = pd.read_parquet(p)
        df2 = to_cest(df, cols=columns)

        if out_dir:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / (p.stem + suffix)
        else:
            out_path = p.with_name(p.stem + suffix)

        df2.to_parquet(out_path, index=False)
        print(f"✓ Converted {p.name} → {out_path.name}")

# 3) Whole folder (all .parquet)
folder = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06")
process_parquet(list(folder.glob("*.parquet")))


# --- code cell ---
import pandas as pd
from pathlib import Path
from typing import Iterable, Union

def parquet_to_csv(
    paths: Union[str, Path, Iterable[Union[str, Path]]],
    out_dir: Union[str, Path, None] = None,
    tz_cols = ("valid_time", "issue_time"),
    chunksize: int | None = None,   # e.g., 1_000_000 for huge files
    suffix: str = ".csv",
):
    """
    Convert one or many parquet files to CSV, preserving timezone info on datetime columns
    (no extra *_str columns added).
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    for p in paths:
        p = Path(p)
        df = pd.read_parquet(p)

        # Ensure tz-aware dtype stays tz-aware; if naive, assume Europe/Berlin (CEST/CET)
        for c in tz_cols:
            if c in df.columns:
                s = pd.to_datetime(df[c], errors="coerce")
                if s.dt.tz is None:
                    s = s.dt.tz_localize("Europe/Berlin")
                df[c] = s

        out_path = (out_dir / (p.stem + suffix)) if out_dir else p.with_suffix(suffix)

        # Write CSV (chunked if requested)
        if chunksize:
            df.to_csv(out_path, index=False, chunksize=chunksize, encoding="utf-8")
        else:
            df.to_csv(out_path, index=False, encoding="utf-8")

        print(f"✓ Saved CSV: {out_path}")

# 3) Whole folder to a separate CSV folder
in_folder  = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06")
out_folder = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\csv_preview")
parquet_to_csv(list(in_folder.glob("*.parquet")), out_dir=out_folder, chunksize=1_000_000)


# --- code cell ---
import pandas as pd
from pathlib import Path

# === CONFIG ===
IN_DIR  = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet")
OUT_DIR = IN_DIR / "renamed"   # change to None to overwrite in place
RECURSIVE = False              # set True if you want to include subfolders

# Your requested renames
RENAME_MAP = {
    "issue_time": "issue_date",
    "valid_time": "timestamp",
    "values":     "value",
}

# === RUN ===
files = list((IN_DIR.rglob("*.parquet") if RECURSIVE else IN_DIR.glob("*.parquet")))
if not files:
    print("No .parquet files found in:", IN_DIR)
else:
    if OUT_DIR is not None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    for p in files:
        df = pd.read_parquet(p)

        # Only rename columns that exist in this file
        present = {old: new for old, new in RENAME_MAP.items() if old in df.columns}
        if not present:
            print(f"- {p.name}: no matching columns to rename, skipped.")
            continue

        df = df.rename(columns=present)

        # Decide output path
        if OUT_DIR is None:
            # Overwrite in place (writes to temp first, then replace)
            tmp = p.with_suffix(".tmp.parquet")
            df.to_parquet(tmp, index=False)
            tmp.replace(p)
            out_path = p
        else:
            out_path = (OUT_DIR / p.name)
            df.to_parquet(out_path, index=False)

        print(f"✓ {p.name}: {present} → saved to {out_path}")

    print("Done.")


# --- code cell ---
import pandas as pd
from pathlib import Path

# === CONFIG ===
IN_DIR   = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed")
OUT_DIR  = IN_DIR / "csv_renamed"   # where CSVs will be saved
RECURSIVE = False                   # set True to include subfolders

# Rename mapping (exactly as you asked)
RENAME_MAP = {
    "issue_time": "issue_date",
    "valid_time": "timestamp",
    "values":     "value",
}

# Optional: order columns in output CSVs (put here the ones you care about first)
PREFERRED_ORDER = ["issue_date", "timestamp", "lead_hours", "value", "source", "creation_date", "tag"]

# === RUN ===
files = list((IN_DIR.rglob("*.parquet") if RECURSIVE else IN_DIR.glob("*.parquet")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not files:
    print(f"No .parquet files found in: {IN_DIR}")
else:
    for p in files:
        df = pd.read_parquet(p)

        # Rename only the columns that exist
        present_map = {old: new for old, new in RENAME_MAP.items() if old in df.columns}
        df = df.rename(columns=present_map)

        # Apply preferred column order (keep any others at the end)
        ordered_cols = [c for c in PREFERRED_ORDER if c in df.columns]
        remaining    = [c for c in df.columns if c not in ordered_cols]
        df = df[ordered_cols + remaining] if ordered_cols else df

        # Save as CSV with the same base name
        out_csv = OUT_DIR / (p.stem + ".csv")
        df.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"✓ {p.name} → {out_csv.name}  (renamed: {present_map if present_map else 'none'})")

    print(f"Done. CSVs saved in: {OUT_DIR}")


# --- markdown ---
# Data Splitting


# --- code cell ---
pip install neuralforecast==3.1.2 matplotlib pandas numpy


# --- code cell ---
import pandas as pd
from pathlib import Path

# === Your folders ===
PATH_06Z = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet")  # 11 files
PATH_00Z = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec00")               # 4 files

def _standardize(df: pd.DataFrame, label: str) -> pd.DataFrame:
    # Expect columns already renamed: timestamp, value, (optional) issue_date
    if not {"timestamp","value"}.issubset(df.columns):
        raise ValueError(f"Missing required columns in file: {list(df.columns)}")

    out = pd.DataFrame({
        "ds": pd.to_datetime(df["timestamp"], errors="coerce"),  # keep tz as-is (CEST/CET)
        "y":  pd.to_numeric(df["value"], errors="coerce")
    })
    out["unique_id"] = "total"
    if "issue_date" in df.columns:
        out["issue_date"] = pd.to_datetime(df["issue_date"], errors="coerce")  # keep tz as-is
    out["source"] = label
    out = out.dropna(subset=["ds","y"]).sort_values("ds").reset_index(drop=True)
    return out[["unique_id","ds","y","source","issue_date"]] if "issue_date" in out.columns else out[["unique_id","ds","y","source"]]

def _load_folder(folder: Path, label: str) -> pd.DataFrame:
    parts = []
    for p in sorted(folder.glob("*.parquet")):
        try:
            df = pd.read_parquet(p)
            parts.append(_standardize(df, label))
            print(f"✓ Loaded {label}: {p.name} ({len(parts[-1])} rows)")
        except Exception as e:
            print(f"[SKIP] {p.name}: {e}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["unique_id","ds","y","source"])

d06 = _load_folder(PATH_06Z, "EC06")
d00 = _load_folder(PATH_00Z, "EC00")

# Combine (dedupe by timestamp)
dall = pd.concat([d06, d00], ignore_index=True)
dall = dall.drop_duplicates(subset=["unique_id","ds"]).sort_values("ds").reset_index(drop=True)

print("Rows 06Z:", len(d06), " | range:", d06["ds"].min(), "→", d06["ds"].max() if not d06.empty else None)
print("Rows 00Z:", len(d00), " | range:", d00["ds"].min(), "→", d00["ds"].max() if not d00.empty else None)
print("Rows ALL:", len(dall), " | range:", dall["ds"].min(), "→", dall["ds"].max() if not dall.empty else None)


# --- code cell ---
import pandas as pd
from pathlib import Path

# === your folders ===
PATH_06Z = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet")
PATH_00Z = Path(r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec00")

def _pick_time_and_value_cols(cols: list[str]) -> tuple[str, str]:
    """Return (time_col, value_col) given whatever schema the file has."""
    lower = {c.lower(): c for c in cols}

    # Accept new unified schema first
    if "timestamp" in lower and "value" in lower:
        return lower["timestamp"], lower["value"]

    # Accept original extended schema
    if "valid_time" in lower and "value" in lower:
        return lower["valid_time"], lower["value"]

    # Accept raw 00Z schema (before you renamed values->value)
    if "timestamp" in lower and "values" in lower:
        return lower["timestamp"], lower["values"]

    raise ValueError(f"Could not find a (time,value) pair in columns: {cols}")

def _standardize_to_panel(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Map whatever we find to NHITS format: unique_id, ds, y (+ optional issue_date)."""
    tcol, vcol = _pick_time_and_value_cols(list(df.columns))

    out = pd.DataFrame({
        "ds": pd.to_datetime(df[tcol], errors="coerce"),   # keep tz as-is (CEST/CET or UTC)
        "y":  pd.to_numeric(df[vcol], errors="coerce"),
    })
    out["unique_id"] = "total"
    # Optional metadata: accept either issue_date or issue_time if present
    for meta in ("issue_date", "issue_time"):
        if meta in df.columns:
            out["issue_date"] = pd.to_datetime(df[meta], errors="coerce")
            break
    out["source"] = label

    out = out.dropna(subset=["ds","y"]).sort_values("ds").reset_index(drop=True)
    return out[["unique_id","ds","y","source","issue_date"]] if "issue_date" in out.columns else out[["unique_id","ds","y","source"]]

def _load_folder(folder: Path, label: str) -> pd.DataFrame:
    parts = []
    files = sorted(folder.glob("*.parquet"))
    if not files:
        print(f"[WARN] No parquet files in: {folder}")
        return pd.DataFrame(columns=["unique_id","ds","y","source"])
    for p in files:
        try:
            df = pd.read_parquet(p)
            std = _standardize_to_panel(df, label)
            parts.append(std)
            print(f"✓ Loaded {p.name}: {len(std)} rows  (schema ok)")
        except Exception as e:
            print(f"[SKIP] {p.name}: {e}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["unique_id","ds","y","source"])


# --- code cell ---
d06 = _load_folder(PATH_06Z, "EC06")
d00 = _load_folder(PATH_00Z, "EC00")

print("\nRows 06Z:", len(d06), "range:", d06["ds"].min() if not d06.empty else None, "→", d06["ds"].max() if not d06.empty else None)
print("Rows 00Z:", len(d00), "range:", d00["ds"].min() if not d00.empty else None, "→", d00["ds"].max() if not d00.empty else None)

dall = pd.concat([d06, d00], ignore_index=True).drop_duplicates(subset=["unique_id","ds"]).sort_values("ds").reset_index(drop=True)
print("Rows ALL:", len(dall))


# --- code cell ---
SPLITS = (0.70, 0.15, 0.15)   # train / val / test
d = dall[["unique_id","ds","y"]].sort_values("ds").reset_index(drop=True)

t0 = d["ds"].quantile(SPLITS[0])
t1 = d["ds"].quantile(SPLITS[0] + SPLITS[1])

train = d[d["ds"] <= t0].copy()
val   = d[(d["ds"] > t0) & (d["ds"] <= t1)].copy()
test  = d[d["ds"] > t1].copy()

print(f"train={len(train)}  val={len(val)}  test={len(test)}")
print("cutoffs:", t0, "|", t1)


# --- code cell ---
import pandas as pd
from pathlib import Path

# === File lists ===
PAR00Z = [
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\wetransfer_historical_00_06_00ens_06ens-rar_2025-10-31_1006\historical_00_06_00ens_06ens\volue_residual_load_ec00_forecast_DE.parquet\Par_ec00\part-2ac0fdc71d7a4429a0d6fd7d21e82f71.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\wetransfer_historical_00_06_00ens_06ens-rar_2025-10-31_1006\historical_00_06_00ens_06ens\volue_residual_load_ec00_forecast_DE.parquet\Par_ec00\part-5390a360f57445bfa6eb3e0d37412048.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\wetransfer_historical_00_06_00ens_06ens-rar_2025-10-31_1006\historical_00_06_00ens_06ens\volue_residual_load_ec00_forecast_DE.parquet\Par_ec00\part-96a2326d9493414392d4019f0dd7f54a.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\wetransfer_historical_00_06_00ens_06ens-rar_2025-10-31_1006\historical_00_06_00ens_06ens\volue_residual_load_ec00_forecast_DE.parquet\Par_ec00\part-9d4d920b19b44caeb0e08da53a118edf.parquet",
]

PAR06Z = [
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_06Z_to_240h_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_00200_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_00400_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_00600_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_00800_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01000_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01200_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01400_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01600_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01800_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_02000_CEST.parquet",
]

# === Function: preview columns only ===
def preview_columns(paths, label):
    print(f"\n=== {label} ===")
    for p in paths:
        try:
            cols = pd.read_parquet(p, engine="pyarrow").columns.tolist()
            print(f"{Path(p).name:>40s} → {cols}")
        except Exception as e:
            print(f"{Path(p).name:>40s} → [ERROR: {e}]")

# === Run ===
preview_columns(PAR00Z, "00Z EC Operational")
preview_columns(PAR06Z, "06Z EC Extended")


# --- code cell ---
import pandas as pd
from pathlib import Path

# === Your files ===
PAR06Z = [
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_06Z_to_240h_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_00200_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_00400_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_00600_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_00800_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01000_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01200_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01400_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01600_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_01800_CEST.parquet",
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\Par_ec06\CEST Parquet\renamed\extended_ckpt_up_to_02000_CEST.parquet",
]

for p in PAR06Z:
    path = Path(p)
    try:
        df = pd.read_parquet(path, engine="pyarrow")

        # 1) Rename value -> values (only if values not already present)
        if "value" in df.columns and "values" not in df.columns:
            df = df.rename(columns={"value": "values"})
        # if both exist, drop 'value' to avoid duplicates
        if "value" in df.columns and "values" in df.columns:
            df = df.drop(columns=["value"])

        # 2) Drop undesired columns if present
        drop_cols = [c for c in ["lead_hours", "source"] if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        # 3) Save back to the same file
        df.to_parquet(path, index=False)

        # 4) Re-open quickly and print final columns
        cols = pd.read_parquet(path, engine="pyarrow").columns.tolist()
        print(f"{path.name} → {cols}")

    except Exception as e:
        print(f"{path.name} → [ERROR: {e}]")


# --- code cell ---
# === PART 2: Build NHITS-ready panel (unique_id={'EC00','EC06'}, ds=timestamp, y=values)
import pandas as pd
from pathlib import Path

# ---------- INPUT: put your paths here ----------
PAR00Z = [
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\Updated historical data and code\wetransfer_hist_00_06_00ens_06ens-rar_2025-12-23_1114\hist_00_06_00ens_06ens\volue_residual_load_ec00ens_forecast_DE.parquet"
]
PAR06Z = [
    r"C:\Users\FIZA.NOOR\Desktop\Next Steps\Updated historical data and code\wetransfer_hist_00_06_00ens_06ens-rar_2025-12-23_1114\hist_00_06_00ens_06ens\volue_residual_load_ec06_forecast_DE.parquet",
]

# Optional: save splits (set to a folder or leave None to skip saving)
OUT_DIR = None  # e.g., r"C:\Users\FIZA.NOOR\Desktop\Next Steps\NHITS Testing and EDA\splits"

# ---------- Load & standardize to panel ----------
def _load_concat(paths):
    parts = []
    for p in paths:
        print("Loading", Path(p).name, "...")
        parts.append(pd.read_parquet(p))
    return pd.concat(parts, ignore_index=True)

# 00Z
d0 = _load_concat(PAR00Z)
# coerce/types
d0["timestamp"]  = pd.to_datetime(d0["timestamp"], errors="coerce")
d0["issue_date"] = pd.to_datetime(d0["issue_date"], errors="coerce")
d0["values"]     = pd.to_numeric(d0["values"], errors="coerce")
d0 = d0.dropna(subset=["timestamp","values"]).copy()
d0["unique_id"] = "EC00"
d0 = d0.rename(columns={"timestamp":"ds", "values":"y"})[["unique_id","ds","y"]]

# 06Z
d6 = _load_concat(PAR06Z)
d6["timestamp"]  = pd.to_datetime(d6["timestamp"], errors="coerce")
d6["issue_date"] = pd.to_datetime(d6["issue_date"], errors="coerce")
d6["values"]     = pd.to_numeric(d6["values"], errors="coerce")
d6 = d6.dropna(subset=["timestamp","values"]).copy()
d6["unique_id"] = "EC06"
d6 = d6.rename(columns={"timestamp":"ds", "values":"y"})[["unique_id","ds","y"]]

# Combine, sort, dedupe per (unique_id, ds)
panel = (pd.concat([d0, d6], ignore_index=True)
           .sort_values(["unique_id","ds"])
           .drop_duplicates(subset=["unique_id","ds"], keep="last")
           .reset_index(drop=True))

print("\n=== PANEL SUMMARY ===")
print("Rows:", len(panel), "| series:", panel["unique_id"].nunique())
for uid, g in panel.groupby("unique_id"):
    print(f"  {uid}: rows={len(g)}, ds range=({g['ds'].min()} → {g['ds'].max()})")

# ---------- Chronological split (70/15/15) ----------
# Global time cutoffs so both series share the same train/val/test dates.
ds_sorted = panel["ds"].sort_values().unique()
n = len(ds_sorted)
cut1 = ds_sorted[int(n*0.70)]
cut2 = ds_sorted[int(n*0.85)]
print("\nCutoffs:", cut1, "|", cut2)

train = panel[panel["ds"] <= cut1].copy()
val   = panel[(panel["ds"] > cut1) & (panel["ds"] <= cut2)].copy()
test  = panel[panel["ds"] > cut2].copy()

print("\n=== SPLIT SIZES ===")
print("train:", len(train), "val:", len(val), "test:", len(test))
for name, df_ in [("train",train),("val",val),("test",test)]:
    for uid, g in df_.groupby("unique_id"):
        if len(g):
            print(f"  {name}-{uid}: rows={len(g)}, range=({g['ds'].min()} → {g['ds'].max()})")

# ---------- Optional: save splits ----------
if OUT_DIR:
    out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out / "panel_ec00_ec06.parquet", index=False)
    train.to_parquet(out / "train.parquet", index=False)
    val.to_parquet(out / "val.parquet", index=False)
    test.to_parquet(out / "test.parquet", index=False)
    print("\nSaved to:", out)

# Expose: panel, train, val, test


# --- code cell ---
# === PART 3 (no UTC conversion): keep local time, continuity checks, optional exports ===
import pandas as pd
from pathlib import Path

# Assumes you already have: panel, train, val, test from Part 2

# -- Rebuild splits from panel using local (tz-aware) time, just to be reproducible
ds_sorted = panel["ds"].sort_values().unique()
n = len(ds_sorted)
cut1 = ds_sorted[int(n*0.70)]
cut2 = ds_sorted[int(n*0.85)]
print("Cutoffs (local tz preserved):", cut1, "|", cut2)

train = panel[panel["ds"] <= cut1].copy()
val   = panel[(panel["ds"] > cut1) & (panel["ds"] <= cut2)].copy()
test  = panel[panel["ds"] > cut2].copy()

# -- Hourly continuity check per series (works with tz-aware timestamps)
def hourly_gaps(df):
    out = []
    for uid, g in df.groupby("unique_id"):
        g = g.sort_values("ds")
        d = g["ds"].diff().dropna()
        gaps = int((d != pd.Timedelta(hours=1)).sum())
        out.append((uid, len(g), gaps, g["ds"].min(), g["ds"].max()))
    return pd.DataFrame(out, columns=["unique_id","rows","non_hourly_steps","start","end"])

print("\n=== Continuity (train) ===\n", hourly_gaps(train))
print("\n=== Continuity (val) ===\n", hourly_gaps(val))
print("\n=== Continuity (test) ===\n", hourly_gaps(test))

# -- Optional: export summaries (set OUT_DIR to a folder path to save)
OUT_DIR = None  # e.g., r"C:\Users\...\NHITS Testing and EDA\splits_local"
if OUT_DIR:
    out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)
    for name, df_ in [("panel", panel), ("train", train), ("val", val), ("test", test)]:
        df_.to_parquet(out / f"{name}.parquet", index=False)
        # also a light CSV head for a quick peek
        df_.head(1000).to_csv(out / f"{name}_head.csv", index=False)
    print("\nSaved Parquet + head CSVs to:", out)

# Expose: train, val, test (local time preserved)


# --- code cell ---
# === PART 4 (patched): fix ds dtype → fit NHITS ===
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS

FREQ = "H"
INPUT_SIZE_H = 336
H = 24

# Join train+val
train_val = pd.concat([train, val], ignore_index=True)

# -- 1) Sanitize time column 'ds' (keep local wall-clock; just drop tz info)
train_val = train_val.copy()
# coerce any strings/objects to datetime
train_val["ds"] = pd.to_datetime(train_val["ds"], errors="coerce")

# if tz-aware, drop tz **without** converting the clock (keeps local times)
if getattr(train_val["ds"].dt, "tz", None) is not None:
    train_val["ds"] = train_val["ds"].dt.tz_localize(None)

# drop rows where ds or y is missing/non-numeric
train_val["y"] = pd.to_numeric(train_val["y"], errors="coerce")
train_val = train_val.dropna(subset=["unique_id","ds","y"]).copy()

# enforce datetime64[ns] dtype & sort/dedupe
train_val = (train_val
             .astype({"ds":"datetime64[ns]"})
             .sort_values(["unique_id","ds"])
             .drop_duplicates(subset=["unique_id","ds"], keep="last")
             .reset_index(drop=True))

# recompute val_size from your original val split (still local time there)
val_len_per_series = val.groupby("unique_id")["ds"].nunique().min()
print("val_size per series:", int(val_len_per_series))
print("train_val dtypes:\n", train_val.dtypes)

# --- NHITS with per-stack lists ---
stack_types         = ["identity", "identity", "identity"]
n_blocks            = [1, 1, 1]
mlp_units           = [[256, 256], [256, 256], [256, 256]]
n_pool_kernel_size  = [2, 2, 2]
n_freq_downsample   = [1, 1, 1]

model = NHITS(
    h=H,
    input_size=INPUT_SIZE_H,
    stack_types=stack_types,
    n_blocks=n_blocks,
    mlp_units=mlp_units,
    n_pool_kernel_size=n_pool_kernel_size,
    n_freq_downsample=n_freq_downsample,
    pooling_mode="MaxPool1d",
    interpolation_mode="linear",
    max_steps=1600,
    early_stop_patience_steps=20,
    learning_rate=1e-3,
    scaler_type="robust",
    batch_size=256,
    valid_batch_size=256,
    windows_batch_size=1024,
    inference_windows_batch_size=1024,
    random_seed=42,
)

nf = NeuralForecast(models=[model], freq=FREQ)
nf.fit(df=train_val, val_size=int(val_len_per_series))
print("✓ NHITS trained with internal validation (local time preserved, tz dropped).")


# --- code cell ---
# === PART 5 (patched v2): Rolling 24h forecasts using NHITS' own future grid ===
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

def _sanitize_panel(df):
    d = df.copy()
    d["ds"] = pd.to_datetime(d["ds"], errors="coerce")
    if getattr(d["ds"].dt, "tz", None) is not None:
        d["ds"] = d["ds"].dt.tz_localize(None)
    d["y"] = pd.to_numeric(d["y"], errors="coerce")
    d = d.dropna(subset=["unique_id","ds","y"]).astype({"ds":"datetime64[ns]"})
    d = d.sort_values(["unique_id","ds"]).drop_duplicates(["unique_id","ds"], keep="last").reset_index(drop=True)
    return d

t_train = _sanitize_panel(train)
t_val   = _sanitize_panel(val)
t_test  = _sanitize_panel(test)

def smape(a, f):
    a = np.asarray(a, dtype=float)
    f = np.asarray(f, dtype=float)
    denom = (np.abs(a) + np.abs(f)) / 2.0
    mask = denom != 0
    out = np.zeros_like(a, dtype=float)
    out[mask] = np.abs(f[mask] - a[mask]) / denom[mask]
    return 100 * np.mean(out)

# Start with history up to end of validation
history = (pd.concat([t_train, t_val], ignore_index=True)
             .sort_values(["unique_id","ds"])
             .drop_duplicates(["unique_id","ds"], keep="last")
             .reset_index(drop=True))

test_times = sorted(t_test["ds"].unique())
H = 24

pred_rows = []
i = 0
while i < len(test_times):
    block_end = min(i + H, len(test_times))
    block_ds  = set(test_times[i:block_end])

    # Ask NHITS for the next H hourly steps per series using the current history
    # (this ensures the expected id×time combinations are correct)
    fcst_full = (nf.predict(df=history, h=H)
                   .rename(columns={"NHITS":"yhat"})
                   .sort_values(["unique_id","ds"])
                   .reset_index(drop=True))

    # Keep only the hours that belong to this test block
    fcst = fcst_full[fcst_full["ds"].isin(block_ds)].copy()
    pred_rows.append(fcst)

    # Advance: add the ground truth of this block to history
    hist_add = t_test[t_test["ds"].isin(block_ds)][["unique_id","ds","y"]]
    history = (pd.concat([history, hist_add], ignore_index=True)
                 .sort_values(["unique_id","ds"])
                 .drop_duplicates(["unique_id","ds"], keep="last")
                 .reset_index(drop=True))

    i = block_end

pred = (pd.concat(pred_rows, ignore_index=True)
          .sort_values(["unique_id","ds"])
          .reset_index(drop=True))

print("Predictions shape:", pred.shape)
print(pred.head())

# Evaluate
eval_df = (pd.merge(t_test[["unique_id","ds","y"]], pred, on=["unique_id","ds"], how="inner")
             .sort_values(["unique_id","ds"])
             .reset_index(drop=True))
print("Eval rows:", len(eval_df), "of", len(t_test))

# Metrics
for uid, g in eval_df.groupby("unique_id"):
    mae  = mean_absolute_error(g["y"], g["yhat"])
    r2   = r2_score(g["y"], g["yhat"])
    s    = smape(g["y"].values, g["yhat"].values)
    print(f"{uid}: MAE={mae:,.2f}  sMAPE={s:,.2f}%  R²={r2:,.3f}")

mae_all = mean_absolute_error(eval_df["y"], eval_df["yhat"])
r2_all  = r2_score(eval_df["y"], eval_df["yhat"])
s_all   = smape(eval_df["y"].values, eval_df["yhat"].values)
print(f"\nOVERALL: MAE={mae_all:,.2f}  sMAPE={s_all:,.2f}%  R²={r2_all:,.3f}")


# --- code cell ---
# === PART 5 (final): robust rolling forecasts, all timestamps tz-dropped ===
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

def _sanitize_panel(df):
    d = df.copy()
    # coerce and drop tz metadata (keep local wall-clock)
    d["ds"] = pd.to_datetime(d["ds"], errors="coerce")
    if getattr(d["ds"].dt, "tz", None) is not None:
        d["ds"] = d["ds"].dt.tz_localize(None)
    d["y"] = pd.to_numeric(d["y"], errors="coerce")
    d = d.dropna(subset=["unique_id","ds","y"]).astype({"ds":"datetime64[ns]"})
    d = d.sort_values(["unique_id","ds"]).drop_duplicates(["unique_id","ds"], keep="last").reset_index(drop=True)
    return d

# --- Sanitize splits (use these from now on) ---
t_train = _sanitize_panel(train)
t_val   = _sanitize_panel(val)
t_test  = _sanitize_panel(test)

# quick safety: ensure no tz remains and dtype is correct
assert str(t_train["ds"].dtype) == "datetime64[ns]"
assert str(t_val["ds"].dtype)   == "datetime64[ns]"
assert str(t_test["ds"].dtype)  == "datetime64[ns]"

def smape(a, f):
    a = np.asarray(a, dtype=float)
    f = np.asarray(f, dtype=float)
    denom = (np.abs(a) + np.abs(f)) / 2.0
    mask = denom != 0
    out = np.zeros_like(a, dtype=float)
    out[mask] = np.abs(f[mask] - a[mask]) / denom[mask]
    return 100 * np.mean(out)

# Start with sanitized history through end of validation
history = (pd.concat([t_train, t_val], ignore_index=True)
             .sort_values(["unique_id","ds"])
             .drop_duplicates(["unique_id","ds"], keep="last")
             .reset_index(drop=True))

# Use sanitized test timeline
test_times = sorted(t_test["ds"].unique())
H = 24

pred_rows = []
i = 0
while i < len(test_times):
    block_end = min(i + H, len(test_times))
    block_list = test_times[i:block_end]
    block_ds = set(block_list)  # tz-naive datetimes

    # Make sure history is clean at every step (paranoid but safe)
    hist = history.copy()
    hist["ds"] = pd.to_datetime(hist["ds"], errors="coerce")
    if getattr(hist["ds"].dt, "tz", None) is not None:
        hist["ds"] = hist["ds"].dt.tz_localize(None)
    hist["y"] = pd.to_numeric(hist["y"], errors="coerce")
    hist = (hist.dropna(subset=["unique_id","ds","y"])
                .astype({"ds":"datetime64[ns]"})
                .sort_values(["unique_id","ds"])
                .drop_duplicates(["unique_id","ds"], keep="last"))

    # Ask NHITS for the next H steps per series from this history
    fcst_full = (nf.predict(df=hist, h=H)
                   .rename(columns={"NHITS":"yhat"})
                   .sort_values(["unique_id","ds"])
                   .reset_index(drop=True))

    # Ensure predictions are tz-naive too
    fcst_full["ds"] = pd.to_datetime(fcst_full["ds"], errors="coerce")
    if getattr(fcst_full["ds"].dt, "tz", None) is not None:
        fcst_full["ds"] = fcst_full["ds"].dt.tz_localize(None)
    fcst_full = fcst_full.astype({"ds":"datetime64[ns]"})

    # Keep only the hours that belong to this block in test
    fcst = fcst_full[fcst_full["ds"].isin(block_ds)].copy()
    pred_rows.append(fcst)

    # Advance history with *sanitized* ground truth for the same block
    hist_add = t_test[t_test["ds"].isin(block_ds)][["unique_id","ds","y"]]
    history = (pd.concat([history, hist_add], ignore_index=True)
                 .sort_values(["unique_id","ds"])
                 .drop_duplicates(["unique_id","ds"], keep="last")
                 .reset_index(drop=True))

    i = block_end

# Stitch predictions and evaluate
pred = (pd.concat(pred_rows, ignore_index=True)
          .sort_values(["unique_id","ds"])
          .reset_index(drop=True))

print("Predictions shape:", pred.shape)
print(pred.head())

eval_df = (pd.merge(t_test[["unique_id","ds","y"]], pred, on=["unique_id","ds"], how="inner")
             .sort_values(["unique_id","ds"])
             .reset_index(drop=True))
print("Eval rows:", len(eval_df), "of", len(t_test))

from sklearn.metrics import mean_absolute_error, r2_score
for uid, g in eval_df.groupby("unique_id"):
    mae = mean_absolute_error(g["y"], g["yhat"])
    r2  = r2_score(g["y"], g["yhat"])
    s   = smape(g["y"].values, g["yhat"].values)
    print(f"{uid}: MAE={mae:,.2f}  sMAPE={s:,.2f}%  R²={r2:,.3f}")

mae_all = mean_absolute_error(eval_df["y"], eval_df["yhat"])
r2_all  = r2_score(eval_df["y"], eval_df["yhat"])
s_all   = smape(eval_df["y"].values, eval_df["yhat"].values)
print(f"\nOVERALL: MAE={mae_all:,.2f}  sMAPE={s_all:,.2f}%  R²={r2_all:,.3f}")


# --- code cell ---
# === PART 6: Plots (validation + test) ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

# --- Helpers ---
def _smape(a, f):
    a = np.asarray(a, dtype=float); f = np.asarray(f, dtype=float)
    denom = (np.abs(a) + np.abs(f)) / 2.0
    mask = denom != 0
    out = np.zeros_like(a, dtype=float)
    out[mask] = np.abs(f[mask] - a[mask]) / denom[mask]
    return 100 * np.mean(out)

def _metrics(df):
    mae = mean_absolute_error(df["y"], df["yhat"])
    r2  = r2_score(df["y"], df["yhat"])
    s   = _smape(df["y"].values, df["yhat"].values)
    return mae, s, r2

# Ensure dtypes are clean for plotting
def _clean_time(df):
    d = df.copy()
    d["ds"] = pd.to_datetime(d["ds"], errors="coerce")
    if getattr(d["ds"].dt, "tz", None) is not None:
        d["ds"] = d["ds"].dt.tz_localize(None)
    return d.dropna(subset=["ds"])

val_    = _clean_time(val)
test_   = _clean_time(t_test)
pred_   = _clean_time(pred)

# Merge test & pred for plotting
eval_df = (pd.merge(test_[["unique_id","ds","y"]], pred_[["unique_id","ds","yhat"]],
                    on=["unique_id","ds"], how="inner")
             .sort_values(["unique_id","ds"])
             .reset_index(drop=True))

# ============== 1) VALIDATION: last 7 days actual =================
days = 7 * 24
for uid, gv in val_.groupby("unique_id"):
    chunk = gv.sort_values("ds").tail(days)
    plt.figure(figsize=(10, 3.5))
    plt.plot(chunk["ds"], chunk["y"], label=f"{uid} actual")
    plt.title(f"Validation — last {days//24} days ({uid})")
    plt.xlabel("Time"); plt.ylabel("y")
    plt.legend(); plt.tight_layout()
    plt.show()

# ============== 2) TEST: first 7 days, actual vs forecast =========
for uid, gt_uid in test_.groupby("unique_id"):
    gpred = pred_[pred_["unique_id"] == uid].sort_values("ds")
    t0 = gt_uid["ds"].min()
    t1 = t0 + pd.Timedelta(days=7)

    chunk_gt = gt_uid[(gt_uid["ds"] >= t0) & (gt_uid["ds"] < t1)]
    chunk_pd = gpred[(gpred["ds"] >= t0) & (gpred["ds"] < t1)]

    plt.figure(figsize=(10, 3.5))
    plt.plot(chunk_gt["ds"], chunk_gt["y"], label=f"{uid} actual")
    plt.plot(chunk_pd["ds"], chunk_pd["yhat"], linestyle="--", label=f"{uid} NHITS")
    plt.title(f"Test — first 7 days ({uid})")
    plt.xlabel("Time"); plt.ylabel("y")
    plt.legend(); plt.tight_layout()
    plt.show()

# ============== 3) TEST: full period, actual vs forecast ==========
for uid, g in eval_df.groupby("unique_id"):
    plt.figure(figsize=(12, 3.6))
    plt.plot(g["ds"], g["y"], label="actual")
    plt.plot(g["ds"], g["yhat"], linestyle="--", label="NHITS")
    mae, s, r2 = _metrics(g)
    plt.title(f"Full Test — {uid}  |  MAE={mae:,.0f}  sMAPE={s:,.2f}%  R²={r2:,.3f}")
    plt.xlabel("Time"); plt.ylabel("y")
    plt.legend(); plt.tight_layout()
    plt.show()

# ============== 4) TEST: residuals & small metrics table ==========
rows = []
for uid, g in eval_df.groupby("unique_id"):
    mae, s, r2 = _metrics(g)
    rows.append({"unique_id": uid, "MAE": mae, "sMAPE%": s, "R2": r2})

# overall metrics
mae_all, s_all, r2_all = _metrics(eval_df)
rows.append({"unique_id": "ALL", "MAE": mae_all, "sMAPE%": s_all, "R2": r2_all})
metrics_tbl = pd.DataFrame(rows)

print("\n=== Test Metrics ===")
print(metrics_tbl.to_string(index=False))

# Residuals plot per series
for uid, g in eval_df.groupby("unique_id"):
    g = g.copy()
    g["resid"] = g["y"] - g["yhat"]
    plt.figure(figsize=(12, 3.6))
    plt.plot(g["ds"], g["resid"])
    plt.axhline(0, linestyle="--")
    plt.title(f"Residuals (y - yhat) — {uid}")
    plt.xlabel("Time"); plt.ylabel("Residual")
    plt.tight_layout()
    plt.show()

# Optional: daily aggregated comparison over test
for uid, g in eval_df.groupby("unique_id"):
    gd = (g.set_index("ds")[["y","yhat"]]
            .resample("D").mean()
            .reset_index())
    plt.figure(figsize=(10, 3.4))
    plt.plot(gd["ds"], gd["y"], label="actual (daily mean)")
    plt.plot(gd["ds"], gd["yhat"], linestyle="--", label="NHITS (daily mean)")
    plt.title(f"Daily mean — Test ({uid})")
    plt.xlabel("Date"); plt.ylabel("y (daily mean)")
    plt.legend(); plt.tight_layout()
    plt.show()


# --- code cell ---
# === SUMMARY FIGURE MAKER (no subplots; stitches separate PNGs) ===
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ---------- Inputs expected ----------
# pred   : DataFrame ["unique_id","ds","yhat"]
# t_test : DataFrame ["unique_id","ds","y"]
# val    : DataFrame ["unique_id","ds","y"]

# ---------- Config ----------
OUT_DIR = Path("./nhits_summary")
OUT_DIR.mkdir(parents=True, exist_ok=True)
UIDS = sorted(pred["unique_id"].unique())   # e.g., ["EC00","EC06"]
DAYS_7 = 7 * 24

# ---------- Helpers ----------
def _to_naive(ts):
    ts = pd.to_datetime(ts, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    return ts

def _smape(a, f):
    a = np.asarray(a, float); f = np.asarray(f, float)
    denom = (np.abs(a) + np.abs(f)) / 2.0
    m = denom != 0
    out = np.zeros_like(a, float)
    out[m] = np.abs(f[m] - a[m]) / denom[m]
    return 100 * np.mean(out)

def _metrics(df):
    from sklearn.metrics import mean_absolute_error, r2_score
    mae = float(mean_absolute_error(df["y"], df["yhat"]))
    r2  = float(r2_score(df["y"], df["yhat"]))
    s   = float(_smape(df["y"].values, df["yhat"].values))
    return mae, s, r2

def _save_fig(name, figsize=(12,3.4), tight=True):
    p = OUT_DIR / name
    if tight:
        plt.tight_layout()
    plt.savefig(p, dpi=140)
    plt.close()
    return p

# ---------- Sanitize/derive ----------
pred_ = pred.copy()
pred_["ds"] = _to_naive(pred_["ds"])

val_ = val.copy()
val_["ds"] = _to_naive(val_["ds"])

test_ = t_test.copy()
test_["ds"] = _to_naive(test_["ds"])

eval_df = (pd.merge(
    test_[["unique_id","ds","y"]],
    pred_[["unique_id","ds","yhat"]],
    on=["unique_id","ds"], how="inner")
    .sort_values(["unique_id","ds"])
    .reset_index(drop=True)
)

# ---------- 1) Validation — last 7 days (per series) ----------
val_imgs = []
for uid, gv in val_.groupby("unique_id"):
    chunk = gv.sort_values("ds").tail(DAYS_7)
    plt.figure(figsize=(12,3.4))
    plt.plot(chunk["ds"], chunk["y"], label=f"{uid} actual")
    plt.title(f"Validation — last 7 days ({uid})")
    plt.xlabel("Time"); plt.ylabel("y")
    plt.legend()
    val_imgs.append(_save_fig(f"01_val_7d_{uid}.png"))

# ---------- 2) Test — first 7 days (actual vs forecast) ----------
test7_imgs = []
for uid, gt in test_.groupby("unique_id"):
    gp = pred_[pred_["unique_id"] == uid].sort_values("ds")
    t0 = gt["ds"].min()
    t1 = t0 + pd.Timedelta(days=7)
    chunk_gt = gt[(gt["ds"] >= t0) & (gt["ds"] < t1)]
    chunk_pd = gp[(gp["ds"] >= t0) & (gp["ds"] < t1)]

    plt.figure(figsize=(12,3.4))
    plt.plot(chunk_gt["ds"], chunk_gt["y"], label=f"{uid} actual")
    plt.plot(chunk_pd["ds"], chunk_pd["yhat"], linestyle="--", label=f"{uid} NHITS")
    plt.title(f"Test — first 7 days ({uid})")
    plt.xlabel("Time"); plt.ylabel("y")
    plt.legend()
    test7_imgs.append(_save_fig(f"02_test_first7_{uid}.png"))

# ---------- 3) Test — full period (actual vs forecast) ----------
full_imgs = []
for uid, g in eval_df.groupby("unique_id"):
    mae, s, r2 = _metrics(g)
    plt.figure(figsize=(12,3.4))
    plt.plot(g["ds"], g["y"], label="actual")
    plt.plot(g["ds"], g["yhat"], linestyle="--", label="NHITS")
    plt.title(f"Full Test — {uid}  |  MAE={mae:,.0f}  sMAPE={s:,.2f}%  R²={r2:,.3f}")
    plt.xlabel("Time"); plt.ylabel("y")
    plt.legend()
    full_imgs.append(_save_fig(f"03_test_full_{uid}.png"))

# ---------- 4) Test — residuals ----------
resid_imgs = []
for uid, g in eval_df.groupby("unique_id"):
    gg = g.copy()
    gg["resid"] = gg["y"] - gg["yhat"]
    plt.figure(figsize=(12,3.4))
    plt.plot(gg["ds"], gg["resid"])
    plt.axhline(0, linestyle="--")
    plt.title(f"Residuals (y − yhat) — {uid}")
    plt.xlabel("Time"); plt.ylabel("Residual")
    resid_imgs.append(_save_fig(f"04_residuals_{uid}.png"))

# ---------- 5) Test — daily mean comparison ----------
daily_imgs = []
for uid, g in eval_df.groupby("unique_id"):
    gd = (g.set_index("ds")[["y","yhat"]].resample("D").mean().reset_index())
    plt.figure(figsize=(12,3.4))
    plt.plot(gd["ds"], gd["y"], label="actual (daily mean)")
    plt.plot(gd["ds"], gd["yhat"], linestyle="--", label="NHITS (daily mean)")
    plt.title(f"Daily mean — Test ({uid})")
    plt.xlabel("Date"); plt.ylabel("y (daily mean)")
    plt.legend()
    daily_imgs.append(_save_fig(f"05_daily_mean_{uid}.png"))

# ---------- 6) Metrics table image ----------
rows = []
for uid, g in eval_df.groupby("unique_id"):
    mae, s, r2 = _metrics(g)
    rows.append([uid, f"{mae:,.0f}", f"{s:,.2f} %", f"{r2:,.3f}"])
# overall
mae_all, s_all, r2_all = _metrics(eval_df)
rows.append(["ALL", f"{mae_all:,.0f}", f"{s_all:,.2f} %", f"{r2_all:,.3f}"])

plt.figure(figsize=(8,1.7 + 0.3*len(rows)))
plt.axis("off")
plt.title("Test Metrics", pad=10)
tbl = plt.table(cellText=rows, colLabels=["unique_id", "MAE", "sMAPE", "R²"], loc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9)
tbl.scale(1, 1.3)
metrics_img = _save_fig("00_metrics_table.png", figsize=(8,2.5 + 0.3*len(rows)), tight=False)

# ---------- 7) STITCH ALL PNGs INTO ONE SUMMARY ----------
# Order: metrics → val(UIDS) → first7(UIDS) → full(UIDS) → residuals(UIDS) → daily(UIDS)
order = [metrics_img] + val_imgs + test7_imgs + full_imgs + resid_imgs + daily_imgs

imgs = [Image.open(p).convert("RGB") for p in order]
width = max(im.size[0] for im in imgs)
# pad all to equal width
padded = []
for im in imgs:
    if im.size[0] == width:
        padded.append(im)
    else:
        pad = Image.new("RGB", (width, im.size[1]), (255, 255, 255))
        pad.paste(im, (0,0))
        padded.append(pad)

total_h = sum(im.size[1] for im in padded)
summary = Image.new("RGB", (width, total_h), (255, 255, 255))
y = 0
for im in padded:
    summary.paste(im, (0, y))
    y += im.size[1]

SUMMARY_PATH = OUT_DIR / "NHITS_summary_collage.png"
summary.save(SUMMARY_PATH, format="PNG", optimize=True)
print("✓ Summary saved to:", SUMMARY_PATH.resolve())

# Also report individual file list (handy for PPT)
print("\nIndividual figures:")
for p in order:
    print(" -", Path(p).resolve())

