#!/usr/bin/env python
# coding: utf-8

"""Shared evaluation utilities for A2A forecast/classification comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)


DEFAULT_LEAD_BINS = [0, 24, 72, 168, 336, 720, 999999]


def parse_lead_bins(value: Optional[str]) -> List[float]:
    if value is None or str(value).strip() == "":
        return DEFAULT_LEAD_BINS.copy()
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        bins = [float(p) for p in parts]
        if len(bins) < 2:
            raise ValueError("lead bins must contain at least two values")
        return bins
    raise ValueError("lead bins must be a comma-separated string")


def _lead_bin_labels(bins: Sequence[float]) -> List[str]:
    labels = []
    for i in range(len(bins) - 1):
        left = bins[i]
        right = bins[i + 1]
        if right >= 999998:
            labels.append(f">={left:g}")
        else:
            labels.append(f"{left:g}-{right:g}")
    return labels


def add_lead_bins(df: pd.DataFrame, bins: Sequence[float], col: str = "lead_hours") -> pd.DataFrame:
    out = df.copy()
    labels = _lead_bin_labels(bins)
    out["lead_bin"] = pd.cut(out[col], bins=bins, labels=labels, right=False, include_lowest=True)
    return out


def add_lead_regime(
    df: pd.DataFrame,
    *,
    threshold_hours: float = 168.0,
    col: str = "lead_hours",
    out_col: str = "lead_regime",
) -> pd.DataFrame:
    out = df.copy()
    lead = out[col]
    out[out_col] = np.where(lead < threshold_hours, "pre_168", "post_168")
    out.loc[lead.isna(), out_col] = np.nan
    return out


def regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return {"mae": np.nan, "rmse": np.nan, "bias": np.nan, "n": 0}
    err = y_pred[mask].astype(float) - y_true[mask].astype(float)
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(np.square(err)))
    bias = float(np.mean(err))
    return {"mae": float(mae), "rmse": float(rmse), "bias": bias, "n": int(mask.sum())}


def _one_hot(y_true: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y_true), n_classes), dtype=float)
    for i, cls in enumerate(range(n_classes)):
        out[:, i] = (y_true == cls).astype(float)
    return out


def _ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidence)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence >= lo) & (confidence < hi)
        if mask.any():
            acc = correct[mask].mean()
            conf = confidence[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def classification_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return {
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "f1_macro": np.nan,
            "precision_macro": np.nan,
            "recall_macro": np.nan,
            "mcc": np.nan,
            "log_loss": np.nan,
            "brier": np.nan,
            "ece": np.nan,
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "n": 0,
        }

    y_true_m = y_true[mask].astype(int)
    y_pred_m = y_pred[mask].astype(int)

    acc = accuracy_score(y_true_m, y_pred_m)
    bacc = balanced_accuracy_score(y_true_m, y_pred_m)
    f1 = f1_score(y_true_m, y_pred_m, average="macro")
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true_m, y_pred_m, average="macro", zero_division=0
    )
    mcc = matthews_corrcoef(y_true_m, y_pred_m)

    ll = np.nan
    brier = np.nan
    ece = np.nan
    roc_auc = np.nan
    pr_auc = np.nan
    if y_proba is not None:
        try:
            ll = log_loss(y_true_m, y_proba[mask])
        except Exception:
            ll = np.nan
        n_classes = y_proba.shape[1]
        one_hot = _one_hot(y_true_m.to_numpy(), n_classes)
        brier = float(np.mean(np.sum(np.square(y_proba[mask] - one_hot), axis=1)))
        confidence = np.max(y_proba[mask], axis=1)
        correct = (np.argmax(y_proba[mask], axis=1) == y_true_m.to_numpy()).astype(float)
        ece = _ece(confidence, correct, n_bins=10)
        if n_classes == 2:
            try:
                roc_auc = roc_auc_score(y_true_m, y_proba[mask][:, 1])
            except Exception:
                roc_auc = np.nan
            try:
                pr_auc = average_precision_score(y_true_m, y_proba[mask][:, 1])
            except Exception:
                pr_auc = np.nan

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "f1_macro": float(f1),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "mcc": float(mcc),
        "log_loss": float(ll),
        "brier": float(brier),
        "ece": float(ece),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "n": int(mask.sum()),
    }


def calibration_curve_multiclass(
    y_true: pd.Series,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = y_true.notna()
    if mask.sum() == 0:
        return np.array([]), np.array([]), np.array([])
    y_true_m = y_true[mask].astype(int).to_numpy()
    proba = y_proba[mask]
    confidence = np.max(proba, axis=1)
    pred = np.argmax(proba, axis=1)
    correct = (pred == y_true_m).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = []
    accs = []
    confs = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask_bin = (confidence >= lo) & (confidence <= hi)
        else:
            mask_bin = (confidence >= lo) & (confidence < hi)
        if mask_bin.any():
            accs.append(correct[mask_bin].mean())
            confs.append(confidence[mask_bin].mean())
            bin_centers.append((lo + hi) / 2.0)
    return np.array(bin_centers), np.array(accs), np.array(confs)


def bootstrap_ci_by_day(
    df: pd.DataFrame,
    day_col: str,
    metric_fn,
    n_boot: int,
    seed: int,
) -> Dict[str, Tuple[float, float]]:
    if n_boot <= 0:
        return {}
    if day_col not in df.columns:
        return {}

    rng = np.random.default_rng(seed)
    days = df[day_col].dropna().unique()
    if len(days) == 0:
        return {}

    metrics_list = []
    for _ in range(n_boot):
        sample_days = rng.choice(days, size=len(days), replace=True)
        sample_df = pd.concat([df[df[day_col] == d] for d in sample_days], ignore_index=True)
        metrics_list.append(metric_fn(sample_df))

    if not metrics_list:
        return {}

    keys = metrics_list[0].keys()
    out: Dict[str, Tuple[float, float]] = {}
    for key in keys:
        values = np.array([m[key] for m in metrics_list if np.isfinite(m.get(key, np.nan))])
        if len(values) == 0:
            continue
        low = float(np.quantile(values, 0.025))
        high = float(np.quantile(values, 0.975))
        out[key] = (low, high)
    return out
