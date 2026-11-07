"""Aggregate per-image results into tables, with plate-identity bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_accuracy_ci(group: pd.DataFrame, n_boot: int = 1000, seed: int = 253, alpha: float = 0.05):
    """Cluster bootstrap over plate_id (images of the same plate are not independent)."""
    per_plate = group.groupby("plate_id")["exact"].agg(["sum", "count"]).to_numpy(dtype=float)
    if len(per_plate) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_plate), size=(n_boot, len(per_plate)))
    acc = per_plate[idx, 0].sum(1) / per_plate[idx, 1].sum(1)
    return float(np.quantile(acc, alpha / 2)), float(np.quantile(acc, 1 - alpha / 2))


def summarize(df: pd.DataFrame, by=("condition", "method"), n_boot: int = 1000) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(list(by), sort=False):
        lo, hi = bootstrap_accuracy_ci(g, n_boot)
        rows.append(
            {
                **dict(zip(by, key if isinstance(key, tuple) else (key,))),
                "n": len(g),
                "exact_acc": g["exact"].mean(),
                "acc_ci_lo": lo,
                "acc_ci_hi": hi,
                "cer": g["cer"].mean(),
                "runtime_ms": g["runtime_ms"].mean(),
                "corner_err": g["corner_err"].mean() if "corner_err" in g else np.nan,
                "fail_rate": g["failed"].mean() if "failed" in g else np.nan,
                "psnr": g["psnr"].mean(),
                "ssim": g["ssim"].mean(),
            }
        )
    return pd.DataFrame(rows)
