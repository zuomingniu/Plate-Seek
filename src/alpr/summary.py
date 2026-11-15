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


def report(df: pd.DataFrame, cfg: dict, out, by_extra=("source", "artifact")) -> None:
    """Write and print summary.csv, per-group tables, adaptive decisions and paired tests."""
    from pathlib import Path

    from alpr.stats import compare_to_baseline

    out = Path(out)
    fmt = lambda x: f"{x:.4f}"  # noqa: E731
    table = summarize(df)
    table.to_csv(out / "summary.csv", index=False)
    show = ["condition", "method", "n", "exact_acc", "acc_ci_lo", "acc_ci_hi", "cer", "runtime_ms", "psnr", "ssim"]
    print(table[[c for c in show if c in table]].to_string(index=False, float_format=fmt))
    # per dataset / image type / sampled degradation level (choice params)
    sampled = [k for step in (cfg.get("degradation") or []) for k, v in (step.get("params") or {}).items()
               if isinstance(v, dict) and "choice" in v]
    groups = [c for c in [*by_extra, *sampled] if c in df and df[c].nunique() > 1]
    for col in groups:
        t = summarize(df, by=(col, "condition", "method"), n_boot=200)
        t.to_csv(out / f"summary_by_{col}.csv", index=False)
        print(f"\nexact_acc by {col}:")
        print(t.pivot_table(index=["condition", "method"], columns=col, values="exact_acc", sort=False)
              .to_string(float_format=fmt))
    # what adaptive methods decided (share of images where each step was used)
    flags = [c for c in df if c.startswith("aux_") and df[c].notna().any() and df[c].dropna().isin([True, False]).all()]
    if flags:
        sub = df.dropna(subset=flags, how="all")
        sub = sub.assign(**{c: sub[c].astype(float) for c in flags})
        used = sub.groupby(["method", "condition", *groups], sort=False)[flags].mean()
        used.columns = [c[4:] for c in used.columns]
        used.to_csv(out / "decisions.csv")
        print("\nadaptive decisions (share of images):")
        print(used.to_string(float_format=lambda x: f"{x:.2f}"))
    if "selected" in df and df["selected"].notna().any():  # which candidate a selector kept
        sel = df.dropna(subset=["selected"])
        share = pd.crosstab([sel["method"], sel["condition"]], sel["selected"], normalize="index")
        share.to_csv(out / "selected.csv")
        print("\nselected candidate (share of images):")
        print(share.to_string(float_format=lambda x: f"{x:.2f}"))
    if "none" in set(df["method"]) and df["method"].nunique() > 1:
        tests = compare_to_baseline(df, "none", by=("condition", *groups))
        tests.to_csv(out / "tests_vs_none.csv", index=False)
