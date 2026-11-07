"""Paired significance tests against a baseline method (Proposal Sec. 5.5).

For every condition, each method is paired with the baseline on the same images:
    exact match -> exact McNemar test (binomial test on the discordant pairs)
    CER         -> Wilcoxon signed-rank test
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mcnemar_exact(base_ok: np.ndarray, meth_ok: np.ndarray) -> float:
    b = int(np.sum(base_ok & ~meth_ok))  # baseline right, method wrong
    c = int(np.sum(~base_ok & meth_ok))  # method right, baseline wrong
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(c, b + c, 0.5).pvalue)


def wilcoxon_p(base: np.ndarray, meth: np.ndarray) -> float:
    d = np.asarray(meth, float) - np.asarray(base, float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="zsplit").pvalue)


def compare_to_baseline(df: pd.DataFrame, baseline: str = "none", by=("condition",)) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(list(by), sort=False):
        piv_ok = g.pivot_table(index="image_id", columns="method", values="exact", aggfunc="first")
        piv_cer = g.pivot_table(index="image_id", columns="method", values="cer", aggfunc="first")
        if baseline not in piv_ok:
            continue
        for m in piv_ok.columns:
            if m == baseline:
                continue
            ok = piv_ok[[baseline, m]].dropna().astype(bool)
            ce = piv_cer[[baseline, m]].dropna()
            rows.append({
                **dict(zip(by, key if isinstance(key, tuple) else (key,))),
                "method": m,
                "n": len(ok),
                "acc_base": ok[baseline].mean(),
                "acc_method": ok[m].mean(),
                "delta_acc": ok[m].mean() - ok[baseline].mean(),
                "p_mcnemar": mcnemar_exact(ok[baseline].to_numpy(), ok[m].to_numpy()),
                "delta_cer": ce[m].mean() - ce[baseline].mean(),
                "p_wilcoxon": wilcoxon_p(ce[baseline].to_numpy(), ce[m].to_numpy()),
            })
    return pd.DataFrame(rows)
