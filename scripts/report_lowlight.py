"""Final low-light tables from one or more finished run directories.

    python scripts/report_lowlight.py results/final_real_test results/final_uc3m_night_trainval \
        results/final_synth_test --out results/final_lowlight_report

Groups: own night crops (all, low light only, with blur/perspective), UC3M-LP night (all
splits merged), UC3M-LP day, synthetic per exposure. For every group and method: plate
accuracy with a 95% cluster-bootstrap CI over plate_id, plates gained / lost vs `none`,
exact McNemar p-values vs `none` and vs `--ref` (default auto), CER with a Wilcoxon
signed-rank p-value vs `none`, median runtime; Holm adjustment within each group.
Writes <out>.csv and <out>.md.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alpr.stats import mcnemar_exact, wilcoxon_p
from alpr.summary import bootstrap_accuracy_ci


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values().index
    m, adj, run = len(p), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return pd.Series(adj)[p.index]


def group_of(r) -> list[str]:
    if r.condition != "clean":
        return [f"synthetic {r.condition}"]
    if r.source == "own":
        return ["own: all night", "own: low light only" if r.artifact == "lowlight" else "own: + blur/perspective"]
    return [f"UC3M-LP {r.artifact}"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(Path(r) / "results.csv", dtype={"gt": str, "pred": str, "image_id": str,
                                                                 "plate_id": str}, keep_default_na=False)
                    for r in args.runs], ignore_index=True)
    df["exact"] = df["exact"].astype(str) == "True"
    df["cer"] = pd.to_numeric(df["cer"])
    methods = list(dict.fromkeys(df["method"]))
    df = df.assign(group=df.apply(group_of, axis=1)).explode("group")
    rows = []
    for gname, g in df.groupby("group", sort=False):
        ok = g.pivot_table(index="image_id", columns="method", values="exact", aggfunc="first")
        ce = g.pivot_table(index="image_id", columns="method", values="cer", aggfunc="first")
        for m in methods:
            gm = g[g.method == m]
            lo, hi = bootstrap_accuracy_ci(gm)
            rows.append({"group": gname, "method": m, "n": len(gm), "acc": gm.exact.mean(), "ci_lo": lo, "ci_hi": hi,
                         "cer": gm.cer.mean(),
                         "gained": int((ok[m] & ~ok["none"]).sum()), "lost": int((~ok[m] & ok["none"]).sum()),
                         "ms_median": float(pd.to_numeric(gm.runtime_ms, errors="coerce").median()),
                         "p_cer_vs_none": np.nan if m == "none" else wilcoxon_p(ce["none"].to_numpy(), ce[m].to_numpy()),
                         "p_vs_none": np.nan if m == "none" else mcnemar_exact(ok["none"].to_numpy(bool), ok[m].to_numpy(bool)),
                         f"p_vs_{args.ref}": np.nan if m == args.ref else
                         mcnemar_exact(ok[args.ref].to_numpy(bool), ok[m].to_numpy(bool))})
    t = pd.DataFrame(rows)
    for col in ["p_vs_none", f"p_vs_{args.ref}", "p_cer_vs_none"]:
        t[col + "_holm"] = np.nan
        for gname, idx in t.groupby("group").groups.items():
            p = t.loc[idx, col].dropna()
            t.loc[p.index, col + "_holm"] = holm(p)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out.with_suffix(".csv"), index=False)

    lines = []
    for gname, g in t.groupby("group", sort=False):
        lines += [f"\n### {gname} (n = {int(g.n.iloc[0])} images)\n",
                  f"| method | accuracy [95% CI] | gained / lost | p vs none (Holm) | p vs {args.ref} (Holm) "
                  "| CER | p CER vs none (Holm) | ms |", "|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            pn = "" if np.isnan(r.p_vs_none) else f"{r.p_vs_none:.3f} ({r.p_vs_none_holm:.3f})"
            pr = getattr(r, f"p_vs_{args.ref}")
            prh = getattr(r, f"p_vs_{args.ref}_holm")
            pr = "" if np.isnan(pr) else f"{pr:.3f} ({prh:.3f})"
            pc = "" if np.isnan(r.p_cer_vs_none) else f"{r.p_cer_vs_none:.3f} ({r.p_cer_vs_none_holm:.3f})"
            gl = "" if r.method == "none" else f"{r.gained} / {r.lost}"
            lines.append(f"| {r.method} | {100 * r.acc:.1f} [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}] | {gl} | "
                         f"{pn} | {pr} | {r.cer:.3f} | {pc} | {r.ms_median:.0f} |")
    out.with_suffix(".md").write_text("\n".join(lines).lstrip() + "\n", encoding="utf-8")
    wide = t.pivot_table(index="method", columns="group", values="acc", sort=False).loc[methods]
    print((100 * wide).round(1).to_string())
    print(f"\n-> {out.with_suffix('.csv')}, {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
