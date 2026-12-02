"""Motion-blur tables from finished run directories (val dry run, then the locked test run).

    python scripts/report_motion.py results/<synthetic run> results/<real run> --out results/motion_report \
        --main wiener_sel nafnet_ft nafnet_gopro wiener_global --bound wiener_oracle

Groups: synthetic per blur length; own photos all together (the tested group) and per artifact
(descriptive). For every group and method: plate accuracy with a 95% cluster-bootstrap CI over
plate_id, CER, images gained / lost against `none`, exact McNemar and Wilcoxon (CER) p-values vs
`none`. Holm correction runs within each group over the --main methods only; --bound rows
(oracle upper bounds) and every other method (ablations) get raw p-values and no stars.
Images are paired by (condition, image_id), so a run with several conditions is never mixed up.
Writes <out>.csv and <out>.md. --vs B1 B2 adds a secondary table (<out>_vs.csv, appended to the .md): every method
against each of those baselines, images gained / lost and the raw exact McNemar p (no correction, no stars).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alpr.stats import mcnemar_exact, wilcoxon_p
from alpr.summary import bootstrap_accuracy_ci


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values (same as scripts/report_lowlight.py)."""
    order = p.sort_values().index
    m, adj, run = len(p), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return pd.Series(adj, dtype=float)[p.index]


def groups_of(r) -> list[str]:
    if r.condition != "clean":
        return [f"synthetic {r.condition}"]
    return ["own: all blurred", f"own: {r.artifact} (descriptive)"]


def stars(p: float) -> str:
    return "" if not p == p else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def load(runs: list[str]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(Path(r) / "results.csv", dtype={"gt": str, "pred": str, "image_id": str,
                                                                 "plate_id": str}, keep_default_na=False)
                    for r in runs], ignore_index=True)
    df["exact"] = df["exact"].astype(str).isin(["True", "true", "1", "1.0"])
    df["cer"] = pd.to_numeric(df["cer"])
    df["runtime_ms"] = pd.to_numeric(df["runtime_ms"], errors="coerce")
    df["pair"] = df["condition"].astype(str) + "|" + df["image_id"]
    return df


def table(df: pd.DataFrame, main: list[str], bound: list[str]) -> pd.DataFrame:
    methods = list(dict.fromkeys(df["method"]))
    if "none" not in methods:
        raise SystemExit("no `none` rows: every run must include the baseline")
    df = df.assign(group=df.apply(groups_of, axis=1)).explode("group")
    rows = []
    for gname, g in df.groupby("group", sort=False):
        ok = g.pivot_table(index="pair", columns="method", values="exact", aggfunc="first")
        ce = g.pivot_table(index="pair", columns="method", values="cer", aggfunc="first")
        for m in methods:
            gm = g[g.method == m]
            if gm.empty:
                continue
            lo, hi = bootstrap_accuracy_ci(gm)
            row = {"group": gname, "method": m, "role": "main" if m in main else "bound" if m in bound else
                   "baseline" if m == "none" else "ablation", "n": len(gm), "acc": gm.exact.mean(), "ci_lo": lo,
                   "ci_hi": hi, "cer": gm.cer.mean(), "runtime_ms_median": gm.runtime_ms.median()}
            if m != "none":
                pair = ok[["none", m]].dropna().astype(bool)
                row.update(gained=int((~pair["none"] & pair[m]).sum()), lost=int((pair["none"] & ~pair[m]).sum()),
                           p_mcnemar=mcnemar_exact(pair["none"].to_numpy(), pair[m].to_numpy()),
                           p_wilcoxon=wilcoxon_p(*ce[["none", m]].dropna().to_numpy().T))
            rows.append(row)
    t = pd.DataFrame(rows)
    for col in ["p_mcnemar", "p_wilcoxon"]:
        t[col + "_holm"] = np.nan
        for _, idx in t.groupby("group").groups.items():
            p = t.loc[idx][t.loc[idx, "role"] == "main"][col].dropna()
            if len(p):
                t.loc[p.index, col + "_holm"] = holm(p)
    return t


def versus(df: pd.DataFrame, bases: list[str]) -> pd.DataFrame:
    """Secondary comparisons: each method against each base in `bases`, per group, raw McNemar."""
    df = df.assign(group=df.apply(groups_of, axis=1)).explode("group")
    rows = []
    for gname, g in df.groupby("group", sort=False):
        ok = g.pivot_table(index="pair", columns="method", values="exact", aggfunc="first")
        for b in bases:
            if b not in ok:
                continue
            for m in ok.columns:
                if m == b:
                    continue
                pair = ok[[b, m]].dropna().astype(bool)
                rows.append({"group": gname, "method": m, "vs": b, "n": len(pair), "acc": pair[m].mean(),
                             "acc_vs": pair[b].mean(), "gained": int((~pair[b] & pair[m]).sum()),
                             "lost": int((pair[b] & ~pair[m]).sum()),
                             "p_mcnemar": mcnemar_exact(pair[b].to_numpy(), pair[m].to_numpy())})
    return pd.DataFrame(rows)


def markdown_vs(v: pd.DataFrame) -> str:
    lines = ["\n## Secondary: methods against other baselines (raw exact McNemar p, no correction)"]
    for (gname, b), g in v.groupby(["group", "vs"], sort=False):
        lines += [f"\n### {gname}: vs {b} (n = {int(g.n.iloc[0])})\n", "| method | accuracy | vs | gained / lost | p (raw) |",
                  "|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| {r.method} | {100 * r.acc:.1f} | {100 * r.acc_vs:.1f} | {r.gained} / {r.lost} | {r.p_mcnemar:.3g} |")
    return "\n".join(lines) + "\n"


def markdown(t: pd.DataFrame) -> str:
    lines = ["Plate accuracy % [95% CI over plates]; gained / lost = images read right only by the method / only "
             "without it; p = exact McNemar vs none (Holm within the group for main methods; raw for the others)."]
    for gname, g in t.groupby("group", sort=False):
        lines += [f"\n### {gname} (n = {int(g.n.iloc[0])} images)\n",
                  "| method | role | accuracy [95% CI] | CER | gained / lost | p McNemar | p Wilcoxon (CER) | median ms |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            if r.method == "none":
                pm = pw = gl = ""
            else:
                adj = r.role == "main"
                pm_v, pw_v = (r.p_mcnemar_holm, r.p_wilcoxon_holm) if adj else (r.p_mcnemar, r.p_wilcoxon)
                pm = f"{pm_v:.3g}{stars(pm_v) if adj else ''}" + ("" if adj else " (raw)")
                pw = f"{pw_v:.3g}" + ("" if adj else " (raw)")
                gl = f"{int(r.gained)} / {int(r.lost)}"
            lines.append(f"| {r.method} | {r.role} | {100 * r.acc:.1f} [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}] | "
                         f"{r.cer:.3f} | {gl} | {pm} | {pw} | {r.runtime_ms_median:.0f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--main", nargs="*", default=[], help="methods in the Holm family (the proposal's comparisons)")
    ap.add_argument("--bound", nargs="*", default=["wiener_oracle"], help="upper-bound rows (no correction)")
    ap.add_argument("--vs", nargs="*", default=[], help="secondary baselines (raw p-values), e.g. ll_v2 motion_v2_ft60")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = load(args.runs)
    t = table(df, args.main, args.bound)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out.with_suffix(".csv"), index=False)
    md = markdown(t)
    if args.vs:
        v = versus(df, args.vs)
        v.to_csv(out.parent / f"{out.name}_vs.csv", index=False)
        md += markdown_vs(v)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"saved {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
