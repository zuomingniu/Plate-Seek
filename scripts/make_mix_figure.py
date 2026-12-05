"""Figure for docs/mix_results.md: plate accuracy vs blur length, one panel per exposure
(synthetic low light + motion blur, test), plus the own night+blur frames.
Aggregates only (no plate images, no plate text), so the PNG can be committed.

    python scripts/make_mix_figure.py results/final_mix_report.csv docs/figures/mix_test.png
"""

import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METHODS = {  # name -> label, colour, line style
    "none": ("No processing", "#7f7f7f", "-"),
    "ll_v2": ("Low light only (ll_v2)", "#2ca02c", "-"),
    "motion_v2_ft60": ("Motion only (motion_v2)", "#54278f", "-"),
    "wiener_nac": ("Wiener -> NAC", "#3182bd", "-"),
    "nafnet_nac": ("NAFNet -> NAC", "#d94801", "-"),
    "mix_v1": ("mix_v1 (confidence selection)", "#000000", "-"),
    "wiener_oracle_nac": ("Wiener true PSF -> NAC (bound)", "#9ecae1", "--"),
}


def main(report: str, out: str) -> None:
    t = pd.read_csv(report)
    s = t[t.group.str.startswith("synthetic")].copy()
    s["L"] = s.group.map(lambda g: int(re.search(r"length=(\d+)", g).group(1)))
    s["e"] = s.group.map(lambda g: float(re.search(r"exposure=([\d.]+)", g).group(1)))
    exps = sorted(s.e.unique(), reverse=True)
    fig, axes = plt.subplots(1, len(exps) + 1, figsize=(4.2 * (len(exps) + 1), 3.8),
                             gridspec_kw={"width_ratios": [1] * len(exps) + [1.1]})
    for ax, e in zip(axes, exps):
        for m, (lab, c, ls) in METHODS.items():
            d = s[(s.e == e) & (s.method == m)].sort_values("L")
            if len(d):
                ax.plot(d.L, 100 * d.acc, ls, color=c, marker="o", ms=3, label=lab, lw=2 if m == "mix_v1" else 1.4)
        ax.set_title(f"synthetic, exposure x{e:g}")
        ax.set_xlabel("blur length (px)")
        ax.set_xticks(sorted(s.L.unique()))
        ax.set_ylim(0, 90)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("plate accuracy (%)")
    r = t[t.group == "own: all blurred"].set_index("method")
    names = [m for m in METHODS if m in r.index]
    ax = axes[-1]
    acc = 100 * r.loc[names, "acc"]
    err = [acc - 100 * r.loc[names, "ci_lo"], 100 * r.loc[names, "ci_hi"] - acc]
    ax.bar(range(len(names)), acc, yerr=err, color=[METHODS[m][1] for m in names], capsize=3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([METHODS[m][0].split(" (")[0] for m in names], rotation=45, ha="right", fontsize=8)
    ax.set_title(f"own night + blur frames (n = {int(r.n.iloc[0])})")
    ax.set_ylim(0, 90)
    ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Low light + motion blur, test split (run once)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
