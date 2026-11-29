"""Figure for docs/motion_results.md: plate accuracy per method, synthetic blur by length + own photos.
Aggregates only (no plate images, no plate text), so the PNG can be committed.

    python docs/make_motion_figure.py results/val_motion_synth_<commit> results/val_motion_real_<commit> docs/motion_results.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METHODS = {  # name in the configs -> label, colour
    "none": ("No processing", "#7f7f7f"),
    "wiener_oracle": ("Wiener, true PSF (bound)", "#9ecae1"),
    "wiener_blind": ("Wiener, estimated PSF", "#3182bd"),
    "wiener_global": ("Wiener, one global PSF", "#08519c"),
    "nafnet_gopro": ("NAFNet, GoPro weights", "#fdae6b"),
    "nafnet_ft": ("NAFNet, fine-tuned", "#e6550d"),
}


def main(synth: Path, real: Path, out: Path) -> None:
    s = pd.read_csv(synth / "summary.csv")
    s["L"] = s["condition"].str.split("=").str[1].astype(int)
    r = pd.read_csv(real / "summary.csv").set_index("method")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for m, (label, color) in METHODS.items():
        g = s[s["method"] == m].sort_values("L")
        if len(g):
            a.errorbar(g["L"], 100 * g["exact_acc"], yerr=[100 * (g["exact_acc"] - g["acc_ci_lo"]),
                       100 * (g["acc_ci_hi"] - g["exact_acc"])], marker="o", capsize=3, label=label, color=color,
                       ls="--" if m == "wiener_oracle" else "-")
    n = int(s["n"].iloc[0])
    a.set(xlabel="Blur length (px)", ylabel="Plates read fully right (%)", xticks=sorted(s["L"].unique()),
          title=f"Synthetic blur, UC3M-LP val ({n} plates per length)", ylim=(0, 100))
    a.legend(fontsize=8, loc="lower left")
    ms = [m for m in METHODS if m in r.index]
    acc = 100 * r.loc[ms, "exact_acc"]
    lo, hi = acc - 100 * r.loc[ms, "acc_ci_lo"], 100 * r.loc[ms, "acc_ci_hi"] - acc
    b.bar(range(len(ms)), acc, yerr=[lo, hi], capsize=3, color=[METHODS[m][1] for m in ms])
    short = {"none": "None", "wiener_blind": "Wiener\nestimated", "wiener_global": "Wiener\nglobal",
             "nafnet_gopro": "NAFNet\nGoPro", "nafnet_ft": "NAFNet\nfine-tuned"}
    b.set_xticks(range(len(ms)), [short.get(m, m) for m in ms], fontsize=8)
    b.set(ylim=(0, 100), title=f"Own blurred photos, val ({int(r['n'].iloc[0])} photos)")
    for i, v in enumerate(acc):
        b.text(i, 2, f"{v:.0f}", ha="center", color="white", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
