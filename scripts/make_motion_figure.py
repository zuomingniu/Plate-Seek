"""Figure for docs/motion_results.md: plate accuracy per method, synthetic blur by length + own photos.
Aggregates only (no plate images, no plate text), so the PNG can be committed.

    python scripts/make_motion_figure.py results/<synthetic run> results/<real run> docs/figures/motion_test.png

Methods missing from a run are skipped, so the same script draws round 1 (11/19) and round 2 (11/28) runs.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def split_of(run: Path) -> str:
    return yaml.safe_load((run / "config_resolved.yaml").read_text())["dataset"]["split"]


METHODS = {  # name in the configs -> label, short bar label, colour, line style
    "none": ("No processing", "None", "#7f7f7f", "-"),
    "wiener_oracle": ("Wiener, true PSF (bound)", "Wiener\ntrue PSF", "#9ecae1", "--"),
    "wiener_sel": ("Wiener, two-scale + gate", "Wiener\n2-scale+gate", "#08519c", "-"),
    "wiener_blind": ("Wiener, estimated PSF (11/19)", "Wiener\n11/19", "#3182bd", ":"),
    "nafnet_gopro": ("NAFNet, GoPro weights", "NAFNet\nGoPro", "#fdae6b", "-"),
    "nafnet_ft": ("NAFNet, fine-tuned 3-25 px (11/19)", "NAFNet\n3-25 px", "#fd8d3c", ":"),
    "nafnet_ft60": ("NAFNet, fine-tuned 3-60 px", "NAFNet\n3-60 px", "#d94801", "-"),
    "motion_v2_ft60": ("motion_v2 (confidence selection)", "motion_v2", "#54278f", "-"),
}
REAL = ["none", "wiener_sel", "nafnet_gopro", "nafnet_ft60", "motion_v2_ft60"]  # bars; round 1 falls back below
REAL_R1 = ["none", "wiener_blind", "wiener_global", "nafnet_gopro", "nafnet_ft"]
METHODS.setdefault("wiener_global", ("Wiener, one global PSF", "Wiener\nglobal", "#6baed6", "-"))


def main(synth: Path, real: Path, out: Path) -> None:
    s = pd.read_csv(synth / "summary.csv")
    s["L"] = s["condition"].str.split("=").str[1].astype(int)
    r = pd.read_csv(real / "summary.csv").set_index("method")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    for m, (label, _, color, ls) in METHODS.items():
        g = s[s["method"] == m].sort_values("L")
        if len(g):
            a.errorbar(g["L"], 100 * g["exact_acc"], yerr=[100 * (g["exact_acc"] - g["acc_ci_lo"]),
                       100 * (g["acc_ci_hi"] - g["exact_acc"])], marker="o", ms=4, capsize=3, label=label,
                       color=color, ls=ls)
    n = int(s["n"].iloc[0])
    a.set(xlabel="Blur length (px)", ylabel="Plates read fully right (%)", xticks=sorted(s["L"].unique()),
          title=f"Synthetic blur, UC3M-LP {split_of(synth)} ({n} plates per length)", ylim=(0, 100))
    a.legend(fontsize=7.5, loc="lower left")
    ms = [m for m in REAL if m in r.index] if "wiener_sel" in r.index else [m for m in REAL_R1 if m in r.index]
    acc = 100 * r.loc[ms, "exact_acc"]
    lo, hi = acc - 100 * r.loc[ms, "acc_ci_lo"], 100 * r.loc[ms, "acc_ci_hi"] - acc
    b.bar(range(len(ms)), acc, yerr=[lo, hi], capsize=3, color=[METHODS[m][2] for m in ms])
    b.set_xticks(range(len(ms)), [METHODS[m][1] for m in ms], fontsize=8)
    b.set(ylim=(0, 100), title=f"Own blurred photos, {split_of(real)} ({int(r['n'].iloc[0])} photos)")
    for i, v in enumerate(acc):
        b.text(i, 2, f"{v:.0f}", ha="center", color="white", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
