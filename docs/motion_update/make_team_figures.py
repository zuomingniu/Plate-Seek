"""Figures for the motion-blur results slide of the team deck, in that deck's chart style
(transparent background, direct labels, the palette of the low-light chart).

    python docs/motion_update/make_team_figures.py            # run from the repo root, alpr env

Reads the latest results/motion_synthetic_compare run (validation split) and writes
results/figures/motion_update/team_slide7_chart.png and team_slide7_strip.png.
The strip shows one UC3M-LP validation plate (public data set, two characters masked by the data set).
"""
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alpr import data as D
from alpr import metrics as M
from alpr.config import load_config
from alpr.ocr import build_recognizer
from alpr.pipeline import apply_chain, apply_degradations, expand_conditions, normalize_methods, ocr_view

OUT = Path("results/figures/motion_update")
NAVY, SLATE, GRID, BG = "#14213d", "#4a5568", "#d3cfc4", "#f7f6f2"
STYLE = {  # method -> (label, colour, line width, dashes, bold label, label colour)
    "none": ("No processing", "#8a8f99", 2.2, (4, 3), False, SLATE),
    "wiener_oracle": ("Wiener, true PSF", "#e07b39", 2.0, (1, 2), False, "#e07b39"),
    "wiener_blind": ("Wiener, estimated PSF", "#e07b39", 4.0, None, True, "#e07b39"),
    "nafnet_gopro": ("NAFNet, GoPro weights", "#9ec5f0", 2.4, None, False, SLATE),
    "nafnet_ft": ("NAFNet, fine-tuned", "#2a6fc9", 4.4, None, True, "#2a6fc9"),
}
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 12})


def latest(pattern):
    return sorted(Path("results").glob(pattern))[-1]


def spread(ys, gap):
    order = np.argsort(ys)
    pos = np.array(ys, float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos -= max(0.0, (pos - np.array(ys, float)[order]).mean())
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out


def chart(run):
    s = pd.read_csv(run / "summary.csv")
    s["L"] = s.condition.str.split("=").str[1].astype(float)
    methods = [m for m in STYLE if m in set(s.method)]
    fig, ax = plt.subplots(figsize=(7.2, 3.25), dpi=288)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ends = []
    for m in methods:
        t = s[s.method == m].sort_values("L")
        label, col, lw, dash, bold, _ = STYLE[m]
        line, = ax.plot(t.L, 100 * t.exact_acc, color=col, lw=lw, marker="o", ms=4.5 + lw, mec=BG, mew=1.6,
                        zorder=3 + lw, solid_capstyle="round", clip_on=False)
        if dash:
            line.set_dashes(dash)
        ends.append(100 * t.exact_acc.iloc[-1])
    for m, y, y0 in zip(methods, spread(ends, 5.6), ends):
        label, col, lw, dash, bold, lcol = STYLE[m]
        ax.annotate(f"{label} {y0:.0f}%", (25, y), xytext=(13, 0), textcoords="offset points", va="center",
                    fontsize=12.5, fontweight="bold" if bold else "normal", color=lcol, annotation_clip=False)
    ax.set_ylim(38, 91)
    ax.set_yticks(range(40, 91, 10), [f"{v}%" for v in range(40, 91, 10)])
    ax.set_xticks([5, 15, 25], ["5 px", "15", "25"])
    ax.set_xlim(4.2, 25.6)
    ax.set_xlabel("blur length (longer →)", color=SLATE, fontsize=12)
    ax.tick_params(length=0, colors=SLATE, labelsize=12, pad=6)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.subplots_adjust(left=0.075, right=0.56, top=0.97, bottom=0.19)
    fig.savefig(OUT / "team_slide7_chart.png", transparent=True)
    plt.close(fig)
    return s


def strip(run, condition="length=25"):
    """One validation plate the estimated-PSF Wiener and the fine-tuned NAFNet both fix."""
    cfg = load_config("configs/motion_compare.yaml")
    res = pd.read_csv(run / "results.csv", dtype={"gt": str, "pred": str}, keep_default_na=False)
    r = res[res.condition == condition]
    ex = r.pivot_table(index="image_id", columns="method", values="exact", aggfunc="first").astype(bool)
    ok = ex.index[~ex["none"] & ex["wiener_blind"] & ex["nafnet_ft"] & ~ex["nafnet_gopro"]]
    man = D.load_manifest(D.data_root() / "manifests" / "uc3m_crops.csv").set_index("image_id")
    cor = {i: D.parse_corners(man.loc[i, "corners"]) for i in ok}
    width = {i: float(np.ptp(c[:, 0])) for i, c in cor.items()}
    flat = {i: float(abs(c[1, 1] - c[0, 1]) / max(np.ptp(c[:, 0]), 1)) for i, c in cor.items()}
    cand = sorted((i for i in ok if 150 <= width[i] <= 420 and flat[i] < 0.06), key=lambda i: (flat[i], i))
    iid = cand[0] if cand else sorted(ok)[0]
    print(f"strip: {len(ok)} plates fit the pattern, {len(cand)} frontal; using {iid}")

    row = man.loc[iid]
    img = D.imread_rgb(D.data_root() / row.path)
    conds = {label: (ci, steps) for ci, (label, steps) in enumerate(expand_conditions(cfg["degradation"]))}
    ci, steps = conds[condition]
    side = {"corners": cor[iid].copy()}
    rng = np.random.default_rng([int(cfg.get("seed", 253)), zlib.crc32(iid.encode()), ci])
    blurred = apply_degradations(img, steps, rng, side)
    specs = normalize_methods(cfg["methods"], list(cfg.get("oracle") or []))
    shown = ["none", "wiener_blind", "nafnet_gopro", "nafnet_ft"]
    outs = []
    for m in shown:
        aux = {k: v for k, v in side.items() if k in specs[m]["oracle"]}
        outs.append(apply_chain(blurred, specs[m]["steps"], aux)[0])
    margin = cfg.get("ocr_crop_margin", 0.25)
    views = [ocr_view(o, cor[iid], margin) for o in outs]
    ocr = build_recognizer(cfg.get("ocr") or {})
    keep = (cfg.get("text") or {}).get("keep", r"[A-Z0-9]")
    reads = [M.visible_pair(raw, row.plate_text, keep) for raw in ocr(views)]
    titles = [f"{condition.split('=')[1]} px blur + noise", "Wiener, estimated PSF", "NAFNet, GoPro weights",
              "NAFNet, fine-tuned"]
    h, w = views[0].shape[:2]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 7.2 / 4 * h / w + 0.52), dpi=288)
    fig.patch.set_alpha(0)
    for ax, v, t, (pred, gt) in zip(axs, views, titles, reads):
        ax.imshow(v)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        good = pred == gt
        ax.set_title(f"{t}\nreads {pred or '(nothing)'} {'✓' if good else '✗'}", fontsize=9.5, color=NAVY if good else SLATE,
                     fontweight="bold" if good else "normal", fontfamily="DejaVu Sans", pad=5, linespacing=1.35)
    fig.subplots_adjust(left=0.003, right=0.997, top=1 - 0.47 / fig.get_figheight(), bottom=0.01, wspace=0.05)
    fig.savefig(OUT / "team_slide7_strip.png", transparent=True)
    plt.close(fig)
    print("truth:", reads[0][1], "| reads:", [p for p, _ in reads])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    run = latest("motion_synthetic_compare/*/")
    print("run:", run)
    chart(run)
    strip(run)
