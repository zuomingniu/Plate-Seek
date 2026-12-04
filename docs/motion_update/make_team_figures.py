"""Figures for the motion-blur slides of the team deck, in that deck's chart style
(transparent background, direct labels, the palette of the low-light chart).

    python docs/motion_update/make_team_figures.py            # run from the repo root, alpr env

Reads the latest results/motion_synthetic_compare and results/motion_real_compare runs (validation
split) and writes to results/figures/motion_update/:

  public data only
    team_slide7_chart.png         plate accuracy vs blur length
    team_slide7_strip.png         one UC3M-LP validation plate at 25 px, as blurred and after each method
  with our own photos (fill_team_deck.py --real-photos)
    team_slide3_strip_real.png    one of our cars: sharp, with the synthetic PSF, and really blurred
    team_slide7_chart_short.png   the same chart, less tall, to make room for the two-row strip
    team_slide7_strip_real.png    the UC3M-LP row plus a row with that real blurred photo after each method
    team_real_example.json        which photo was picked and the counts the deck quotes about it

UC3M-LP is a public data set that masks two characters of every plate itself. Our own plates are only
shown with the last three characters greyed out, in the picture and in the text read from it
(README 2.5: at least three; proposal Sec. 6: figures show public-dataset images or masked plates).
"""
import json
import zlib
from pathlib import Path

import cv2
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
SHOWN = ["none", "wiener_blind", "nafnet_gopro", "nafnet_ft"]  # the columns of the example strips
MASK_FROM = 4 / 7      # our own plates: grey from here to the right edge = the last 3 of 7 characters
MASK_GREY = (90, 90, 90)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 12})


ROOT_RESULTS = Path("results")


def latest(pattern):
    """Newest run of an experiment, by when its summary.csv was written. Runs sit either in
    results/<exp>/<time>_<commit>/ (older code) or results/<exp>_<time>_<commit>/ (current code),
    and the two name their folders in different time zones, so the names do not sort by age."""
    exp = pattern.split("/")[0]
    hits = [p for p in [*ROOT_RESULTS.glob(f"{exp}/*/"), *ROOT_RESULTS.glob(f"{exp}_*/")]
            if (p / "summary.csv").is_file()]
    if not hits:
        raise FileNotFoundError(f"no run of {exp} under {ROOT_RESULTS}: run scripts/run_experiment.py first")
    return max(hits, key=lambda p: (p / "summary.csv").stat().st_mtime)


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


def chart(run, name="team_slide7_chart.png", height=3.25, bottom=0.19, gap=5.6):
    """Accuracy vs blur length. height (inches), bottom (axes fraction) and gap (end labels, in
    percentage points) only change for the less tall version."""
    s = pd.read_csv(run / "summary.csv")
    s["L"] = s.condition.str.split("=").str[1].astype(float)
    methods = [m for m in STYLE if m in set(s.method)]
    fig, ax = plt.subplots(figsize=(7.2, height), dpi=288)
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
    for m, y, y0 in zip(methods, spread(ends, gap), ends):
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
    fig.subplots_adjust(left=0.075, right=0.56, top=0.97, bottom=bottom)
    fig.savefig(OUT / name, transparent=True)
    plt.close(fig)
    return s


# ---------------------------------------------------------------- shared by the example strips
class Tools:
    """Config, OCR and manifests, loaded once."""

    def __init__(self):
        self.cfg = load_config("configs/motion_compare.yaml")
        self.real_cfg = load_config("configs/real_motion_compare.yaml")
        self.margin = self.cfg.get("ocr_crop_margin", 0.25)
        self.keep = (self.cfg.get("text") or {}).get("keep", r"[A-Z0-9]")
        self.ocr = build_recognizer(self.cfg.get("ocr") or {})
        manifests = D.data_root() / "manifests"
        self.uc3m = D.load_manifest(manifests / "uc3m_crops.csv").set_index("image_id")
        self.own = D.load_manifest(manifests / "own_crops.csv").set_index("image_id")

    def read(self, images, corners, text):
        """[(prediction, truth)] for each image, read exactly as the pipeline reads it."""
        raws = self.ocr([ocr_view(im, corners, self.margin) for im in images])
        return [M.visible_pair(raw, text, self.keep) for raw in raws]


def results(run):
    return pd.read_csv(run / "results.csv", dtype={"gt": str, "pred": str}, keep_default_na=False)


def same_as_saved(reads, saved, what):
    """The figure must show what results.csv says."""
    got = [p for p, _ in reads]
    assert got == list(saved), f"{what}: read {got} now, results.csv has {list(saved)}"


def titled(ax, view, head, pred, gt, size, own=False):
    ax.imshow(view)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    good = pred == gt
    shown = (hide(pred) if own else pred) or "(nothing)"
    ax.set_title(f"{head}\nreads {shown} {'✓' if good else '✗'}", fontsize=size, color=NAVY if good else SLATE,
                 fontweight="bold" if good else "normal", fontfamily="DejaVu Sans", pad=5, linespacing=1.35)


# ---------------------------------------------------------------- the public example (UC3M-LP)
def uc3m_example(tools, run, condition="length=25"):
    """One validation plate the estimated-PSF Wiener and the fine-tuned NAFNet both fix."""
    cfg = tools.cfg
    r = results(run)
    r = r[r.condition == condition]
    ex = r.pivot_table(index="image_id", columns="method", values="exact", aggfunc="first").astype(bool)
    ok = ex.index[~ex["none"] & ex["wiener_blind"] & ex["nafnet_ft"] & ~ex["nafnet_gopro"]]
    man = tools.uc3m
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
    outs = []
    for m in SHOWN:
        aux = {k: v for k, v in side.items() if k in specs[m]["oracle"]}
        outs.append(apply_chain(blurred, specs[m]["steps"], aux)[0])
    views = [ocr_view(o, cor[iid], tools.margin) for o in outs]
    reads = tools.read(outs, cor[iid], row.plate_text)
    print("truth:", reads[0][1], "| reads:", [p for p, _ in reads])
    return {"id": iid, "views": views, "reads": reads, "px": condition.split("=")[1]}


def strip(tools, run):
    """The public example on its own (one row)."""
    e = uc3m_example(tools, run)
    views, reads = e["views"], e["reads"]
    titles = [f"{e['px']} px blur + noise", "Wiener, estimated PSF", "NAFNet, GoPro weights", "NAFNet, fine-tuned"]
    h, w = views[0].shape[:2]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 7.2 / 4 * h / w + 0.52), dpi=288)
    fig.patch.set_alpha(0)
    for ax, v, t, (pred, gt) in zip(axs, views, titles, reads):
        titled(ax, v, t, pred, gt, 9.5)
    fig.subplots_adjust(left=0.003, right=0.997, top=1 - 0.47 / fig.get_figheight(), bottom=0.01, wspace=0.05)
    fig.savefig(OUT / "team_slide7_strip.png", transparent=True)
    plt.close(fig)
    return e


# ---------------------------------------------------------------- our own photos
def hide(text):
    """Plate text of one of our own photos with the last three characters hidden."""
    if not text:
        return ""
    return text[:-3] + "•••" if len(text) > 3 else "•••"


def own_view(img, corners, aspect, pad=0.08):
    """Our photo around the plate, height : width = aspect, the plate's last three characters greyed out."""
    c = np.asarray(corners, np.float32)
    (x0, y0), (x1, y1) = c.min(0), c.max(0)
    h = (y1 - y0) * (1 + 2 * pad)
    w = h / aspect
    H, W = img.shape[:2]
    assert (x1 - x0) * 1.04 <= w <= W and h <= H, "the stored crop does not fit this window"
    a = int(round(min(max((x0 + x1) / 2 - w / 2, 0), W - w)))
    b = int(round(min(max((y0 + y1) / 2 - h / 2, 0), H - h)))
    out = img[b:b + int(round(h)), a:a + int(round(w))].copy()
    tl, tr, br, bl = c - np.array([a, b], np.float32)
    grow = 0.04 * (bl - tl + br - tr) / 2  # a little past the plate's edges: the border and a loose corner click
    along = 0.02 * (tr - tl + br - bl) / 2
    poly = np.array([tl + (tr - tl) * MASK_FROM - grow, tr - grow + along, br + grow + along,
                     bl + (br - bl) * MASK_FROM + grow]).round().astype(np.int32)
    cv2.fillPoly(out, [poly], MASK_GREY)
    return out


def pick_real(run):
    """The photo of ours that goes on the slides: a typical one, not the best case.

    Frontal blur only (no oblique view on top). Misread as captured and after every method of the
    strip, which is what happens to most misread photos. The mistake has to be among the characters
    we may show. Of those photos, the nearest miss (lowest CER as captured), then by id."""
    r = results(run)
    ex = r.pivot_table(index="image_id", columns="method", values="exact", aggfunc="first").astype(bool)
    pred = r.pivot_table(index="image_id", columns="method", values="pred", aggfunc="first").fillna("")
    first = r.drop_duplicates("image_id").set_index("image_id").loc[ex.index]
    cer = r[r.method == "none"].set_index("image_id").cer.astype(float)
    wrong_all = ~ex[SHOWN].any(axis=1)
    truth = first["gt"]  # (first.gt would be DataFrame.gt)
    visible = pd.concat([pred[m].map(hide) != truth.map(hide) for m in SHOWN], axis=1).all(axis=1)
    cand = [i for i in ex.index if wrong_all[i] and visible[i] and first.artifact[i] == "blur"]
    iid = sorted(cand, key=lambda i: (cer[i], i))[0]
    info = {"image_id": iid, "plate_id": first.plate_id[iid], "truth": hide(truth[iid]),
            "reads": {m: hide(pred.loc[iid, m]) or "(nothing)" for m in SHOWN},
            "n_real": int(len(ex)), "n_misread": int((~ex["none"]).sum()),
            "n_misread_after_all": int(wrong_all.sum()), "candidates": len(cand),
            "read_correctly_by": [m for m in ex.columns if m not in SHOWN and ex.loc[iid, m]]}  # methods not on the strip
    print(f"real example: {len(cand)} frontal photos fit, using {iid}; {info['n_misread_after_all']} of "
          f"{info['n_misread']} misread photos stay misread after every method shown")
    return info, list(pred.loc[iid, SHOWN])


def real_example(tools, run, aspect):
    """That photo as captured and after each method of real_motion_compare.yaml."""
    info, saved = pick_real(run)
    row = tools.own.loc[info["image_id"]]
    img = D.imread_rgb(D.resolve_data(row.path))
    c = D.parse_corners(row.corners)
    cfg = tools.real_cfg
    specs = normalize_methods(cfg["methods"], list(cfg.get("oracle") or []))
    outs = [apply_chain(img, specs[m]["steps"], {"source": row.source})[0] for m in SHOWN]
    reads = tools.read(outs, c, row.plate_text)
    same_as_saved(reads, saved, info["image_id"])
    assert all(p != gt for p, gt in reads)
    info["exposure"] = f"1/{round(1 / float(row.exposure_s))} s"
    return {"info": info, "row": row, "views": [own_view(o, c, aspect) for o in outs], "reads": reads}


def strip_real(tools, run_syn, run_real, width=7.2, gap=0.06, head=0.39, own_aspect=0.34):
    """Two rows with the same four columns: the public plate with synthetic blur (fixed by both of our
    methods) and one of our own photos with real blur (fixed by none)."""
    top = uc3m_example(tools, run_syn)
    bot = real_example(tools, run_real, own_aspect)
    pw = (width - 3 * gap) / 4
    h1 = pw * top["views"][0].shape[0] / top["views"][0].shape[1]
    h2 = pw * own_aspect
    height = head + h1 + 0.07 + head + h2 + 0.01
    fig = plt.figure(figsize=(width, height), dpi=288)
    fig.patch.set_alpha(0)
    heads1 = [f"Synthetic blur, {top['px']} px", "Wiener, estimated PSF", "NAFNet, GoPro weights", "NAFNet, fine-tuned"]
    heads2 = ["Real blur, our photo", "", "", ""]  # the method names of the first row apply
    for k in range(4):
        x = k * (pw + gap) / width
        ax = fig.add_axes([x, (height - head - h1) / height, pw / width, h1 / height])
        titled(ax, top["views"][k], heads1[k], *top["reads"][k], 9.5)
        ax = fig.add_axes([x, 0.01 / height, pw / width, h2 / height])
        titled(ax, bot["views"][k], heads2[k], *bot["reads"][k], 9.5, own=True)
    fig.savefig(OUT / "team_slide7_strip_real.png", transparent=True)
    plt.close(fig)
    print(f"strip_real: {width} x {height:.2f} in")
    return top, bot


def slide3_real(tools, bot, lengths=(5, 15, 25), width=11.56, gap=0.07, head=0.39, aspect=0.28):
    """Slide 3: the car of the real example. Its sharp reference photo, that photo with the synthetic
    blur of our experiments (horizontal PSF, then the same sensor noise), and the real blurred photo."""
    info, blur_row = bot["info"], bot["row"]
    own = tools.own
    ref = own[(own.plate_id == info["plate_id"]) & (own.artifact == "clean")]
    assert len(ref) == 1, f"{info['plate_id']}: {len(ref)} clean reference photos"
    ref_id, ref_row = ref.index[0], ref.iloc[0]
    assert ref_row.split == blur_row.split == "val"
    img = D.imread_rgb(D.resolve_data(ref_row.path))
    c = D.parse_corners(ref_row.corners)
    cfg = tools.cfg
    conds = {label: (ci, steps) for ci, (label, steps) in enumerate(expand_conditions(cfg["degradation"]))}
    panels = [("Our photo, sharp", img, c)]
    for L in lengths:
        ci, steps = conds[f"length={L}"]
        steps = [(n, {**p, "angle": 0.0} if n == "motion_blur" else p) for n, p in steps]  # horizontal, not random
        rng = np.random.default_rng([int(cfg.get("seed", 253)), zlib.crc32(ref_id.encode()), ci])
        panels.append((f"+ synthetic PSF, {L} px", apply_degradations(img, steps, rng, {"corners": c.copy()}), c))
    real = D.imread_rgb(D.resolve_data(blur_row.path))
    panels.append((f"Same car, real blur ({info['exposure']})", real, D.parse_corners(blur_row.corners)))

    reads = [tools.read([im], cc, ref_row.plate_text)[0] for _, im, cc in panels]
    assert reads[0][0] == reads[0][1], "the sharp reference is not read correctly"
    assert hide(reads[-1][0]) == info["reads"]["none"]
    n = len(panels)
    pw = (width - (n - 1) * gap) / n
    ph = pw * aspect
    height = head + ph + 0.01
    fig = plt.figure(figsize=(width, height), dpi=288)
    fig.patch.set_alpha(0)
    for k, ((title, im, cc), (pred, gt)) in enumerate(zip(panels, reads)):
        ax = fig.add_axes([k * (pw + gap) / width, 0.01 / height, pw / width, ph / height])
        titled(ax, own_view(im, cc, aspect), title, pred, gt, 9.5, own=True)
    fig.savefig(OUT / "team_slide3_strip_real.png", transparent=True)
    plt.close(fig)
    info["clean_id"] = ref_id
    info["slide3"] = [{"panel": t, "reads": hide(p) or "(nothing)", "correct": bool(p == g)}
                      for (t, _, _), (p, g) in zip(panels, reads)]
    print(f"slide3_real: {width} x {height:.2f} in;", [(d["panel"], d["reads"], d["correct"]) for d in info["slide3"]])
    return info


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    run, run_real = latest("motion_synthetic_compare/*/"), latest("motion_real_compare/*/")
    print("runs:", run, run_real)
    tools = Tools()
    chart(run)
    strip(tools, run)
    chart(run, "team_slide7_chart_short.png", height=2.5, bottom=0.25, gap=6.6)
    top, bot = strip_real(tools, run, run_real)
    info = slide3_real(tools, bot)
    info["uc3m_id"] = top["id"]
    (OUT / "team_real_example.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
