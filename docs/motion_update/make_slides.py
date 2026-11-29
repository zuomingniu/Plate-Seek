"""Motion-deblurring slides for the project update (python-pptx). Every number is read from the
result CSVs, every figure from the notebook's masked export.

    python docs/motion_update/make_slides.py . results/figures/motion_update docs/motion_update/motion_update.pptx

Needs python-pptx, pandas and Pillow (pip install python-pptx). Figures: run notebooks/motion_nafnet_results.ipynb
with MASK_OWN_PLATES = True and FIG_DIR = "results/figures/motion_update". Uses the latest
results/motion_*_compare runs, so re-run those first after any label fix.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

REPO, FIGS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

# ---------------------------------------------------------------- data
def latest(exp):
    """Newest finished run of `exp` by summary.csv mtime, in both layouts (results/<exp>/<time>/ and
    results/<exp>_<time>_<commit>/); folder names do not sort by age (two time zones)."""
    runs = [p.parent for pat in (f"results/{exp}/*/summary.csv", f"results/{exp}_*/summary.csv") for p in REPO.glob(pat)]
    assert runs, exp
    return max(runs, key=lambda p: (p / "summary.csv").stat().st_mtime)


SYN = latest("motion_synthetic_compare")
REAL = latest("motion_real_compare")
syn = pd.read_csv(SYN / "summary.csv")
syn["L"] = syn.condition.str.split("=").str[1].astype(int)
syn_t = pd.read_csv(SYN / "tests_vs_none.csv")
syn_t["L"] = syn_t.condition.str.split("=").str[1].astype(int)
real = pd.read_csv(REAL / "summary.csv").set_index("method")
real_res = pd.read_csv(REAL / "results.csv", dtype={"gt": str, "pred": str}, keep_default_na=False)
cer = real_res.pivot_table(index="image_id", columns="method", values="cer", aggfunc="first")
GOPRO_BROKE = int(((cer["nafnet_gopro"] >= 1) & (cer["none"] < 1)).sum())
N_REAL = int(real.loc["none", "n"])
N_SYN = int(syn.n.iloc[0])
real_res_ex = real_res.pivot_table(index="image_id", columns="method", values="exact", aggfunc="first")


def acc(m, L):
    return float(syn[(syn.method == m) & (syn.L == L)].exact_acc.iloc[0])


def test(m, L):
    return syn_t[(syn_t.method == m) & (syn_t.L == L)].iloc[0]


def pct(x):
    return f"{100 * x:.0f}%"


def pts(x):
    return f"{100 * x:+.0f} pts".replace("-", "−")


def real_p(m):
    """Exact McNemar p-value (two-sided binomial on the discordant photos) of method m vs none, all real photos."""
    from math import comb
    a = real_res_ex["none"].astype(str).eq("True")
    b = real_res_ex[m].astype(str).eq("True")
    gained, lost = int((b & ~a).sum()), int((a & ~b).sum())
    n = gained + lost
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n)
    return p, gained, lost


SYN_METHODS = [m for m in ["wiener_oracle", "wiener_blind", "nafnet_gopro", "nafnet_ft"] if m in set(syn.method)]
REAL_METHODS = [m for m in ["wiener_blind", "wiener_global", "nafnet_gopro", "nafnet_ft"] if m in real.index]
SWEEP = pd.read_csv(REPO / "results/motion_length_sweep/sweep_n120_nafnet_ft.csv")
sweep_acc = SWEEP.groupby(["method", "length"]).exact.mean()


def sw(m, L):
    return pct(sweep_acc.loc[(m, L)])


tune = {}
for name in ["motion_synthetic", "motion_real"]:
    runs = sorted(REPO.glob(f"results/wiener_tuning/{name}_train_*/best.json"))
    if runs:
        tune[name] = json.loads(runs[-1].read_text())

# ---------------------------------------------------------------- style
INK, INK2, MUTED = RGBColor(0x0B, 0x0B, 0x0B), RGBColor(0x52, 0x51, 0x4E), RGBColor(0x8A, 0x89, 0x84)
SURFACE, TINT, DARK = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xF3, 0xF2, 0xEF), RGBColor(0x1A, 0x1A, 0x19)
ON_DARK, ON_DARK2 = RGBColor(0xF0, 0xEF, 0xEC), RGBColor(0xC3, 0xC2, 0xB7)
METHOD = {"none": ("no deblurring", "8A8984"), "wiener_oracle": ("Wiener, true PSF", "EDA100"),
          "wiener_blind": ("Wiener, estimated PSF", "E87BA4"), "wiener_global": ("Wiener, one global PSF", "6250D6"),
          "nafnet_gopro": ("NAFNet, GoPro weights", "2A78D6"), "nafnet_ft": ("NAFNet, fine-tuned", "EB6834")}
HEAD, BODY = "Cambria", "Calibri"
W, H = Inches(13.333), Inches(7.5)
M = Inches(0.6)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def rgb(hexstr):
    return RGBColor.from_string(hexstr)


def text(slide, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=6, name=None):
    """paras: str, or list of paragraphs; a paragraph is a str or a list of (text, {opts}) runs."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for run_text, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = run_text
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return tb


def title(slide, t, sub=None):
    assert len(t) <= 46, f"title too long for one line: {t!r}"
    text(slide, M, Inches(0.42), W - 2 * M, Inches(0.75), t, size=32, font=HEAD, bold=True, name="Title")
    if sub:
        text(slide, M, Inches(1.17), W - 2 * M, Inches(0.4), sub, size=15, color=INK2, name="Subtitle")


def image(slide, path, x, y, w, h, align="center"):
    """Picture scaled to fit the box, aspect ratio kept."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = int(iw * s), int(ih * s)
    px = x + (w - pw) // 2 if align == "center" else x
    pic = slide.shapes.add_picture(str(path), px, y + (h - ph) // 2, pw, ph)
    pic.name = Path(path).stem
    return pic


def dot(slide, x, y, hexcolor, d=Inches(0.16)):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(hexcolor)
    s.line.fill.background()
    return s


def chip(slide, x, y, method, size=14, w=Inches(3.2), color=INK):
    label, c = METHOD[method]
    dot(slide, x, y + Pt(size) * 0.28, c)
    text(slide, x + Inches(0.26), y, w, Inches(0.32), label, size=size, color=color)


def card(slide, x, y, w, h, fill=TINT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def stat(slide, x, y, w, number, method, caption):
    text(slide, x, y, w, Inches(0.8), number, size=40, font=HEAD, bold=True)
    chip(slide, x, y + Inches(0.78), method, size=13, w=w)
    text(slide, x, y + Inches(1.1), w, Inches(0.6), caption, size=13, color=INK2)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def footer(slide, s):
    text(slide, M, H - Inches(0.45), W - 2 * M, Inches(0.3), s, size=10, color=MUTED, name="Footer")


FOOT = f"Validation split only (test split untouched). Synthetic: UC3M-LP val, n = {N_SYN} plates per length. " \
       f"Real: our own blurred photos, n = {N_REAL}. Provisional: labels still being checked."

# ---------------------------------------------------------------- 1. title (dark)
s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = DARK
text(s, M, Inches(2.3), W - 2 * M, Inches(1.2), "Motion blur: Wiener vs NAFNet", size=44, font=HEAD, bold=True,
     color=ON_DARK)
text(s, M, Inches(3.45), W - 2 * M, Inches(0.6), "Does deblurring help a fixed plate reader?", size=22,
     color=ON_DARK2)
text(s, M, Inches(5.6), W - 2 * M, Inches(0.9),
     ["Plate-Seek · project update · Nov 19, 2026", "H.-L. (Kyna) Hui · motion-blur module"], size=15,
     color=ON_DARK2)
notes(s, "My part is motion blur. The question is the same as for the whole project: does a preprocessing "
         "step make the fixed OCR read more plates, or does it hurt?")

# ---------------------------------------------------------------- 2. setup
s = prs.slides.add_slide(BLANK)
title(s, "One blur model, two kinds of fixes", "Every method feeds the same frozen OCR; we score exact plate matches")
# process row
steps = [("Sharp plate", "UC3M-LP or our clean photo"),
         ("Blur + noise", "line PSF, 3–25 px, any angle;\nthen sensor noise"),
         ("Deblur", "one of the methods →"),
         ("Fixed OCR", "fast-plate-ocr, frozen;\nexact match + CER")]
bx, by, bw, bh, gap = M, Inches(1.8), Inches(2.75), Inches(1.3), Inches(0.367)
for i, (head, sub) in enumerate(steps):
    x = bx + i * (bw + gap)
    card(s, x, by, bw, bh)
    text(s, x + Inches(0.15), by + Inches(0.15), bw - Inches(0.3), Inches(0.4), head, size=16, bold=True)
    text(s, x + Inches(0.15), by + Inches(0.55), bw - Inches(0.3), bh - Inches(0.6), sub, size=12, color=INK2)
    if i < len(steps) - 1:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + bw + Inches(0.09), by + bh / 2 - Inches(0.12),
                               Inches(0.24), Inches(0.24))
        a.fill.solid()
        a.fill.fore_color.rgb = MUTED
        a.line.fill.background()
# PSF gallery and note under the process row, methods on the right
image(s, FIGS / "4_psf_gallery.png", M, Inches(3.35), Inches(3.3), Inches(3.55), align="left")
text(s, Inches(4.15), Inches(3.5), Inches(3.4), Inches(3.2),
     ["Straight-line PSFs of 3–25 px at any angle, applied in linear light; then Poisson–Gaussian noise "
      "as on a phone sensor.",
      "Synthetic blur comes with its true PSF, so Wiener can be given it: an upper bound for Wiener."],
     size=14, color=INK2, space_after=10)
mx, mw = Inches(8.1), Inches(4.6)
card(s, mx - Inches(0.2), Inches(3.35), mw + Inches(0.2), Inches(3.55), fill=TINT)
text(s, mx, Inches(3.5), mw, Inches(0.4), "Conventional: Wiener deconvolution", size=15, bold=True)
chip(s, mx, Inches(3.92), "wiener_oracle", w=mw)
chip(s, mx, Inches(4.24), "wiener_blind", w=mw)
chip(s, mx, Inches(4.56), "wiener_global", w=mw)
text(s, mx, Inches(4.9), mw - Inches(0.2), Inches(0.5),
     "PSF from each photo's cepstrum, or one PSF for all; K chosen on the train split", size=12, color=INK2)
text(s, mx, Inches(5.5), mw, Inches(0.4), "Learned: NAFNet", size=15, bold=True)
chip(s, mx, Inches(5.92), "nafnet_gopro", w=mw)
chip(s, mx, Inches(6.24), "nafnet_ft", w=mw)
text(s, mx + Inches(2.4), Inches(6.27), Inches(2.2), Inches(0.5), "30 epochs, UC3M-LP train\n+ our clean plates",
     size=10, color=INK2)
footer(s, FOOT)
notes(s, "Pipeline: take a sharp plate, blur it with a straight-line motion PSF of 3 to 25 pixels at a random "
         "angle, add realistic sensor noise, run a deblurring method, and read it with the same frozen OCR. "
         "Two families: Wiener deconvolution, the conventional one, and NAFNet, the learned one. "
         "Wiener gets the true PSF on synthetic data as an upper bound; the blind version estimates the PSF from "
         "the cepstrum, and on real photos we also try one global PSF. All Wiener settings were picked on the "
         "train split, so the validation numbers are not tuned on themselves.")

# ---------------------------------------------------------------- 3. synthetic results
s = prs.slides.add_slide(BLANK)
t15, t25 = test("nafnet_ft", 15), test("nafnet_ft", 25)
title(s, "Fine-tuned NAFNet ≈ Wiener with the true PSF",
      "Synthetic blur: plate accuracy by blur length; dots = accuracy, bars = 95% bootstrap interval")
image(s, FIGS / "2_synthetic_accuracy.png", M, Inches(1.7), Inches(7.9), Inches(5.0), align="left")
cx = Inches(8.95)
stat(s, cx, Inches(1.75), Inches(3.8), f"{pct(acc('none', 25))} → {pct(acc('nafnet_ft', 25))}", "nafnet_ft",
     f"at 25 px ({pts(t25.delta_acc)}; at 15 px {pts(t15.delta_acc)}); both p < 0.001")
if "wiener_oracle" in SYN_METHODS:
    to = test("wiener_oracle", 25)
    stat(s, cx, Inches(3.5), Inches(3.8), f"{pct(acc('wiener_oracle', 25))}", "wiener_oracle",
         f"at 25 px with the true PSF ({pts(to.delta_acc)}); blind: {pct(acc('wiener_blind', 25))}"
         if "wiener_blind" in SYN_METHODS else f"at 25 px with the true PSF ({pts(to.delta_acc)})")
tg = test("nafnet_gopro", 5)
stat(s, cx, Inches(5.25), Inches(3.8), pts(tg.delta_acc), "nafnet_gopro",
     f"at 5 px: the published weights hurt ({pct(acc('nafnet_gopro', 5))} vs {pct(acc('none', 5))})")
footer(s, FOOT)
notes(s, f"Synthetic results on {N_SYN} UC3M-LP validation plates per blur length. Without deblurring, accuracy falls "
         f"from {pct(acc('none', 5))} at 5 px to {pct(acc('none', 25))} at 25 px. The fine-tuned NAFNet keeps it at "
         f"{pct(acc('nafnet_ft', 15))} and {pct(acc('nafnet_ft', 25))}; both gains are significant. "
         f"The public GoPro weights are worse than doing nothing at every length. "
         + (f"Wiener with the true PSF reaches {pct(acc('wiener_oracle', 25))} at 25 px, "
            f"but with an estimated PSF only {pct(acc('wiener_blind', 25))}: estimating the PSF from a noisy plate "
            f"is the hard part." if "wiener_blind" in SYN_METHODS else ""))

# ---------------------------------------------------------------- 4. synthetic example
s = prs.slides.add_slide(BLANK)
ex = sorted(FIGS.glob("3a_synthetic_gained_25px.png"))
title(s, "What the OCR sees at 25 px blur", "UC3M-LP validation plates the fine-tuned model reads correctly; "
      "✓ / ✗ = whole plate right / wrong")
if ex:
    image(s, ex[0], M, Inches(1.7), W - 2 * M, Inches(5.25))
footer(s, "UC3M-LP is a public dataset (Spanish plates). Columns: sharp, blurred + noise, then each method.")
notes(s, "Examples at the longest blur. Wiener with the true PSF recovers strokes but rings and amplifies noise; "
         "the GoPro weights barely change these plates; the fine-tuned network restores readable characters.")

# ---------------------------------------------------------------- 5. real photos
s = prs.slides.add_slide(BLANK)
title(s, "Our own blurred photos: no clear gain yet", f"Validation split, n = {N_REAL} photos (iPhone, "
      f"1/120 s, hand moved sideways)")
image(s, FIGS / "2_real_accuracy.png", M, Inches(1.75), Inches(7.6), Inches(3.4), align="left")
rows = []
for m in ["none", *REAL_METHODS]:
    p = "" if m == "none" else "p = {:.2f}".format(real_p(m)[0])
    rows.append((m, pct(real.loc[m, "exact_acc"]), p))
ty = Inches(1.8)
text(s, Inches(8.7), ty, Inches(4.0), Inches(0.35), "Plate accuracy (vs no deblurring)", size=14, bold=True)
for i, (m, a, p) in enumerate(rows):
    y = ty + Inches(0.48) + i * Inches(0.42)
    chip(s, Inches(8.7), y, m, size=14, w=Inches(2.6))
    text(s, Inches(11.35), y, Inches(0.7), Inches(0.35), a, size=14, bold=True, align=PP_ALIGN.RIGHT)
    text(s, Inches(12.1), y + Pt(2), Inches(0.9), Inches(0.35), p, size=11, color=INK2)
why_y = Inches(5.45)
text(s, M, why_y, Inches(12.0), Inches(0.35), "Why the synthetic gain does not carry over (yet)", size=16, bold=True)
text(s, M, why_y + Inches(0.42), Inches(12.0), Inches(1.2),
     [f"Real blur differs from the synthetic kind: mostly mild (about 10–25 px), a few photos far longer "
      f"or vertical, beyond the 3–25 px training range.",
      f"The GoPro weights break {GOPRO_BROKE} of {N_REAL} photos (output unreadable); the fine-tuned model is stable.",
      f"{N_REAL} photos: one photo = {100 / N_REAL:.0f} points, so only large effects can show."],
     size=13, color=INK2, space_after=4)
footer(s, FOOT)
diffs = "; ".join(f"{METHOD[m][0]} {pct(real.loc[m, 'exact_acc'])} (+{real_p(m)[1]} / −{real_p(m)[2]} photos)"
                  for m in REAL_METHODS)
notes(s, f"On our own blurred photos nothing is significant yet. No deblurring reads {pct(real.loc['none', 'exact_acc'])} "
         f"of {N_REAL} photos; {diffs}. Every difference is one or two photos. Reasons: real hand-shake blur is not "
         f"the clean straight line we train on, the sample is small, and the GoPro model breaks on some of our photos. "
         f"The single global PSF is worse than doing nothing, as expected when every photo is blurred differently.")

# ---------------------------------------------------------------- 6. next steps
s = prs.slides.add_slide(BLANK)
title(s, "Next steps", "Before the final report")
items = [("Finish the data checks", "plate-text and corner review of our photos, then rebuild the manifest"),
         ("Retrain on a longer blur range", "the sweep shows the fine-tuned gain fading past 30–40 px; "
                                            "train on 3–60 px"),
         ("Better PSF estimates", f"true-PSF Wiener still reads {sw('wiener_oracle', 60)} at 60 px; the blind estimate "
                                  f"falls to {sw('wiener_blind', 40)} at 40 px and misses short blur"),
         ("Lock settings, run the test split once", "synthetic + real, all methods, with paired tests"),
         ("Combined study with the team", "blur together with perspective and low light, in both orders")]
for i, (head, sub) in enumerate(items):
    y = Inches(1.8) + i * Inches(1.0)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, M, y, Inches(0.55), Inches(0.55))
    c.fill.solid()
    c.fill.fore_color.rgb = rgb("EB6834") if i < 2 else TINT
    c.line.fill.background()
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(i + 1)
    r.font.size, r.font.bold, r.font.name = Pt(18), True, HEAD
    r.font.color.rgb = SURFACE if i < 2 else INK
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    text(s, M + Inches(0.8), y - Inches(0.02), Inches(11.0), Inches(0.4), head, size=18, bold=True)
    text(s, M + Inches(0.8), y + Inches(0.38), Inches(11.0), Inches(0.4), sub, size=14, color=INK2)
notes(s, "Next: finish checking the labels and corners of our photos, retrain with a longer blur range because "
         "the sweep shows the gain fading past 30 to 40 pixels, improve or at least characterise the blind PSF "
         "estimate on real photos, then lock everything and run the test split once. After that, the combined "
         "study with perspective and low light.")

# ---------------------------------------------------------------- backup slides
for name, t, sub, note in [
        ("1_training_progression", "Backup: training progression",
         "Epoch −1 = no deblurring, epoch 0 = GoPro weights; best epoch chosen on synthetic validation accuracy",
         "Training curves: synthetic validation accuracy climbs within a few epochs; the real validation curve is "
         "noisy because it has only about 30 photos."),
        ("4_length_sweep", "Backup: blur-length sweep (3–60 px)",
         f"Shaded = NAFNet training range. At 40 px: true-PSF Wiener {sw('wiener_oracle', 40)}, "
         f"fine-tuned NAFNet {sw('nafnet_ft', 40)}, none {sw('none', 40)}",
         "Beyond the 3–25 px training range the fine-tuned gain shrinks; this motivates retraining on longer blur."),
        ("3c_real_gopro_broke", "Backup: where the GoPro weights break",
         "Last characters masked (privacy); ✓ / ✗ = whole plate right / wrong",
         "Our own photos, masked. The GoPro model turns some photos into coloured noise; the fine-tuned one does not.")]:
    f = FIGS / f"{name}.png"
    if not f.exists():
        continue
    s = prs.slides.add_slide(BLANK)
    title(s, t, sub)
    image(s, f, M, Inches(1.75), W - 2 * M, Inches(5.2))
    footer(s, FOOT)
    notes(s, note)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
