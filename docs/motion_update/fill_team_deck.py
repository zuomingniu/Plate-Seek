"""Fill Kyna's parts of the team deck ("Plate & Seek — ECE 253 Project Update.pptx") in a COPY.

    python docs/motion_update/fill_team_deck.py "<team deck.pptx>" "<filled copy.pptx>"      # from the repo root

Needs python-pptx and pandas, and the two figures from docs/motion_update/make_team_figures.py.
Every number is read from the result files (validation split), never typed in:
  slide 3   Wiener card: K is tuned on the training split (the deck said validation)
  slide 6   DAY card: our day captures (own_crops.csv for Kyna, Yuxin's corners.csv in the shared folder)
  slide 7   motion-blur results: headline, chart, example strip, three numbers, issues, speaker notes
  slide 10  MOTION BLUR column and the matching sentence of the speaker notes
The original file is not modified; slides 1, 2, 4, 5, 8, 9, 11 and 12 are left exactly as they are.
"""
import copy
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
REPO = Path(__file__).resolve().parents[2]
FIGS = REPO / "results/figures/motion_update"


# ---------------------------------------------------------------- numbers
def latest(pattern):
    return sorted((REPO / "results").glob(pattern))[-1]


SYN, REAL = latest("motion_synthetic_compare/*/"), latest("motion_real_compare/*/")
syn = pd.read_csv(SYN / "summary.csv")
syn["L"] = syn.condition.str.split("=").str[1].astype(int)
tests = pd.read_csv(SYN / "tests_vs_none.csv")
tests["L"] = tests.condition.str.split("=").str[1].astype(int)
real = pd.read_csv(REAL / "summary.csv").set_index("method")
real_res = pd.read_csv(REAL / "results.csv")
sweep = pd.read_csv(REPO / "results/motion_length_sweep/sweep_n120_nafnet_ft.csv").groupby(["method", "length"]).exact.mean()
N_SYN, N_REAL = int(syn.n.iloc[0]), int(real.loc["none", "n"])


def acc(m, L):
    return 100 * float(syn[(syn.method == m) & (syn.L == L)].exact_acc.iloc[0])


def test(m, L):
    return tests[(tests.method == m) & (tests.L == L)].iloc[0]


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"  # spaces made non-breaking by nb()


def r(m):
    return 100 * float(real.loc[m, "exact_acc"])


ex = real_res.pivot_table(index="image_id", columns="method", values="exact", aggfunc="first").astype(bool)
cer = real_res.pivot_table(index="image_id", columns="method", values="cer", aggfunc="first")
net = {m: int((ex[m] & ~ex["none"]).sum()) - int((~ex[m] & ex["none"]).sum()) for m in ex.columns if m != "none"}
GOPRO_BROKE = int(((cer["nafnet_gopro"] >= 1) & (cer["none"] < 1)).sum())
for m in ("wiener_blind", "nafnet_ft"):  # the claims below need these to hold; stop if the results change
    assert test(m, 25).p_mcnemar < 0.001 and test(m, 15).p_mcnemar < 0.001, m
assert round(r("wiener_blind")) == round(r("nafnet_ft")), "real-photo tile assumes both methods tie"
assert all(acc("nafnet_gopro", L) < acc("none", L) for L in (5, 15, 25))
assert test("wiener_blind", 5).delta_acc < 0 and test("nafnet_gopro", 5).delta_acc < 0
assert abs(sweep[("nafnet_ft", 40)] - sweep[("none", 40)]) < 0.05

own = pd.read_csv(REPO / "data/manifests/own_crops.csv", dtype=str)
kyna = own.artifact.value_counts()
yuxin = pd.read_csv(REPO.parent / "Yuxin/annotations/corners.csv", dtype=str)
Y_PHOTOS, Y_CARS = len(yuxin), yuxin.image_id.str.split("_").str[0].nunique()
DAY_PHOTOS, DAY_CARS = len(own) + Y_PHOTOS, own.plate_id.nunique() + Y_CARS

# ---------------------------------------------------------------- helpers
prs = Presentation(SRC)


def slide(n):
    return prs.slides[n - 1]


def shape(s, name):
    hits = [sh for sh in s.shapes if sh.name == name]
    assert len(hits) == 1, (name, len(hits))
    return hits[0]


def set_text(sh, text, expect=None):
    """Replace the text of a one-paragraph shape, keeping the first run's formatting."""
    tf = sh.text_frame
    if expect is not None:
        assert expect in tf.text, f"{sh.name}: expected {expect!r}, found {tf.text!r}"
    p = tf.paragraphs[0]
    p.runs[0].text = text
    for extra in p.runs[1:]:
        extra._r.getparent().remove(extra._r)
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)


def set_bullets(sh, texts, size=None, line=None):
    paras = sh.text_frame.paragraphs
    assert len(paras) >= len(texts) and len(texts) >= 2
    for p, t in zip(paras, texts):
        p.runs[0].text = t
        if size:
            p.runs[0].font.size = Pt(size)
        if line:
            p.line_spacing = Pt(line)
    for extra in paras[len(texts):]:
        extra._p.getparent().remove(extra._p)


def place(sh, x=None, y=None, w=None, h=None):
    if x is not None:
        sh.left = Inches(x)
    if y is not None:
        sh.top = Inches(y)
    if w is not None:
        sh.width = Inches(w)
    if h is not None:
        sh.height = Inches(h)


def clone(src, s, name):
    """Copy a shape (with all its formatting) onto slide s."""
    el = copy.deepcopy(src._element)
    ids = [int(e.get("id")) for e in s.shapes._spTree.iter() if e.tag == qn("p:cNvPr")]
    c = el.find(".//" + qn("p:cNvPr"))
    c.set("id", str(max(ids) + 1))
    c.set("name", name)
    s.shapes._spTree.append(el)
    return [sh for sh in s.shapes if sh.name == name][-1]


def same_colour(sh, ref):
    """Give sh's first run the text colour of ref's first run (placeholders are grey, finished tiles navy)."""
    sh.text_frame.paragraphs[0].runs[0].font.color.rgb = ref.text_frame.paragraphs[0].runs[0].font.color.rgb


def nb(text):
    """Keep short groups such as 'p < 0.001', '25 px' and 'n = 35' on one line."""
    for a in ("p < ", "p = ", "n = ", "< 0", " px", " pts"):
        text = text.replace(a, a.replace(" ", "\u00a0"))
    return text


def remove(sh):
    sh._element.getparent().remove(sh._element)


def solid(sh):
    for d in sh._element.iter(qn("a:prstDash")):
        d.set("val", "solid")


def picture(s, path, x, y, w, name, alt):
    pic = s.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def set_notes(s, text):
    tf = s.notes_slide.notes_text_frame
    assert len(tf.paragraphs) == 1 and len(tf.paragraphs[0].runs) == 1
    tf.paragraphs[0].runs[0].text = text


def replace_in_notes(s, old, new):
    run = s.notes_slide.notes_text_frame.paragraphs[0].runs[0]
    assert old in run.text, f"notes: {old!r} not found"
    run.text = run.text.replace(old, new)


# ---------------------------------------------------------------- slide 3: where K is tuned
s = slide(3)
t = shape(s, "Text 7")
set_text(t, t.text_frame.text.replace("K tuned on validation.", "K tuned on training plates."), expect="K tuned on validation.")
replace_in_notes(s, "tune the noise constant K on validation data", "tune the noise constant K on training plates")

# ---------------------------------------------------------------- slide 6: day captures
s = slide(6)
set_text(shape(s, "Text 8"), f"{DAY_PHOTOS} photos", expect="[__ photos]")
same_colour(shape(s, "Text 8"), shape(s, "Text 4"))
cap = shape(s, "Text 9")
set_text(cap, f"{DAY_CARS} cars · blurred {kyna['blur']} · oblique {kyna['perspective'] + Y_PHOTOS} · "
              f"both {kyna['blur+perspective']} · clean {kyna['clean']}", expect="[__] cars")
place(cap, h=0.55)
replace_in_notes(s, "[__] photos of [__] cars", f"{DAY_PHOTOS} photos of {DAY_CARS} cars")
replace_in_notes(s, "To fill (Kyna / Yuxin Xie): the [__] fields in the DAY card and in the script.",
                 f"Day numbers, counted 11/18 from the shared folder: Kyna {len(own)} photos of {own.plate_id.nunique()} cars "
                 f"(clean {kyna['clean']}, blurred {kyna['blur']}, oblique {kyna['perspective']}, both "
                 f"{kyna['blur+perspective']}); Yuxin Xie {Y_PHOTOS} photos of {Y_CARS} cars, all counted as oblique. "
                 f"Yuxin Xie: please check your {Y_PHOTOS} / {Y_CARS}.")

# ---------------------------------------------------------------- slide 7: motion-blur results
s = slide(7)
set_text(shape(s, "Text 1"), "Large gains on synthetic blur, none yet on real photos", expect="[Headline")
for name in ("Shape 2", "Text 3", "Text 4"):  # the dashed chart frame and its placeholder text
    remove(shape(s, name))
head = clone(shape(slide(9), "Text 2"), s, "Chart header")
set_text(head, f"Synthetic blur · {N_SYN} validation plates per length")
place(head, 0.89, 1.68, 7.2, 0.31)
picture(s, FIGS / "team_slide7_chart.png", 0.89, 2.05, 7.2, "Chart: accuracy vs blur length",
        f"Plate accuracy versus blur length on {N_SYN} UC3M-LP validation plates. At 5, 15 and 25 pixels: "
        + "; ".join(f"{label} {acc(m, 5):.0f}, {acc(m, 15):.0f}, {acc(m, 25):.0f} percent" for m, label in [
            ("none", "no processing"), ("wiener_oracle", "Wiener with the true PSF"),
            ("wiener_blind", "Wiener with the estimated PSF"), ("nafnet_gopro", "NAFNet with GoPro weights"),
            ("nafnet_ft", "fine-tuned NAFNet")]) + ".")
picture(s, FIGS / "team_slide7_strip.png", 0.89, 5.45, 7.2, "Example strip",
        "One UC3M-LP validation plate at 25 pixels of blur: unreadable as blurred and after NAFNet with GoPro "
        "weights; read correctly after Wiener with the estimated PSF and after the fine-tuned NAFNet.")
foot = clone(shape(slide(11), "Text 2"), s, "Strip caption")
set_text(foot, "One UC3M-LP validation plate at 25 px (the dataset masks two characters)")
foot.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
place(foot, 0.89, 6.5, 7.2, 0.26)

tiles = [("Shape 5", "Text 6", "Text 7", f"{acc('none', 25):.0f} → {acc('wiener_blind', 25):.0f}%",
          f"Wiener, estimated PSF, at 25 px · {p_text(test('wiener_blind', 25).p_mcnemar)} (true PSF: "
          f"{acc('wiener_oracle', 25):.0f}%)"),
         ("Shape 8", "Text 9", "Text 10", f"{acc('none', 25):.0f} → {acc('nafnet_ft', 25):.0f}%",
          f"NAFNet, fine-tuned, at 25 px · {p_text(test('nafnet_ft', 25).p_mcnemar)}"),
         ("Shape 11", "Text 12", "Text 13", f"{r('none'):.0f} → {r('nafnet_ft'):.0f}%",
          f"Real blurred photos, n = {N_REAL}, either method · not significant")]
for k, (box, num, capn, big, small) in enumerate(tiles):  # same tile geometry as the low-light slide
    y = 1.68 + 1.26 * k
    b = shape(s, box)
    place(b, y=y, h=1.12)
    solid(b)
    set_text(shape(s, num), big, expect="[__")
    same_colour(shape(s, num), shape(slide(9), "Text 17"))
    place(shape(s, num), y=y + 0.12)
    set_text(shape(s, capn), nb(small))
    place(shape(s, capn), y=y + 0.48, h=0.55)

card = clone(shape(s, "Shape 5"), s, "Issues card")
place(card, 8.45, 5.46, 3.99, 1.32)
label = clone(shape(slide(3), "Text 5"), s, "Issues label")
set_text(label, "POTENTIAL ISSUES")
place(label, 8.61, 5.58, 3.7, 0.24)
bullets = clone(shape(slide(10), "Text 5"), s, "Issues list")
set_bullets(bullets, [nb(f"GoPro weights hurt: {100 * test('nafnet_gopro', 5).delta_acc:+.0f} pts at 5 px".replace("-", "−")),
                      nb(f"Estimated PSF hurts at 5 px: {100 * test('wiener_blind', 5).delta_acc:+.0f} pts".replace("-", "−")),
                      nb("NAFNet gain is gone by 40 px blur")], size=13, line=17.5)
for p in bullets.text_frame.paragraphs[1:]:
    p.space_before = Pt(2)
place(bullets, 8.66, 5.87, 3.7, 0.85)
remove(shape(s, "Text 14"))  # the dashed "[Potential issues]" placeholder

a5, a25 = acc("none", 5), acc("none", 25)
set_notes(s, (
    f"SPEAKER: Kyna · 1:00 (total 5:25) “Here are our first motion-blur results, all on validation data. The chart "
    f"shows {N_SYN} UC3M plates with synthetic blur. With no processing, accuracy falls from {a5:.0f}% at 5 pixels to "
    f"{a25:.0f}% at 25. Wiener with a PSF estimated from each image brings that back to {acc('wiener_blind', 25):.0f}%, "
    f"and to {acc('wiener_oracle', 25):.0f}% if we hand it the true PSF. NAFNet with the public GoPro weights is worse "
    f"than doing nothing. After fine-tuning on blurred plates it reaches {acc('nafnet_ft', 25):.0f}% — as good as "
    f"Wiener with the true PSF, without being told the PSF. Both gains are significant. On our own blurred photos it "
    f"is a different story: {r('none'):.0f} to {r('nafnet_ft'):.0f}% on {N_REAL} photos, which is one photo, so not "
    f"significant. The main issues: the pretrained network hurts, the PSF estimate fails on short blur, and the "
    f"fine-tuned gain disappears beyond the blur lengths it was trained on.” → Hand over to Yuxin Xie. "
    f"Note: validation split only; the test split is untouched. Wiener's K and its confidence threshold were picked "
    f"on the training split. McNemar vs. no processing: fine-tuned NAFNet and Wiener with the estimated PSF both "
    f"p < 0.001 at 15 and 25 px. If asked: GoPro weights also turn {GOPRO_BROKE} of {N_REAL} real photos into "
    f"unreadable output; at 40 px (sweep, 120 plates) fine-tuned NAFNet reads {100 * sweep[('nafnet_ft', 40)]:.0f}% vs. "
    f"{100 * sweep[('none', 40)]:.0f}% unprocessed, while Wiener with the true PSF still reads "
    f"{100 * sweep[('wiener_oracle', 40)]:.0f}%; real photos by method: none {r('none'):.0f}%, Wiener estimated PSF "
    f"{r('wiener_blind'):.0f}%, Wiener one global PSF {r('wiener_global'):.0f}%, GoPro {r('nafnet_gopro'):.0f}%, "
    f"fine-tuned {r('nafnet_ft'):.0f}% (net {net['nafnet_ft']:+d} photo). Labels of our own photos are still being "
    f"checked, so the real numbers can move by a photo."))

# ---------------------------------------------------------------- slide 10: next steps for motion blur
s = slide(10)
set_bullets(shape(s, "Text 5"), ["Finish label and corner checks", "Retrain NAFNet on longer blur (to 60 px)",
                                 "Better PSF estimate for Wiener"])
replace_in_notes(s, "each of us completes both methods: Yuxin and I finish our own captures, I run Wiener and NAFNet "
                    "for blur, Yuxin compares contour and CNN corners,",
                 "each of us finishes their artifact: I check the labels of my photos, retrain NAFNet on longer "
                 "blur and improve the PSF estimate for Wiener; Yuxin finishes her captures and compares contour "
                 "and CNN corners;")

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT}\n  day captures: {DAY_PHOTOS} photos, {DAY_CARS} cars (Kyna {len(own)}/{own.plate_id.nunique()}, "
      f"Yuxin {Y_PHOTOS}/{Y_CARS})\n  tiles: {[t[3] for t in tiles]}")
