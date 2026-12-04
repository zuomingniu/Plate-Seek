import numpy as np
import pytest

from alpr.degrade import DEGRADATIONS, motion_blur, motion_psf
from alpr.registry import available_methods, get_method


def test_motion_psf():
    for length, angle in [(1, 0), (3, 0), (7.5, 37), (25, 90), (12, 175)]:
        k = motion_psf(length, angle)
        assert k.shape[0] == k.shape[1] and k.shape[0] % 2 == 1
        assert abs(float(k.sum()) - 1.0) < 1e-5 and k.min() >= 0
        assert np.allclose(k, k[::-1, ::-1], atol=1e-6)  # point-symmetric: correlation == convolution
    assert motion_psf(0.5, 0).shape == (1, 1)
    h = motion_psf(9, 0)  # horizontal: all mass in the middle row
    assert np.isclose(h[h.shape[0] // 2].sum(), 1.0)


def test_motion_blur(plate):
    side = {}
    a = motion_blur(plate, np.random.default_rng(1), side, length=15, angle=30)
    b = motion_blur(plate, np.random.default_rng(2), {}, length=15, angle=30)
    assert np.array_equal(a, b) and a.shape == plate.shape and a.dtype == np.uint8  # deterministic
    assert side["psf"].sum() == pytest.approx(1.0, abs=1e-5) and side["blur_length"] == 15
    assert "motion_blur" in DEGRADATIONS

    def sharpness(img):
        g = img.astype(np.float32).mean(2)
        return float(np.abs(np.diff(g, axis=1)).mean())

    s5 = sharpness(motion_blur(plate, None, {}, length=5, angle=0))
    s25 = sharpness(motion_blur(plate, None, {}, length=25, angle=0))
    assert sharpness(plate) > s5 > s25
    assert np.array_equal(motion_blur(plate, None, {}, length=0), plate)


def test_motion_methods_registered(plate):
    names = available_methods()
    assert "motion.nafnet" in names and "motion.resample" in names
    out = get_method("motion.resample")(plate, {}, work_height=48)
    assert out.shape == plate.shape and out.dtype == np.uint8


def test_nafnet_shapes():
    torch = pytest.importorskip("torch")
    from alpr import nafnet as N

    torch.manual_seed(0)
    net = N.NAFNet(img_channel=3, width=8, middle_blk_num=1, enc_blk_nums=[1, 1], dec_blk_nums=[1, 1]).eval()
    for h, w in [(37, 75), (64, 128)]:
        x = torch.rand(2, 3, h, w)
        with torch.no_grad():
            assert N.deblur(net, x).shape == x.shape
            assert N.deblur(net, x, work_height=24).shape == x.shape
    local = N.to_local(N.NAFNet(img_channel=3, width=8, enc_blk_nums=[1, 1], dec_blk_nums=[1, 1]), (1, 3, 32, 64))
    with torch.no_grad():
        assert local(torch.rand(1, 3, 90, 200)).shape == (1, 3, 90, 200)  # larger than the window: local pooling


def test_nafnet_gopro_weights(plate):
    """Runs only when torch and weights/nafnet_gopro_width32.pth are present."""
    pytest.importorskip("torch")
    from alpr import nafnet as N
    from alpr.data import repo_root

    if not (repo_root() / N.GOPRO_WEIGHTS).exists():
        pytest.skip("GoPro weights not downloaded (weights/README.md)")
    out = get_method("motion.nafnet")(plate, {}, device="cpu")
    assert out.shape == plate.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - plate.astype(int)).mean() < 5  # a sharp plate stays (nearly) unchanged


def test_wiener(plate):
    from alpr.methods.motion import wiener_deconvolve

    side = {}
    blurred = motion_blur(plate, None, side, length=9, angle=0)
    wiener = get_method("motion.wiener")
    aux = {"psf": side["psf"]}
    out = wiener(blurred, aux, k=1e-2)  # true PSF (oracle)
    assert out.shape == plate.shape and out.dtype == np.uint8 and aux["deblurred"]

    def err(x):
        return float(np.abs(x.astype(np.float32) - plate.astype(np.float32)).mean())

    assert err(out) < err(blurred)  # closer to the sharp plate than the blurred input
    assert np.array_equal(wiener_deconvolve(blurred, side["psf"], 1e-2), out)
    assert np.array_equal(wiener(blurred, {}), blurred)  # no PSF and no settings: unchanged
    glob = wiener(blurred, {}, length=9, angle=0, k=1e-2)  # one fixed PSF = the true one here
    assert np.array_equal(glob, out)


def test_estimate_motion():
    import cv2

    from alpr.methods.motion import estimate_motion

    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur((rng.random((256, 384, 3)) * 255).astype(np.uint8), (0, 0), 1.0)
    for length, angle in [(15, 30), (21, 120)]:
        L, a, depth = estimate_motion(motion_blur(tex, None, {}, length=length, angle=angle))
        assert abs(L - length) <= 1.5 and abs((a - angle + 90) % 180 - 90) <= 6 and depth > 3
    aux = {}
    out = get_method("motion.wiener")(tex, aux, estimate=True, min_depth=1e9)  # never confident enough
    assert np.array_equal(out, tex) and aux["deblurred"] is False and "est_length" in aux


MOTION_CONFIGS = ["motion.yaml", "motion_compare.yaml", "real_motion.yaml", "real_motion_compare.yaml",
                  "motion_long.yaml", "motion_long_compare.yaml", "real_motion_long_compare.yaml",
                  "final_motion.yaml", "final_motion_real.yaml"]


@pytest.mark.parametrize("name", MOTION_CONFIGS)
def test_motion_configs_use_real_methods_and_params(name):
    """Every step names a registered method and only parameters its function accepts: the methods
    swallow unknown keywords (**_), so a typo would otherwise run defaults under a config that says otherwise."""
    import inspect
    from pathlib import Path

    from alpr.config import load_config
    from alpr.pipeline import normalize_methods

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / name)
    assert "none" in cfg["methods"]
    for method, spec in normalize_methods(cfg["methods"], cfg.get("oracle", [])).items():
        for step in spec["steps"]:
            assert step["name"] in available_methods(), (method, step["name"])
            sig = inspect.signature(get_method(step["name"]))
            known = {p for p in sig.parameters if p not in ("image", "aux", "_")}
            unknown = set(step.get("params") or {}) - known
            assert not unknown, (method, step["name"], unknown)
    for sel, spec in (cfg.get("select") or {}).items():
        assert spec.get("from") and set(spec["from"]) <= set(cfg["methods"]), sel


def test_wiener_registered():
    assert "motion.wiener" in available_methods()


def test_committed_notebooks_have_no_outputs():
    """Executed notebooks show our own plates unmasked; only clean notebooks go to GitHub
    (keep executed copies under results/figures/, which git ignores)."""
    import json
    from pathlib import Path

    for nb in (Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"):
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        assert not any(c.get("outputs") for c in cells), nb.name


def test_estimate_motion_two_scales_long_blur():
    """The half-resolution search finds blur beyond the full-resolution cepstrum's reach (45-68 px)."""
    import cv2

    from alpr.degrade import low_light
    from alpr.methods.motion import estimate_motion

    rng = np.random.default_rng(1)
    base = cv2.resize((rng.random((64, 96, 3)) * 255).astype(np.uint8), (384, 256), interpolation=cv2.INTER_CUBIC)
    for length, angle in [(15, 100), (33, 75), (45, 60), (60, 20), (68, 150)]:
        b = motion_blur(base, np.random.default_rng(0), {}, length=length, angle=angle)
        b = low_light(b, np.random.default_rng(0), {}, exposure=1.0, full_well=1000, read_noise=0.002)
        est, ang, _ = estimate_motion(b, max_length=70, scales=(1, 2))
        assert abs(est - length) <= max(1.5, 0.05 * length), (length, est)
        assert min(abs(ang - angle), 180 - abs(ang - angle)) <= 6, (angle, ang)
    for shape in [(40, 120, 3), (12, 30, 3)]:  # tiny crops must not raise
        estimate_motion(np.full(shape, 100, np.uint8), max_length=70, scales=(1, 2))


def test_long_psf_wiener_keeps_shape():
    from alpr.methods.motion import wiener_deconvolve

    rng = np.random.default_rng(2)
    img = (rng.random((96, 288, 3)) * 255).astype(np.uint8)
    psf = motion_psf(60, 45)
    assert psf.shape == (63, 63) and abs(float(psf.sum()) - 1) < 1e-5
    assert wiener_deconvolve(img, psf, 0.01).shape == img.shape
