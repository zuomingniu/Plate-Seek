import numpy as np
import pytest

from alpr.degrade import low_light, motion_blur, motion_psf, perspective
from alpr.metrics import psnr
from alpr.registry import available_methods, get_method


def test_psf_normalised():
    for length, angle in [(1, 0), (7, 0), (15, 45), (25, 120)]:
        k = motion_psf(length, angle)
        assert abs(k.sum() - 1) < 1e-5
        assert k.shape[0] % 2 == 1


def test_degradations_deterministic(plate):
    a = motion_blur(plate, np.random.default_rng(1), {}, length=13, angle=30, noise_sigma=0.01)
    b = motion_blur(plate, np.random.default_rng(1), {}, length=13, angle=30, noise_sigma=0.01)
    assert np.array_equal(a, b)
    dark = low_light(plate, np.random.default_rng(1), {}, exposure=0.05)
    assert dark.mean() < plate.mean() / 2


def test_wiener_with_true_psf_improves(plate):
    side = {}
    blurred = motion_blur(plate, np.random.default_rng(0), side, length=15, angle=0, noise_sigma=0.001)
    restored = get_method("motion.wiener")(blurred, {"psf": side["psf"]}, K=0.005)
    assert psnr(plate, restored) > psnr(plate, blurred) + 2


def test_oracle_homography_undoes_perspective(plate):
    h, w = plate.shape[:2]
    side = {"corners": np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)}
    warped = perspective(plate, np.random.default_rng(0), side, yaw=40, pitch=10)
    assert warped.shape != plate.shape
    rect = get_method("geometry.oracle_homography")(warped, {"corners": side["corners"]}, out_h=h, aspect=w / h)
    assert rect.shape == plate.shape
    affine = get_method("geometry.oracle_affine")(warped, {"corners": side["corners"]}, out_h=h, aspect=w / h)
    assert psnr(plate, rect) > psnr(plate, affine)


def test_registry_and_stubs():
    names = available_methods()
    for n in ["none", "motion.wiener", "motion.wiener_blind", "motion.nafnet", "geometry.oracle_homography",
              "geometry.contour_corners", "geometry.cnn_corners", "lowlight.clahe",
              "lowlight.noise_aware_clahe", "lowlight.zero_dce"]:
        assert n in names
    # teammates' TODO stubs fail loudly until implemented (delete a line when you implement it)
    x = np.zeros((32, 64, 3), np.uint8)
    for n in ["motion.wiener_blind", "motion.nafnet", "geometry.contour_corners", "geometry.cnn_corners"]:
        with pytest.raises(NotImplementedError):
            get_method(n)(x, {})


def test_aspect_auto_follows_source(plate):
    h, w = plate.shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    f = get_method("geometry.oracle_homography")
    assert f(plate, {"corners": corners, "source": "openalpr_us"}, out_h=64).shape[:2] == (64, 128)
    assert f(plate, {"corners": corners, "source": "uc3m"}, out_h=64).shape[:2] == (64, 301)


def test_zero_dce_pretrained(plate):
    """Runs only after: pip install -r requirements-ml.txt and cloning the official repo."""
    pytest.importorskip("torch")
    from alpr.data import repo_root
    from alpr.methods.lowlight import ZERO_DCE_REPO

    if not (repo_root() / ZERO_DCE_REPO / "model.py").exists():
        pytest.skip("Zero-DCE++ repo not cloned into third_party/")
    dark = low_light(plate, np.random.default_rng(0), {}, exposure=0.05)
    out = get_method("lowlight.zero_dce")(dark, {})
    assert out.shape == dark.shape and out.dtype == np.uint8
    assert out.mean() > dark.mean()
