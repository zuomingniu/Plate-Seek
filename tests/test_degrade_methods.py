import numpy as np

from alpr.degrade import DEGRADATIONS, low_light
from alpr.registry import available_methods, get_method


def test_degradations_deterministic(plate):
    a = low_light(plate, np.random.default_rng(1), {}, exposure=0.05)
    b = low_light(plate, np.random.default_rng(1), {}, exposure=0.05)
    assert np.array_equal(a, b)
    assert a.mean() < plate.mean() / 2
    assert "low_light" in DEGRADATIONS


def test_registry():
    names = available_methods()
    for n in ["none", "lowlight.gamma", "lowlight.clahe", "lowlight.noise_aware_clahe", "lowlight.auto",
              "lowlight.zero_dce"]:
        assert n in names
    x = np.zeros((8, 8, 3), np.uint8)
    assert np.array_equal(get_method("none")(x, {}), x)


def test_zero_dce_pretrained(plate):
    """Runs only after: pip install -r requirements-ml.txt and python scripts/setup.py zerodce."""
    import pytest

    pytest.importorskip("torch")
    from alpr.data import repo_root
    from alpr.methods.lowlight import ZERO_DCE_REPO

    if not (repo_root() / ZERO_DCE_REPO / "model.py").exists():
        pytest.skip("Zero-DCE++ repo not downloaded into third_party/")
    dark = low_light(plate, np.random.default_rng(0), {}, exposure=0.05)
    out = get_method("lowlight.zero_dce")(dark, {})
    assert out.shape == dark.shape and out.dtype == np.uint8
    assert out.mean() > dark.mean()
