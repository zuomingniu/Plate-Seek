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

    if not (repo_root() / "third_party/Zero-DCE_extension/Zero-DCE++/model.py").exists():
        pytest.skip("Zero-DCE++ repo not downloaded into third_party/")
    dark = low_light(plate, np.random.default_rng(0), {}, exposure=0.05)
    for wh in (None, 32):
        out = get_method("lowlight.zero_dce")(dark, {}, work_height=wh)
        assert out.shape == dark.shape and out.dtype == np.uint8
        assert out.mean() > dark.mean()


def test_slot_targets_and_loss():
    import pytest

    pytest.importorskip("torch")
    import torch

    from alpr import zero_dce as Z

    v = Z._variants("12*4")  # '*' = one slot with any character, or no slot
    assert len(v) == 2 and v[0][:4] == [1, 2, -1, 4] and v[1][:4] == [1, 2, 4, Z.PAD]
    probs = torch.full((1, Z.SLOTS, len(Z.ALPHABET)), 1e-6)
    for s, c in enumerate("124"):
        probs[0, s, Z.ALPHABET.index(c)] = 1.0
    probs[0, 3:, Z.PAD] = 1.0
    assert Z.decode(probs) == ["124"]
    assert float(Z.slot_nll(probs, ["12*4"])) < 1e-3  # the "no slot" alignment fits
    assert float(Z.slot_nll(probs, ["1234"])) > 0.5
