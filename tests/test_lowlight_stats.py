import numpy as np

from alpr.degrade import low_light, srgb_to_linear, to_float
from alpr.metrics import psnr
from alpr.methods.lowlight import estimate_poisson_gaussian, gat, gat_nlm_denoise, inverse_gat, mad_sigma
from alpr.pipeline import corner_error
from alpr.registry import get_method
from alpr.stats import compare_to_baseline, mcnemar_exact


def test_mad_sigma_gaussian():
    rng = np.random.default_rng(0)
    assert abs(mad_sigma(rng.normal(0, 5.0, (256, 256))) - 5.0) < 0.3


def test_gat_roundtrip_and_stabilisation():
    a, b = 1e-3, 0.002**2
    z = np.linspace(0.01, 1.0, 50)
    assert np.allclose(inverse_gat(gat(z, a, b), a, b), z, atol=2e-3)
    rng = np.random.default_rng(0)  # GAT makes Poisson-Gaussian noise ~unit variance
    for mu in [0.05, 0.3, 0.8]:
        y = a * rng.poisson(mu / a, 20000) + rng.normal(0, np.sqrt(b), 20000)
        assert abs(gat(y, a, b).std() - 1.0) < 0.08


def test_poisson_gaussian_fit():
    rng = np.random.default_rng(0)
    clean = np.tile(np.linspace(0.02, 0.6, 256, dtype=np.float32), (256, 1))
    a, b = 1e-3, 0.002**2
    y = a * rng.poisson(clean / a) + rng.normal(0, np.sqrt(b), clean.shape)
    a_hat, _ = estimate_poisson_gaussian(y.astype(np.float32))
    assert 0.4 * a < a_hat < 2.0 * a


def test_gat_nlm_denoise_improves(plate):
    noisy = low_light(plate, np.random.default_rng(0), {}, exposure=0.1)
    ref = low_light(plate, np.random.default_rng(0), {}, exposure=0.1, full_well=1e9, read_noise=0.0)
    den, (a, b) = gat_nlm_denoise(noisy)
    assert psnr(ref, den) > psnr(ref, noisy) + 3


def test_noise_aware_clahe_orders(plate):
    dark = low_light(plate, np.random.default_rng(0), {}, exposure=0.05)
    f = get_method("lowlight.noise_aware_clahe")
    for order in ["before", "after", "none"]:
        aux = {}
        out = f(dark, aux, order=order)
        assert out.shape == dark.shape and out.dtype == np.uint8
        assert out.mean() > dark.mean() and aux["sigma_hat"] > 0


def test_corner_error():
    true = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], np.float32)
    assert corner_error(true, true) == 0
    diag = np.hypot(100, 50)
    assert abs(corner_error(true + [3, 4], true) - 5 / diag) < 1e-6
    assert np.isnan(corner_error(None, true))


def test_stats():
    import pandas as pd

    base = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], bool)
    meth = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], bool)
    assert mcnemar_exact(base, meth) < 0.05  # 6 discordant pairs, all in favour of the method
    assert mcnemar_exact(base, base) == 1.0
    rows = [{"condition": "c", "method": m, "image_id": i, "exact": ok, "cer": 0.0 if ok else 0.5}
            for m, arr in [("none", base), ("x", meth)] for i, ok in enumerate(arr)]
    t = compare_to_baseline(pd.DataFrame(rows))
    assert len(t) == 1 and abs(t["delta_acc"].iloc[0] - 0.6) < 1e-9


def test_auto_decides_per_image(plate):
    f = get_method("lowlight.auto")
    aux = {}
    bright = (plate.astype(np.float32) * 0.9 + 20).astype(np.uint8)  # clean, well exposed
    assert np.array_equal(f(bright, aux), bright) and aux["unchanged"]
    aux = {}
    dark = low_light(plate, np.random.default_rng(0), {}, exposure=0.03)
    out = f(dark, aux)
    assert not aux["unchanged"] and aux["gamma_used"] < 1 and out.mean() > dark.mean()


def test_sampled_params_recorded(samples):
    from alpr.ocr import ConstantOCR
    from alpr.pipeline import run_experiment

    cfg = {"degradation": [{"name": "low_light", "params": {"exposure": {"choice": [1.0, 0.1]}}}],
           "methods": {"none": [], "auto": [{"name": "lowlight.auto"}]}}
    df = run_experiment(cfg, recognizer=ConstantOCR("ABC1234"), samples=samples, progress=False)
    assert set(df["exposure"]) <= {1.0, 0.1}
    assert df.loc[df.method == "auto", "aux_unchanged"].notna().all()
    assert df.loc[df.method == "none", "aux_unchanged"].isna().all()
