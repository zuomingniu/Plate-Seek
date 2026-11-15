from pathlib import Path

from alpr.config import load_config
from alpr.ocr import ConstantOCR
from alpr.pipeline import expand_conditions, run_experiment
from alpr.summary import summarize

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_expand_conditions():
    conds = expand_conditions([{"name": "low_light", "params": {"exposure": [0.5, 0.1], "full_well": {"uniform": [500, 2000]}}}])
    assert len(conds) == 2
    assert conds[0][0] == "exposure=0.5" and conds[1][0] == "exposure=0.1"
    full = expand_conditions([{"name": "low_light", "params": {"exposure": 0.1, "full_well": {"uniform": [500, 2000]}}}])
    assert "U(500,2000)" in full[0][0]
    assert expand_conditions(None)[0][0] == "clean"


def test_all_configs_load_and_run(samples):
    for name in ["sanity", "motion", "geometry", "lowlight", "lowlight_blind",
                 "real_motion", "real_geometry", "real_lowlight"]:
        cfg = load_config(CONFIGS / f"{name}.yaml")
        df = run_experiment(cfg, recognizer=ConstantOCR("ABC1234"), samples=samples, progress=False)
        n_cond = len(expand_conditions(cfg.get("degradation")))
        assert len(df) == len(samples) * n_cond * len(cfg["methods"])
        table = summarize(df, n_boot=50)
        assert set(table["method"]) == set(cfg["methods"])
        # ConstantOCR is right only for the first sample
        assert abs(df["exact"].mean() - 1 / 3) < 1e-9


def test_ocr_view_crops_wide_images():
    import numpy as np

    from alpr.pipeline import ocr_view

    img = np.zeros((300, 600, 3), np.uint8)
    corners = np.array([[200, 100], [400, 100], [400, 200], [200, 200]], np.float32)
    v = ocr_view(img, corners, 0.25)
    assert v.shape[:2] == (150, 300)  # 100 + 2*25, 200 + 2*50
    assert ocr_view(img, None, 0.25) is img and ocr_view(img, corners, None) is img
