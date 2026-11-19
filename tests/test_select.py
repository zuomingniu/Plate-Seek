import pandas as pd

from alpr.pipeline import add_selection


def test_selection_keeps_most_confident_candidate():
    df = pd.DataFrame({
        "condition": ["c"] * 4, "image_id": ["a", "a", "b", "b"], "method": ["none", "clahe"] * 2,
        "pred": ["X1", "X2", "Y1", "Y2"], "exact": [False, True, True, False],
        "conf_mean": [0.5, 0.9, 0.8, 0.8], "conf_min": [0.1, 0.2, 0.3, 0.3], "runtime_ms": [1.0, 2.0, 1.0, 2.0],
    })
    out = add_selection(df, {"pick": {"from": ["none", "clahe"], "score": "mean"}})
    pick = out[out.method == "pick"].set_index("image_id")
    assert pick.loc["a", "pred"] == "X2" and pick.loc["a", "selected"] == "clahe"
    assert pick.loc["b", "pred"] == "Y1"  # tie -> earlier candidate
    assert pick.loc["a", "runtime_ms"] == 3.0
    assert len(out) == 6
