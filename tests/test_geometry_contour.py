"""geometry.contour (Yuxin Xie, 12/9): the conventional contour-based corner detector."""

import cv2
import numpy as np
import pytest

from alpr.degrade import perspective
from alpr.methods.geometry import contour, detect_plate_quad, order_corners
from alpr.pipeline import corner_error
from alpr.registry import get_method

# a 282 x 60 plate (UC3M-LP aspect 520/110) with half a plate of context on each side
PLATE = np.float32([[141, 30], [423, 30], [423, 90], [141, 90]])


def _scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.normal(90, 12, (150, 564, 3)).clip(0, 255).astype(np.uint8)   # textured car body
    x0, y0, x1, y1 = PLATE[0, 0], PLATE[0, 1], PLATE[2, 0], PLATE[2, 1]
    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (235, 235, 235), -1)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x0) + 18, int(y1)), (30, 60, 160), -1)   # EU strip
    cv2.putText(img, "1234 BCD", (int(x0) + 30, int(y1) - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3,
                cv2.LINE_AA)
    return img


def test_order_corners_any_order():
    q = order_corners(np.float32([[10, 5], [0, 0], [0, 5], [10, 0]]))
    assert np.allclose(q, [[0, 0], [10, 0], [10, 5], [0, 5]])


def test_registered():
    assert get_method("geometry.contour") is contour


def test_frontal_plate_found():
    quad = detect_plate_quad(_scene(), "uc3m")
    assert quad is not None
    assert corner_error(quad, PLATE) < 0.05   # the blue EU strip may be left out


@pytest.mark.parametrize("yaw,pitch", [(30, 0), (50, 10), (-40, 0)])
def test_oblique_plate_corners_and_warp(yaw, pitch):
    side = {"corners": PLATE.copy()}
    oblique = perspective(_scene(), np.random.default_rng(0), side, yaw=yaw, pitch=pitch)
    aux = {"source": "uc3m"}
    out = contour(oblique, aux)
    assert not aux.get("failed", False)
    assert corner_error(aux["pred_corners"], side["corners"]) < 0.05
    assert out.shape != oblique.shape and out.shape[1] > 3 * out.shape[0]   # rectified to the plate aspect
    h, w = out.shape[:2]
    assert out[h // 3:2 * h // 3, w // 3:2 * w // 3].mean() > 130 and out[:h // 8].mean() < 120   # plate centred


def test_no_plate_fails_and_returns_input():
    blank = np.full((150, 564, 3), 90, np.uint8)
    aux = {"source": "uc3m"}
    out = contour(blank, aux)
    assert aux["failed"] is True and "pred_corners" not in aux
    assert out is blank


def test_never_reads_annotated_corners():
    side = {"corners": PLATE.copy()}
    oblique = perspective(_scene(), np.random.default_rng(0), side, yaw=40)
    a = {"source": "uc3m"}
    b = {"source": "uc3m", "corners": np.float32([[0, 0], [10, 0], [10, 5], [0, 5]])}   # wrong on purpose
    contour(oblique, a)
    contour(oblique, b)
    assert np.allclose(a["pred_corners"], b["pred_corners"])
