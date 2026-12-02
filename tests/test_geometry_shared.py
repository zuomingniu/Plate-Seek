"""Shared perspective pieces (Alex, 12/2): the synthetic oblique view and the oracle rectification."""

import numpy as np

from alpr.degrade import oblique_homography, perspective
from alpr.methods.geometry import affine_oracle, homography_oracle, template_size

CORNERS = np.float32([[40, 30], [240, 30], [240, 72], [40, 72]])  # a 200 x 42 plate


def _plate(h=100, w=280):
    img = np.full((h, w, 3), 30, np.uint8)
    img[30:72, 40:240] = 220
    img[45:57, 60:80] = 20  # a "character"
    return img


def test_zero_yaw_is_identity():
    assert np.allclose(oblique_homography(CORNERS, 0.0, 0.0), np.eye(3), atol=1e-6)


def test_perspective_moves_corners_and_flags_geometry():
    side = {"corners": CORNERS.copy()}
    out = perspective(_plate(), np.random.default_rng(0), side, yaw=45.0)
    assert out.shape == (100, 280, 3) and side["geometric"]
    width = np.linalg.norm(side["corners"][1] - side["corners"][0])
    assert width < 200 * 0.8  # foreshortened
    assert not np.allclose(side["corners"], CORNERS)


def test_oracle_undoes_the_warp():
    img = _plate()
    side = {"corners": CORNERS.copy()}
    warped = perspective(img, np.random.default_rng(0), side, yaw=50.0, pitch=10.0)
    aux = {"corners": side["corners"], "source": "uc3m"}
    rect = homography_oracle(warped, aux, margin=0.25)
    w, h = template_size(side["corners"], "uc3m")
    assert rect.shape[:2] == (round(h * 1.5), round(w * 1.5))
    assert np.allclose(aux["pred_corners"], side["corners"])
    # the plate is bright and centred again
    assert rect[rect.shape[0] // 2, rect.shape[1] // 2].mean() > 150


def test_affine_oracle_runs():
    aux = {"corners": CORNERS.copy(), "source": "own"}
    out = affine_oracle(_plate(), aux)
    assert out.ndim == 3 and out.shape[1] > out.shape[0]
