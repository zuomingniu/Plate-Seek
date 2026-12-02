"""Perspective distortion. Owner: Yuxin Xie.   Proposal Sec. 3.2 / 5.3

Yuxin Xie adds her corner methods here (contour, CNN). Interface (same for every method):

    from alpr.registry import register

    @register("geometry.my_method")
    def my_method(image, aux, **params):
        # image: RGB uint8 plate crop (H, W, 3); return RGB uint8 (any size)
        # aux:   aux["source"] always; aux["corners"] (4x2 float32, TL TR BR BL,
        #        annotated) only if the config lists `oracle: [corners]`
        ...

Shared evaluation already in the pipeline: if a method writes
    aux["pred_corners"]  (4, 2) float32, TL TR BR BL, in INPUT image coordinates
    aux["failed"] = True when it finds no plate
results.csv gets corner_err (mean corner distance / plate diagonal) and failed,
and summary.csv reports their mean and the failure rate.

The synthetic degradation is `perspective` in alpr/degrade.py (Alex, 12/1): it moves
side["corners"] through the warp. Experiment configs: configs/geometry.yaml,
configs/real_geometry.yaml.

Shared helpers below (Alex, 12/1), so every corner method ends in the same warp:
    warp_to_template(image, corners, source, margin)  homography to a standard-aspect plate
    finish(image, aux, corners, ...)                  writes pred_corners, then warps
and two upper bounds that read the annotated corners (config `oracle: [corners]`):
    geometry.homography_oracle   8-DoF homography (the proposal's method)
    geometry.affine_oracle       6-DoF affine from TL, TR, BL (the proposal's comparison)
A corner method (contour, CNN) only has to find the 4 corners and call finish().
"""

import cv2
import numpy as np

from alpr.registry import register

# plate width / height of the physical plate (Proposal Sec. 5.3: standard aspect templates)
ASPECT = {"uc3m": 520 / 110, "own": 12 / 6, "openalpr": 2.0}


def template_size(corners: np.ndarray, source: str | None, aspect: float | None = None) -> tuple[int, int]:
    """(width, height) of the rectified plate: the height of the input plate (mean of the
    left and right edges, so the resolution is kept) and the standard aspect ratio."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    h = 0.5 * (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1]))
    a = aspect or ASPECT.get(str(source), 2.0)
    h = max(8.0, float(h))
    return int(round(h * a)), int(round(h))


def warp_to_template(image: np.ndarray, corners: np.ndarray, source: str | None = None, margin: float = 0.25,
                     affine: bool = False, aspect: float | None = None) -> np.ndarray:
    """Map the plate (corners TL TR BR BL) onto an upright rectangle of the standard aspect,
    with `margin` x plate size on every side (0.25 = what the OCR reads for unwarped crops,
    so both see the same framing). affine=True uses TL, TR, BL only (6 DoF)."""
    w, h = template_size(corners, source, aspect)
    mx, my = margin * w, margin * h
    dst = np.float32([[mx, my], [mx + w, my], [mx + w, my + h], [mx, my + h]])
    src = np.asarray(corners, np.float32).reshape(4, 2)
    size = (int(round(w + 2 * mx)), int(round(h + 2 * my)))
    if affine:
        A = cv2.getAffineTransform(src[[0, 1, 3]], dst[[0, 1, 3]])
        return cv2.warpAffine(image, A, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, H, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def finish(image: np.ndarray, aux: dict, corners, margin: float = 0.25, affine: bool = False) -> np.ndarray:
    """Common end of every corner method: record the corners (corner error is scored by the
    pipeline) and warp. corners=None -> failed, the input is returned unchanged."""
    if corners is None:
        aux["failed"] = True
        return image
    aux["pred_corners"] = np.asarray(corners, np.float32).reshape(4, 2)
    return warp_to_template(image, corners, aux.get("source"), margin, affine)


@register("geometry.homography_oracle")
def homography_oracle(image, aux, margin: float = 0.25, **_):
    """Upper bound: annotated corners -> homography (needs `oracle: [corners]`)."""
    if aux.get("corners") is None:
        raise KeyError("geometry.homography_oracle needs `oracle: [corners]` in the config")
    return finish(image, aux, aux["corners"], margin)


@register("geometry.affine_oracle")
def affine_oracle(image, aux, margin: float = 0.25, **_):
    """Upper bound of the affine model: annotated TL, TR, BL -> affine (needs `oracle: [corners]`)."""
    if aux.get("corners") is None:
        raise KeyError("geometry.affine_oracle needs `oracle: [corners]` in the config")
    return finish(image, aux, aux["corners"], margin, affine=True)

