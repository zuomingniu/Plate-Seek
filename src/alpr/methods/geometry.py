"""Perspective distortion. Owner: Lexie (Yuxin Xie).   Proposal Sec. 3.2 / 5.3

Every branch ends in the SAME rectification (DLT homography + bilinear inverse
warp to a frontal template), so accuracy differences come from corner
estimation only:

    geometry.oracle_homography  annotated corners -> homography   (upper bound)
    geometry.oracle_affine      annotated corners -> affine        (ablation)
    geometry.contour_corners    TODO(Lexie) conventional: edges + contours -> quadrilateral
    geometry.cnn_corners        TODO(Lexie) learned: CNN regresses 8 normalised coordinates

The template keeps the aspect ratio of each plate standard. `aspect: auto`
picks it from the sample's source (aux["source"], always available), so one
config works for U.S. and Spanish plates.

Corner-based methods should also write
    aux["pred_corners"]  (4, 2) float32, TL TR BR BL, in INPUT image coordinates
    aux["failed"] = True when no plausible quadrilateral was found
The pipeline then reports normalised corner error and the failure rate.
"""

from __future__ import annotations

import cv2
import numpy as np

from alpr.registry import register

INTERP = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}

# width / height of the physical plate
PLATE_ASPECT = {
    "openalpr_us": 2.0,   # 12 x 6 in
    "own": 2.0,           # California
    "openalpr_eu": 4.7,   # 520 x 110 mm
    "uc3m": 4.7,          # Spain, 520 x 110 mm
    "openalpr_br": 3.1,   # Mercosur 400 x 130 mm
}


def resolve_aspect(aspect, aux: dict) -> float:
    if aspect in (None, "auto"):
        return PLATE_ASPECT.get(str(aux.get("source", "")), 2.0)
    return float(aspect)


def rectify_with_corners(image, corners, out_h=64, aspect=2.0, interp="linear", model="homography"):
    """Warp the quadrilateral `corners` (TL TR BR BL) to an out_h x (out_h*aspect) template."""
    out_h = int(out_h)
    out_w = int(round(out_h * float(aspect)))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    src = np.asarray(corners, np.float32)
    flags = INTERP[interp]
    if model == "homography":
        M = cv2.getPerspectiveTransform(src, dst)  # DLT on 4 points
        out = cv2.warpPerspective(image, M, (out_w, out_h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    elif model == "affine":
        M = cv2.getAffineTransform(src[[0, 1, 3]], dst[[0, 1, 3]])
        out = cv2.warpAffine(image, M, (out_w, out_h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    else:
        raise ValueError(model)
    return out, dst


def _oracle_corners(aux: dict) -> np.ndarray:
    if aux.get("corners") is None:
        raise ValueError("Needs annotated corners: add 'corners' to the oracle list in the config")
    return aux["corners"]


@register("geometry.oracle_homography")
def oracle_homography(image, aux, out_h=64, aspect="auto", interp="linear", **_):
    out, aux["corners"] = rectify_with_corners(image, _oracle_corners(aux), out_h, resolve_aspect(aspect, aux), interp)
    return out


@register("geometry.oracle_affine")
def oracle_affine(image, aux, out_h=64, aspect="auto", interp="linear", **_):
    out, aux["corners"] = rectify_with_corners(image, _oracle_corners(aux), out_h, resolve_aspect(aspect, aux), interp, "affine")
    return out


def _finish(image, aux, corners, out_h, aspect, interp):
    """Shared ending for the two corner estimators: record, rectify, or fall back."""
    if corners is None:
        aux["failed"] = True
        return image  # unrectified crop goes to the recognizer (Proposal Sec. 5.3)
    aux["pred_corners"] = np.asarray(corners, np.float32)
    out, aux["corners"] = rectify_with_corners(image, corners, out_h, resolve_aspect(aspect, aux), interp)
    return out


def find_quad_contours(image, aspect: float, **params):
    """TODO(Lexie): return the plate corners (4, 2) TL TR BR BL, or None.

    Proposal: grayscale -> edge detection -> morphological closing -> closed
    contours -> approxPolyDP -> convex 4-vertex candidates ranked by area,
    aspect ratio (close to `aspect`) and boundary support.
    Never read aux["corners"] here.
    """
    raise NotImplementedError("geometry.contour_corners is not implemented yet (owner: Lexie)")


@register("geometry.contour_corners")
def contour_corners(image, aux, out_h=64, aspect="auto", interp="linear", **params):
    corners = find_quad_contours(image, resolve_aspect(aspect, aux), **params)
    return _finish(image, aux, corners, out_h, aspect, interp)


def predict_corners_cnn(image, weights: str, **params):
    """TODO(Lexie): load the lightweight CNN once (module-level cache), predict 8
    normalised coordinates, scale them to pixels, return (4, 2) TL TR BR BL.
    Training: add scripts/train_corners.py (Smooth L1 loss, Proposal Eq. 5) on
    UC3M-LP + own adaptation crops + clean crops warped by random homographies
    (alpr.degrade.perspective gives the true corners)."""
    raise NotImplementedError("geometry.cnn_corners is not implemented yet (owner: Lexie)")


@register("geometry.cnn_corners")
def cnn_corners(image, aux, weights="weights/corners_cnn.pt", out_h=64, aspect="auto", interp="linear", **params):
    corners = predict_corners_cnn(image, weights, **params)
    return _finish(image, aux, corners, out_h, aspect, interp)
