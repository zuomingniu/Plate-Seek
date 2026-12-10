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

Automatic corner methods (Yuxin Xie, 12/9):
    geometry.contour             conventional contour-based quadrilateral detector (Proposal Sec. 5.3)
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



# ------------------------------------------------------------------ automatic corners (Yuxin Xie)
def order_corners(points) -> np.ndarray:
    """Four points in any order -> TL, TR, BR, BL (clockwise in image coordinates)."""
    q = np.asarray(points, np.float32).reshape(4, 2)
    centre = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - centre[1], q[:, 0] - centre[0]))]  # clockwise, starts left
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)                       # start at top-left


def side_lengths(corners) -> tuple[float, float]:
    """(mean of top and bottom edge, mean of left and right edge) of a TL TR BR BL quad."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    width = 0.5 * (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3]))
    height = 0.5 * (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1]))
    return float(width), float(height)


def boundary_support(corners, edges: np.ndarray, samples: int = 25) -> float:
    """Fraction of points along the four sides that lie on an edge pixel."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    h, w = edges.shape[:2]
    t = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
    pts = np.concatenate([c[i] + t * (c[(i + 1) % 4] - c[i]) for i in range(4)])
    x = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return float((edges[y, x] > 0).mean())


def quad_from_contour(contour, epsilon: float = 0.02) -> np.ndarray | None:
    """Convex hull of a contour approximated by a polygon; the tolerance grows (x1.5) from
    `epsilon` x perimeter until exactly four vertices remain. None if it never gets four."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    if peri < 20:
        return None
    eps = float(epsilon)
    while eps <= 0.12:
        poly = cv2.approxPolyDP(hull, eps * peri, True)
        if len(poly) == 4:
            return order_corners(poly.reshape(4, 2))
        if len(poly) < 4:
            return None
        eps *= 1.5
    return None


def contour_candidates(image: np.ndarray, work_width: int = 480, close: int = 5, epsilon: float = 0.02,
                       canny_sigma: float = 0.33) -> tuple[list[np.ndarray], np.ndarray, float]:
    """Four-vertex candidates (in working-image coordinates), the edge map used for boundary
    support, and the working scale. The crop is resized to `work_width` so kernel sizes mean
    the same at every resolution. Contours come from four binary maps: Canny with thresholds
    from the median intensity, Canny with low fixed thresholds (weak plate borders), Otsu
    (the plate is a bright region) and a local adaptive threshold, each closed or opened."""
    h, w = image.shape[:2]
    scale = float(work_width) / w if work_width else 1.0
    small = cv2.resize(image, (max(8, round(w * scale)), max(8, round(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    median = float(np.median(gray))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(close), int(close)))
    edges = cv2.Canny(gray, max(0.0, (1 - canny_sigma) * median), max(1.0, min(255.0, (1 + canny_sigma) * median)))
    weak = cv2.Canny(gray, 20, 60)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 51, -5)
    maps = [cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel), cv2.morphologyEx(weak, cv2.MORPH_CLOSE, kernel),
            cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel), cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, kernel)]
    quads = []
    for binary in maps:
        found, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in found:
            quad = quad_from_contour(cnt, epsilon)
            if quad is not None:
                quads.append(quad)
    support_map = cv2.dilate(edges | weak, np.ones((5, 5), np.uint8))
    return quads, support_map, scale


def detect_plate_quad(image: np.ndarray, source: str | None = None, work_width: int = 480, close: int = 5,
                      epsilon: float = 0.02, min_area: float = 0.05, max_area: float = 0.95,
                      aspect_range: tuple[float, float] = (0.35, 1.6), min_support: float = 0.5,
                      aspect: float | None = None):
    """Best plate quadrilateral (TL TR BR BL, input coordinates) or None. Candidates must cover
    min_area..max_area of the crop, have a width/height ratio within aspect_range x the standard
    plate aspect (yaw shortens the width, pitch the height; annotated UC3M-LP corners can include
    the plate frame) and lie on edges along at least min_support of their sides. Among those,
    the largest area x support wins (Proposal Sec. 5.3)."""
    quads, support_map, scale = contour_candidates(image, work_width, close, epsilon)
    h, w = support_map.shape[:2]
    target = aspect or ASPECT.get(str(source), 2.0)
    best, best_score = None, -1.0
    for q in quads:
        area = cv2.contourArea(q.astype(np.float32)) / float(h * w)
        if not (min_area <= area <= max_area):
            continue
        width, height = side_lengths(q)
        ratio = width / max(height, 1e-6)
        if not (aspect_range[0] * target <= ratio <= aspect_range[1] * target):
            continue
        support = boundary_support(q, support_map)
        if support < min_support:
            continue
        score = area * support
        if score > best_score:
            best, best_score = q, score
    return None if best is None else (best / scale).astype(np.float32)


@register("geometry.contour")
def contour(image, aux, margin: float = 0.25, work_width: int = 480, close: int = 5, epsilon: float = 0.02,
            min_area: float = 0.05, max_area: float = 0.95, aspect_lo: float = 0.35, aspect_hi: float = 1.6,
            min_support: float = 0.5, **_):
    """Conventional method: contour-based quadrilateral detector + homography (Proposal Sec. 5.3).
    Grayscale (at a fixed working width) -> Gaussian blur -> edge and threshold maps ->
    morphological closing -> contours -> polygon approximation of the convex hull -> convex
    four-vertex candidates ranked by area, aspect ratio and boundary support. No valid
    quadrilateral: aux["failed"] = True and the unrectified crop goes to the recognizer.
    Never reads the annotated corners."""
    quad = detect_plate_quad(image, aux.get("source"), work_width, close, epsilon, min_area, max_area,
                             (aspect_lo, aspect_hi), min_support)
    return finish(image, aux, quad, margin)
