"""Controlled synthetic degradations.

All functions share the signature

    fn(image: RGB uint8, rng: np.random.Generator, side: dict, **params) -> RGB uint8

`side` collects ground-truth side information produced by the degradation
(true PSF, true plate corners after warping, ...). The pipeline only passes it
to a method when the experiment lists it under `oracle:`.

Physical order for combined degradations (use this order in configs):
    perspective (scene geometry) -> motion_blur (optics/motion, image plane)
    -> low_light (sensor: exposure + Poisson-Gaussian noise)
Blur and noise are simulated in LINEAR light, not on gamma-encoded sRGB values.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np


# ---------------------------------------------------------------- colour space
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(y: np.ndarray) -> np.ndarray:
    y = np.clip(y, 0.0, 1.0)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055).astype(np.float32)


def to_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- motion blur
def motion_psf(length: float, angle_deg: float, supersample: int = 8) -> np.ndarray:
    """Normalised linear-motion PSF. angle measured counter-clockwise from +x."""
    length = float(length)
    if length <= 1.0:
        return np.ones((1, 1), np.float32)
    size = int(np.ceil(length)) + 2
    size += (size + 1) % 2  # odd size -> well-defined centre
    s = size * supersample
    canvas = np.zeros((s, s), np.float32)
    c = (s - 1) / 2.0
    half = (length * supersample - 1) / 2.0
    theta = np.deg2rad(angle_deg)
    dx, dy = half * np.cos(theta), -half * np.sin(theta)
    p1 = (int(round((c - dx) * 16)), int(round((c - dy) * 16)))
    p2 = (int(round((c + dx) * 16)), int(round((c + dy) * 16)))
    cv2.line(canvas, p1, p2, 1.0, thickness=supersample, lineType=cv2.LINE_AA, shift=4)
    psf = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return (psf / psf.sum()).astype(np.float32)


def motion_blur(
    image: np.ndarray,
    rng: np.random.Generator,
    side: dict,
    length: float = 11,
    angle: float = 0.0,
    noise_sigma: float = 0.0,
) -> np.ndarray:
    psf = motion_psf(length, angle)
    lin = srgb_to_linear(to_float(image))
    # the PSF is point-symmetric, so correlation (filter2D) == convolution
    out = cv2.filter2D(lin, -1, psf, borderType=cv2.BORDER_REFLECT)
    if noise_sigma > 0:
        out = out + rng.normal(0.0, noise_sigma, out.shape).astype(np.float32)
    side["psf"] = psf
    return to_uint8(linear_to_srgb(out))


# ---------------------------------------------------------------- perspective
def plane_rotation_homography(w: int, h: int, yaw: float, pitch: float, roll: float = 0.0, distance: float = 3.0) -> np.ndarray:
    """Homography of the image plane (the plate) rotated about its own centre and
    viewed by a pinhole camera at `distance` x max(w, h) (focal length = distance,
    so a frontal plate keeps its size). Small distance = strong perspective;
    large distance = nearly affine (real plates are ~10-30 plate widths away)."""
    d = distance * max(w, h)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    K = np.array([[d, 0, cx], [0, d, cy], [0, 0, 1]], np.float64)
    a, b, g = np.deg2rad([yaw, pitch, roll])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz = np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1]])
    R = Rz @ Rx @ Ry
    plane_to_cam = np.column_stack([R[:, 0], R[:, 1], [0.0, 0.0, d]])
    centre = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)
    return K @ plane_to_cam @ centre


def perspective(
    image: np.ndarray,
    rng: np.random.Generator,
    side: dict,
    yaw: float = 30.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    distance: float = 3.0,
) -> np.ndarray:
    h, w = image.shape[:2]
    H = plane_rotation_homography(w, h, yaw, pitch, roll, distance)
    frame = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    warped_frame = cv2.perspectiveTransform(frame[None], H)[0]
    x0, y0 = np.floor(warped_frame.min(0))
    x1, y1 = np.ceil(warped_frame.max(0))
    out_w, out_h = int(x1 - x0 + 1), int(y1 - y0 + 1)
    if out_w > 4 * max(w, h) or out_h > 4 * max(w, h):
        raise ValueError(f"perspective too extreme (yaw={yaw}, pitch={pitch})")
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    Ht = T @ H
    out = cv2.warpPerspective(image, Ht, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    plate = side.get("corners")
    plate = frame if plate is None else np.asarray(plate, np.float32)
    side["corners"] = cv2.perspectiveTransform(plate[None], Ht)[0].astype(np.float32)
    side["homography"] = Ht
    return out


# ---------------------------------------------------------------- low light
def low_light(
    image: np.ndarray,
    rng: np.random.Generator,
    side: dict,
    exposure: float = 0.1,
    full_well: float = 1000.0,
    read_noise: float = 0.002,
    gain: float = 1.0,
) -> np.ndarray:
    """Scale exposure in linear light, then add Poisson (shot) + Gaussian (read) noise.

    exposure   fraction of the original light (1.0 = unchanged)
    full_well  photons that map to linear value 1.0 (smaller -> noisier)
    read_noise std of additive Gaussian noise in linear units
    gain       digital/ISO gain applied after noise (phones brighten dark shots)
    """
    lin = srgb_to_linear(to_float(image)) * float(exposure)
    if full_well and full_well > 0:
        lin = rng.poisson(np.clip(lin, 0, None) * full_well).astype(np.float32) / full_well
    if read_noise and read_noise > 0:
        lin = lin + rng.normal(0.0, read_noise, lin.shape).astype(np.float32)
    side["exposure"] = exposure
    return to_uint8(linear_to_srgb(lin * gain))


DEGRADATIONS: dict[str, Callable[..., np.ndarray]] = {
    "motion_blur": motion_blur,
    "perspective": perspective,
    "low_light": low_light,
}
