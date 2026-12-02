"""Controlled synthetic degradations.

All functions share the signature

    fn(image: RGB uint8, rng: np.random.Generator, side: dict, **params) -> RGB uint8

`side` collects ground-truth side information produced by the degradation
(e.g. a true blur kernel or the plate corners after a warp). side["corners"]
starts as the annotated corners; a geometric degradation must update it and set
side["geometric"] = True (PSNR/SSIM against the clean crop are then skipped). The
pipeline passes side info to a method only when the config lists it under
`oracle:`. Simulate in LINEAR light (srgb_to_linear / linear_to_srgb below).

Registered degradations (name used in configs -> function):
    low_light    Alex   exposure scaling + Poisson-Gaussian noise (Proposal Eq. 6)
    motion_blur  Kyna   linear motion PSF, convolved in linear light (Proposal Eq. 1)
    perspective  shared (Alex, 12/1) oblique view of the planar plate: pinhole camera, yaw/pitch
                 rotation, homography of the whole crop; updates side["corners"]

For combined degradations apply the physical order:
    geometry (scene) -> motion blur (image plane) -> low light (sensor)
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


# ---------------------------------------------------------------- motion blur
def motion_psf(length: float, angle: float) -> np.ndarray:
    """Linear motion PSF: a line segment of `length` pixels at `angle` degrees
    (0 = horizontal, counter-clockwise as seen in the image), anti-aliased by
    splatting densely sampled points bilinearly. Odd square size, centred, sums to 1.
    length < 1 gives the identity kernel."""
    length = float(length)
    if length < 1.0:
        return np.ones((1, 1), np.float32)
    size = int(np.ceil(length)) + 2
    size += 1 - size % 2
    c = size // 2
    t = np.linspace(-length / 2, length / 2, max(2, int(np.ceil(length * 16)) + 1))
    th = np.deg2rad(float(angle))
    xs, ys = c + t * np.cos(th), c - t * np.sin(th)  # image y points down
    k = np.zeros((size, size), np.float64)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(k, (np.clip(y0 + dy, 0, size - 1), np.clip(x0 + dx, 0, size - 1)), w)
    return (k / k.sum()).astype(np.float32)


def motion_blur(
    image: np.ndarray,
    rng: np.random.Generator,
    side: dict,
    length: float = 9.0,
    angle: float = 0.0,
) -> np.ndarray:
    """Uniform linear motion blur g = h * f (Proposal Eq. 1, noise added separately by
    chaining low_light). Convolution in LINEAR light, reflected borders.

    length  blur length in pixels of this image (the proposal sweeps about 3-25)
    angle   motion direction in degrees, 0 = horizontal (0-180 covers all lines)

    side["psf"] gets the kernel (oracle methods, e.g. non-blind Wiener)."""
    k = motion_psf(length, angle)
    side["psf"] = k
    side["blur_length"], side["blur_angle"] = float(length), float(angle)
    if k.size == 1:
        return image.copy()
    lin = srgb_to_linear(to_float(image))
    # filter2D correlates; the PSF is point-symmetric about its centre, so this is a convolution
    out = cv2.filter2D(lin, -1, k, borderType=cv2.BORDER_REFLECT)
    return to_uint8(linear_to_srgb(out))


# ---------------------------------------------------------------- perspective
def oblique_homography(corners: np.ndarray, yaw: float = 30.0, pitch: float = 0.0,
                       distance: float = 10.0) -> np.ndarray:
    """3x3 homography of an oblique view of the plate whose (frontal) corners are given.

    The plate is a plane through its centre. It is rotated by `yaw` (about the vertical
    axis, degrees) and `pitch` (about the horizontal axis) and seen by a pinhole camera
    `distance` plate widths away whose focal length keeps the frontal scale (f = distance),
    so yaw = pitch = 0 is the identity. Real shots are 10-30 plate widths away, where the
    view is close to affine (Proposal Sec. 5.3)."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    centre = c.mean(0)
    width = 0.5 * (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3]))
    d = float(distance) * width
    ty, tx = np.deg2rad(float(yaw)), np.deg2rad(float(pitch))
    ry = np.array([[np.cos(ty), 0, np.sin(ty)], [0, 1, 0], [-np.sin(ty), 0, np.cos(ty)]])
    rx = np.array([[1, 0, 0], [0, np.cos(tx), -np.sin(tx)], [0, np.sin(tx), np.cos(tx)]])
    p = np.c_[c - centre, np.zeros(4)] @ (rx @ ry).T + [0.0, 0.0, d]
    proj = d * p[:, :2] / p[:, 2:3] + centre
    return cv2.getPerspectiveTransform(c.astype(np.float32), proj.astype(np.float32))


def perspective(
    image: np.ndarray,
    rng: np.random.Generator,
    side: dict,
    yaw: float = 30.0,
    pitch: float = 0.0,
    distance: float = 10.0,
) -> np.ndarray:
    """Oblique view (the scene step, applied FIRST in a chain): the crop is warped by the
    homography of oblique_homography(), resampled in linear light, borders replicated.
    Needs the annotated corners: side["corners"] is moved through the warp and
    side["geometric"] = True (no PSNR/SSIM). side["H"] keeps the homography."""
    if side.get("corners") is None:
        raise ValueError("perspective needs the annotated plate corners (manifest column `corners`)")
    H = oblique_homography(side["corners"], yaw, pitch, distance)
    h, w = image.shape[:2]
    lin = srgb_to_linear(to_float(image))
    out = cv2.warpPerspective(lin, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pts = np.asarray(side["corners"], np.float32).reshape(1, 4, 2)
    side["corners"] = cv2.perspectiveTransform(pts, H).reshape(4, 2).astype(np.float32)
    side["geometric"], side["H"] = True, H
    side["yaw"], side["pitch"] = float(yaw), float(pitch)
    return to_uint8(linear_to_srgb(out))


DEGRADATIONS: dict[str, Callable[..., np.ndarray]] = {
    "low_light": low_light,
    "motion_blur": motion_blur,
    "perspective": perspective,
}
