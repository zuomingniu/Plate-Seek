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
    TODO(Kyna)   motion blur: add a function here and register it in DEGRADATIONS
    TODO(Lexie)  perspective: add a function here and register it in DEGRADATIONS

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


DEGRADATIONS: dict[str, Callable[..., np.ndarray]] = {
    "low_light": low_light,
    # "motion_blur": ...,   TODO(Kyna)
    # "perspective": ...,   TODO(Lexie)
}
