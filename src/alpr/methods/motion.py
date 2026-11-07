"""Motion blur. Owner: Kyna (Hoi-Lam Hui).   Proposal Sec. 3.1 / 5.2

    motion.wiener           Wiener with a given PSF. With `oracle: [psf]` it uses the
                            true PSF (upper bound); with `length`/`angle` params it is
                            the single global PSF chosen by grid search on val data.
    motion.richardson_lucy  Richardson-Lucy with a given PSF (reference only)
    motion.wiener_blind     TODO(Kyna) per-image angle/length from the zeros of
                            log|G| and the cepstrum, then Wiener (adapted method)
    motion.nafnet           TODO(Kyna) NAFNet, GoPro weights, then fine-tuned on
                            synthetic plate pairs (scripts/make_synthetic.py)

Deconvolution runs in linear light because the blur was formed there.
"""

from __future__ import annotations

import cv2
import numpy as np

from alpr.degrade import linear_to_srgb, motion_psf, srgb_to_linear, to_float, to_uint8
from alpr.registry import register


def _get_psf(aux: dict, length, angle) -> np.ndarray:
    if aux.get("psf") is not None:
        return np.asarray(aux["psf"], np.float32)
    if length is None:
        raise ValueError("No PSF: add 'psf' to the experiment's oracle list or pass length/angle")
    return motion_psf(length, angle or 0.0)


def psf2otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Zero-pad the PSF to `shape` and centre it at (0, 0) before the FFT."""
    kh, kw = psf.shape
    padded = np.zeros(shape, np.float64)
    padded[:kh, :kw] = psf
    padded = np.roll(padded, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(padded)


def wiener_deconvolve(x: np.ndarray, psf: np.ndarray, K: float) -> np.ndarray:
    """Frequency-domain Wiener filter H* / (|H|^2 + K) (Proposal Eq. 3), per channel."""
    pad = max(psf.shape)
    xp = cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    H = psf2otf(psf, xp.shape[:2])
    W = np.conj(H) / (np.abs(H) ** 2 + K)
    G = np.fft.fft2(xp, axes=(0, 1))
    f = np.real(np.fft.ifft2(W[..., None] * G, axes=(0, 1)))
    return f[pad:-pad, pad:-pad].astype(np.float32)


@register("motion.wiener")
def wiener(image, aux, K: float = 0.01, length=None, angle=None, **_):
    psf = _get_psf(aux, length, angle)
    lin = srgb_to_linear(to_float(image))
    return to_uint8(linear_to_srgb(wiener_deconvolve(lin, psf, float(K))))


@register("motion.richardson_lucy")
def richardson_lucy(image, aux, num_iter: int = 30, length=None, angle=None, **_):
    from skimage.restoration import richardson_lucy as rl

    psf = _get_psf(aux, length, angle)
    pad = max(psf.shape)
    lin = srgb_to_linear(to_float(image))
    lp = cv2.copyMakeBorder(lin, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    out = np.stack([rl(lp[..., c], psf, num_iter=int(num_iter), clip=True) for c in range(3)], -1)
    return to_uint8(linear_to_srgb(out[pad:-pad, pad:-pad]))


def estimate_motion_psf(image: np.ndarray, **params) -> tuple[float, float]:
    """TODO(Kyna): return (length_px, angle_deg) for this image.

    Proposal: blur direction from the orientation of the periodic zeros of
    log|G(u,v)| (e.g. Radon transform of the log-spectrum), length from the
    zero spacing / the first negative peak of the cepstrum. Never read aux["psf"].
    """
    raise NotImplementedError("motion.wiener_blind is not implemented yet (owner: Kyna)")


@register("motion.wiener_blind")
def wiener_blind(image, aux, K: float = 0.01, **params):
    length, angle = estimate_motion_psf(image, **params)
    aux["psf_est"] = (length, angle)
    lin = srgb_to_linear(to_float(image))
    return to_uint8(linear_to_srgb(wiener_deconvolve(lin, motion_psf(length, angle), float(K))))


@register("motion.nafnet")
def nafnet(image, aux, weights: str = "weights/NAFNet-GoPro-width32.pth", device: str = "cpu", **params):
    """TODO(Kyna): NAFNet inference. Clone https://github.com/megvii-research/NAFNet
    into third_party/ (scripts/setup.py nafnet), load the network once into a
    module-level cache (see lowlight.zero_dce for the pattern), RGB uint8 in/out.
    Fine-tuned weights: pass `weights: path/to/finetuned.pth` in the config."""
    raise NotImplementedError("motion.nafnet is not implemented yet (owner: Kyna)")
