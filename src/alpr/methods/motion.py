"""Motion blur. Owner: Kyna (Hoi-Lam Hui).   Proposal Sec. 3.1 / 5.2

    motion.nafnet     NAFNet (learned): official GoPro weights, or a checkpoint fine-tuned on
                      synthetic plate blur (scripts/train_nafnet.py) via `weights:` in the config
    motion.resample   the down/up resize that motion.nafnet does when `work_height` is set,
                      without the network: the control row, so a gain from resizing alone is
                      not credited to deblurring
    motion.wiener     Wiener deconvolution (conventional, Proposal Eq. 3) with a linear motion PSF
                      that is either the true one (`oracle: [psf]`, synthetic blur only: an upper
                      bound), estimated per image from the cepstrum (`estimate: true`, blind), or
                      one fixed global PSF (`length`, `angle`). Tune with scripts/tune_wiener.py.

Interface (same for every method):

    @register("motion.my_method")
    def my_method(image, aux, **params):
        # image: RGB uint8 plate crop (H, W, 3); return RGB uint8 (any size)
        # aux:   aux["source"] always; oracle side info (e.g. the true PSF the motion_blur
        #        degradation puts in side["psf"]) only if the config lists it under `oracle:`;
        #        write anything you want logged as aux["name"]
        #        (bool/int/float values become aux_<name> columns in results.csv)

Synthetic degradation: alpr.degrade.motion_blur. Configs: configs/motion.yaml, configs/real_motion.yaml
(no torch needed), configs/motion_compare.yaml, configs/real_motion_compare.yaml (NAFNet).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import fft as sfft

from alpr.degrade import linear_to_srgb, motion_psf, srgb_to_linear, to_float, to_uint8
from alpr.registry import register

_NAFNET_CACHE: dict = {}
_FFT_WORKERS = 4


def _device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@register("motion.nafnet")
def nafnet(image, aux, weights: str | None = None, work_height: int | None = None, device: str = "auto",
           local_pool: bool = False, **_):
    """NAFNet deblurring. weights: None = official GoPro width-32 (weights/nafnet_gopro_width32.pth),
    or a fine-tuned checkpoint (e.g. weights/nafnet_ft.pth). work_height: rows of the copy the
    network runs on (None = native resolution). local_pool: official test-time local pooling
    (off: it breaks on large plate crops, see alpr.nafnet.load_net). Output has the input size."""
    import torch

    from alpr import nafnet as N

    dev = _device(device)
    key = (weights, dev, bool(local_pool))
    if key not in _NAFNET_CACHE:
        _NAFNET_CACHE[key] = N.load_net(weights, local=bool(local_pool)).to(dev)
    net = _NAFNET_CACHE[key]
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        out = N.deblur(net, x, work_height)
    aux["on_gpu"] = dev.startswith("cuda")
    return np.clip(np.round(out[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)


@register("motion.resample")
def resample(image, aux, work_height: int | None = None, **_):
    """Resize to `work_height` rows and back: the geometry of motion.nafnet (OpenCV
    area/bilinear here, torch antialiased bilinear there; the same sizes)."""
    h, w = image.shape[:2]
    if not work_height or h == int(work_height):
        return image.copy()
    size = (max(1, round(w * int(work_height) / h)), int(work_height))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA if size[1] < h else cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------ Wiener (conventional)
def _otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """rfft2 of the PSF zero-padded to `shape` with its centre moved to (0, 0)."""
    pad = np.zeros(shape, np.float32)
    kh, kw = psf.shape
    pad[:kh, :kw] = psf
    return sfft.rfft2(np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1)), workers=_FFT_WORKERS)


class WienerInput:
    """An image prepared for Wiener deconvolution: linear light, reflect-padded by `pad` pixels
    (then to a fast FFT size) so the FFT's wrap-around does not ring into it, and transformed once.
    deconvolve(psf, k) can then be called for many PSFs and K values. pad should be at least twice
    the PSF size."""

    def __init__(self, image: np.ndarray, pad: int):
        lin = srgb_to_linear(to_float(image)).astype(np.float32)
        self.h, self.w = lin.shape[:2]
        self.p = int(pad)
        self.H = cv2.getOptimalDFTSize(self.h + 2 * self.p)
        self.W = cv2.getOptimalDFTSize(self.w + 2 * self.p)
        x = cv2.copyMakeBorder(lin, self.p, self.H - self.h - self.p, self.p, self.W - self.w - self.p,
                               cv2.BORDER_REFLECT)
        self.X = sfft.rfft2(x, axes=(0, 1), workers=_FFT_WORKERS)

    def deconvolve(self, psf: np.ndarray, k: float) -> np.ndarray:
        otf = _otf(np.asarray(psf, np.float32), (self.H, self.W))
        filt = (np.conj(otf) / (np.abs(otf) ** 2 + np.float32(k))).astype(np.complex64)
        out = sfft.irfft2(self.X * filt[..., None], s=(self.H, self.W), axes=(0, 1), workers=_FFT_WORKERS)
        out = out[self.p:self.p + self.h, self.p:self.p + self.w]
        return to_uint8(linear_to_srgb(np.clip(out, 0.0, 1.0)))


def wiener_deconvolve(image: np.ndarray, psf: np.ndarray, k: float) -> np.ndarray:
    """Wiener deconvolution (Proposal Eq. 3): F = conj(H) / (|H|^2 + K) * G, per channel in linear
    light (where blur is a convolution, as in alpr.degrade.motion_blur). RGB uint8 in and out."""
    return WienerInput(image, 2 * max(psf.shape)).deconvolve(psf, k)


def blur_cepstrum(image: np.ndarray, tile: int = 256) -> np.ndarray:
    """Cepstrum of the luminance (linear light), centred (fftshift): the inverse FFT of log|G|, with
    |G|^2 averaged over Hann-windowed tiles with 50% overlap (Welch) to tame the noise. A linear motion
    blur of length L at angle t puts the periodic zeros of its sinc into log|G|; they show up as a
    negative peak at lag L along t (Cannon 1976)."""
    gray = srgb_to_linear(to_float(image)).mean(axis=2)
    h, w = gray.shape
    th, tw = min(tile, h), min(tile, w)
    win = np.outer(np.hanning(th), np.hanning(tw))
    power, n = 0.0, 0
    for y in range(0, h - th + 1, max(1, th // 2)):
        for x in range(0, w - tw + 1, max(1, tw // 2)):
            t = gray[y:y + th, x:x + tw]
            power = power + np.abs(np.fft.fft2((t - t.mean()) * win)) ** 2
            n += 1
    return np.fft.fftshift(np.real(np.fft.ifft2(0.5 * np.log(power / n + 1e-12))))


def _dips(image: np.ndarray, lengths: np.ndarray, angles: np.ndarray, tile: int):
    """Cepstrum sampled on a polar grid (lags `lengths` px, `angles` deg): (values, valid mask)."""
    c = blur_cepstrum(image, tile).astype(np.float32)
    cy, cx = c.shape[0] // 2, c.shape[1] // 2
    th = np.deg2rad(angles)[:, None]
    xs = (cx + lengths[None, :] * np.cos(th)).astype(np.float32)
    ys = (cy - lengths[None, :] * np.sin(th)).astype(np.float32)
    big = float(np.abs(c).max()) * 10 + 1.0
    v = cv2.remap(c, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=big)
    return v, v < big


def _deepest(v: np.ndarray, ok: np.ndarray) -> tuple[int, int, float]:
    """Most negative valid grid point and its depth below the others in robust standard deviations."""
    vals = v[ok]
    if vals.size == 0:
        return 0, 0, 0.0
    w = np.where(ok, v, np.inf)
    i, j = np.unravel_index(np.argmin(w), w.shape)
    mad = float(np.median(np.abs(vals - np.median(vals)))) * 1.4826 + 1e-12
    return int(i), int(j), float((np.median(vals) - v[i, j]) / mad)


def estimate_motion(image: np.ndarray, max_length: float = 40.0, min_length: float = 3.0, tile: int = 256,
                    angle_step: float = 2.0, scales: tuple = (1,), coarse_from: float = 8.0,
                    fine_to: float = 32.0) -> tuple[float, float, float]:
    """Blind estimate of a linear motion PSF: (length px, angle deg, depth). Searches the cepstrum
    for its most negative point on a polar grid (lags min_length..max_length, angles 0..180).
    depth = how far that point lies below the other grid points, in robust standard deviations: a
    confidence (on noisy synthetic blur, lengths of 15 px and more are usually found; 3-5 px rarely,
    since the sinc zeros then sit at frequencies the noise fills in).

    scales=(1, 2) adds a search on a 2x downsampled copy for long blur (lags coarse_from..max_length,
    in full-resolution px), where the full-resolution cepstrum loses the peak; the full-resolution
    search then stops at fine_to. The deeper of the two wins. scales=(1,) is the original estimator."""
    angles = np.arange(0.0, 180.0, float(angle_step))
    two = 2 in tuple(scales)
    best = None
    fine_max = min(float(max_length), float(fine_to)) if two else float(max_length)
    lengths = np.arange(float(min_length), fine_max + 1e-9, 0.5)
    if lengths.size:
        i, j, d = _deepest(*_dips(image, lengths, angles, tile))
        best = (float(lengths[j]), float(angles[i]), d)
    if two and max_length > coarse_from:
        h, w = image.shape[:2]
        small = cv2.resize(image, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        lags = np.arange(float(coarse_from) / 2, float(max_length) / 2 + 1e-9, 0.5)
        i, j, d = _deepest(*_dips(small, lags, angles, max(16, tile // 2)))
        if best is None or d > best[2]:
            best = (float(2 * lags[j]), float(angles[i]), d)
    return best if best is not None else (0.0, 0.0, 0.0)


@register("motion.wiener")
def wiener(image, aux, k: float = 0.01, estimate: bool = False, length: float | None = None, angle: float = 0.0,
           max_length: float = 40.0, min_depth: float = 0.0, tile: int = 256, scales: tuple = (1,), **_):
    """Wiener deconvolution with a linear motion PSF; the PSF is the first that applies:
    aux["psf"]       the true PSF (config `oracle: [psf]`; synthetic blur only, an upper bound)
    estimate=True    per-image length/angle from the cepstrum (estimate_motion; scales=[1, 2] adds the
                     half-resolution search for long blur), blind; if the
                     cepstral peak is shallower than `min_depth` the image is returned unchanged
    length / angle   one fixed global PSF (e.g. chosen by grid search on the train split)
    otherwise        the image is returned unchanged.
    k: the noise-to-signal ratio K. Logged: aux_est_length, aux_est_angle, aux_est_depth, aux_deblurred."""
    if aux.get("psf") is not None:
        psf = np.asarray(aux["psf"], np.float64)
    elif estimate:
        L, a, depth = estimate_motion(image, max_length=max_length, tile=tile, scales=tuple(scales))
        aux["est_length"], aux["est_angle"], aux["est_depth"] = L, a, depth
        if depth < float(min_depth):
            aux["deblurred"] = False
            return image.copy()
        psf = motion_psf(L, a).astype(np.float64)
    elif length:
        psf = motion_psf(float(length), float(angle)).astype(np.float64)
    else:
        aux["deblurred"] = False
        return image.copy()
    aux["deblurred"] = True
    return wiener_deconvolve(image, psf, k)
