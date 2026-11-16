"""Low light / noise. Owner: Alex (Zuoming Niu).   Proposal Sec. 3.3 / 5.4

    lowlight.gamma              global gamma curve (weak baseline)
    lowlight.clahe              CLAHE on the L channel of CIELAB (baseline)
    lowlight.noise_aware_clahe  adapted conventional method:
                                Poisson-Gaussian fit -> generalized Anscombe transform ->
                                non-local means -> inverse transform -> CLAHE with
                                clip c0 / (1 + k * sigma_hat); gamma first if very dark
    lowlight.denoise            GAT + NLM only;  lowlight.lowpass  Gaussian low-pass at the OCR scale
    lowlight.auto               the same building blocks, but the method decides per image
                                whether each one is needed (blind setting: it is never
                                told whether the image is dark or noisy)
    lowlight.zero_dce           Zero-DCE++ (official network). Pretrained or fine-tuned
                                weights (scripts/train_zero_dce.py): `weights:` in the config.

Adaptive methods write what they measured/decided into aux; the pipeline saves
scalar aux values as aux_<name> columns in results.csv.
"""

from __future__ import annotations

import cv2
import numpy as np

from alpr.degrade import linear_to_srgb, srgb_to_linear, to_float, to_uint8
from alpr.registry import register

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


# ---------------------------------------------------------------- baselines
@register("lowlight.gamma")
def gamma(image, aux, gamma: float = 0.5, **_):
    lut = np.round(((np.arange(256) / 255.0) ** float(gamma)) * 255.0).astype(np.uint8)
    return cv2.LUT(image, lut)


@register("lowlight.clahe")
def clahe(image, aux, clip_limit: float = 2.0, tile: int = 8, **_):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ---------------------------------------------------------------- noise tools
def mad_sigma(gray: np.ndarray) -> float:
    """Noise std from the finest Haar diagonal wavelet coefficients: median(|HH|) / 0.6745
    (Donoho & Johnstone). `gray` is any 2-D float array; result is in its units."""
    g = gray[: gray.shape[0] // 2 * 2, : gray.shape[1] // 2 * 2].astype(np.float64)
    hh = (g[0::2, 0::2] - g[0::2, 1::2] - g[1::2, 0::2] + g[1::2, 1::2]) / 2.0
    return float(np.median(np.abs(hh)) / 0.6745)


def estimate_poisson_gaussian(y: np.ndarray, bins: int = 8) -> tuple[float, float]:
    """Fit var(noise) = a * mean + b on one image (simplified Foi et al. 2008).

    y: linear-light 2-D image in [0, 1]. Returns (a, b) with a > 0, b >= 0.
    For the synthetic model of alpr.degrade.low_light: a = 1/full_well, b = read_noise^2.
    """
    y = y.astype(np.float32)
    resid = (y - cv2.blur(y, (3, 3), borderType=cv2.BORDER_REFLECT)) * np.sqrt(9.0 / 8.0)
    mean = cv2.blur(y, (5, 5), borderType=cv2.BORDER_REFLECT)
    gx = cv2.Sobel(mean, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(mean, cv2.CV_32F, 0, 1)
    flat = np.hypot(gx, gy) <= np.quantile(np.hypot(gx, gy), 0.6)  # drop edges
    m, r = mean[flat].ravel(), resid[flat].ravel()
    edges = np.unique(np.quantile(m, np.linspace(0, 1, bins + 1)))
    xs, vs, ws = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (m >= lo) & (m <= hi)
        if sel.sum() < 50:
            continue
        rr = r[sel]
        mad = 1.4826 * np.median(np.abs(rr - np.median(rr)))
        xs.append(m[sel].mean()), vs.append(mad**2), ws.append(sel.sum())
    if len(xs) < 2:
        s = mad_sigma(y)
        return 1e-6, s * s
    A = np.stack([np.asarray(xs), np.ones(len(xs))], 1) * np.sqrt(ws)[:, None]
    a, b = np.linalg.lstsq(A, np.asarray(vs) * np.sqrt(ws), rcond=None)[0]
    return float(max(a, 1e-6)), float(max(b, 0.0))


def gat(z: np.ndarray, a: float, b: float) -> np.ndarray:
    """Generalized Anscombe transform: Poisson-Gaussian noise -> ~unit-variance Gaussian."""
    return 2.0 / a * np.sqrt(np.maximum(a * z + 0.375 * a * a + b, 0.0))


def inverse_gat(d: np.ndarray, a: float, b: float) -> np.ndarray:
    """Closed-form approximation of the exact unbiased inverse (Makitalo & Foi 2013)."""
    s2 = b / (a * a)
    d = np.maximum(d, 1e-3)
    r = np.sqrt(1.5)
    exact = 0.25 * d**2 + 0.25 * r / d - 11.0 / 8.0 / d**2 + 0.625 * r / d**3 - 0.125 - s2
    algebraic = (d / 2.0) ** 2 - 0.375 - s2  # used where the series is unreliable
    return a * np.maximum(np.where(d > 1.5, exact, algebraic), 0.0)


_DENOISE_CACHE: dict = {}


def gat_nlm_denoise(image: np.ndarray, strength: float = 1.0, patch_size: int = 5, patch_distance: int = 6):
    """Denoise the luminance of an sRGB uint8 image in the variance-stabilised domain.
    Deterministic, so the result is remembered for the last few inputs: methods that
    denoise the same image (noise_aware_clahe, auto and its variants in one run) share it.
    (runtime_ms of the later ones is then too small; compare runtimes in separate runs.)"""
    import hashlib

    key = (hashlib.blake2b(image.tobytes(), digest_size=16).hexdigest(), image.shape,
           float(strength), int(patch_size), int(patch_distance))
    if key not in _DENOISE_CACHE:
        if len(_DENOISE_CACHE) >= 8:
            _DENOISE_CACHE.pop(next(iter(_DENOISE_CACHE)))
        _DENOISE_CACHE[key] = _gat_nlm_denoise(image, strength, patch_size, patch_distance)
    out, ab = _DENOISE_CACHE[key]
    return out.copy(), ab


def _gat_nlm_denoise(image, strength, patch_size, patch_distance):
    from skimage.restoration import denoise_nl_means

    lin = srgb_to_linear(to_float(image))
    y = lin @ LUMA
    a, b = estimate_poisson_gaussian(y)
    d = gat(y, a, b)
    d_hat = denoise_nl_means(d, h=float(strength), sigma=1.0, fast_mode=True,
                             patch_size=int(patch_size), patch_distance=int(patch_distance))
    y_hat = inverse_gat(d_hat, a, b)
    # colour = denoised luminance x smoothed chromaticity (chroma noise is not in y)
    lin_s = cv2.GaussianBlur(lin, (0, 0), 1.5)
    chroma = lin_s / (lin_s @ LUMA + 1e-4)[..., None]
    return to_uint8(linear_to_srgb(y_hat[..., None] * chroma)), (a, b)


# ---------------------------------------------------------------- adapted method
@register("lowlight.noise_aware_clahe")
def noise_aware_clahe(image, aux, strength: float = 1.0, c0: float = 3.0, k: float = 0.2, tile: int = 8,
                      dark_thresh: float = 0.1, dark_gamma: float = 0.5, order: str = "before", **_):
    """Proposal Sec. 5.4. Tune strength, c0, k on validation data only.

    order: "before" (denoise, then enhance; the method), "after" (ablation),
           "none" (noise-adaptive clip limit only, no denoising).
    """
    L = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    sigma_hat = mad_sigma(L)  # noise level of the INPUT, in 8-bit L units
    clip = float(c0) / (1.0 + float(k) * sigma_hat)
    aux["sigma_hat"] = sigma_hat

    def enhance(img):
        if img.mean() / 255.0 < float(dark_thresh):
            img = gamma(img, aux, gamma=dark_gamma)
        return clahe(img, aux, clip_limit=clip, tile=tile)

    if order == "before":
        return enhance(gat_nlm_denoise(image, strength)[0])
    if order == "after":
        return gat_nlm_denoise(enhance(image), strength)[0]
    if order == "none":
        return enhance(image)
    raise ValueError(f"order must be before|after|none, got {order!r}")


@register("lowlight.denoise")
def denoise(image, aux, strength: float = 1.0, **_):
    """GAT + NLM denoising only (the first half of noise_aware_clahe), no contrast change."""
    return gat_nlm_denoise(image, strength)[0]


@register("lowlight.lowpass")
def lowpass(image, aux, sigma_rows: float = 0.4, **_):
    """Gaussian low-pass with sigma = sigma_rows x (image rows / 64): the OCR shrinks the plate
    to 64 rows without averaging, so noise survives the resize; smoothing at that scale first
    removes what the OCR could not resolve anyway."""
    sigma = float(sigma_rows) * image.shape[0] / 64.0
    return cv2.GaussianBlur(image, (0, 0), sigma) if sigma > 0.3 else image


# ---------------------------------------------------------------- blind / adaptive
@register("lowlight.auto")
def auto(image, aux, target: float = 0.45, gamma_min: float = 0.3, sigma_on: float = 3.0,
         strength: float = 1.0, contrast_on: float = 0.18, c0: float = 3.0, k: float = 0.2, tile: int = 8,
         brighten: str = "gamma", weights: str | None = None, work_height: int | None = 64, **_):
    """Decide per image which steps are needed, from three measurements of the input:

        sigma_hat  noise std (Haar MAD, 8-bit L units)  -> GAT + NLM denoising if > sigma_on
        mean_lum   mean L / 255                         -> gamma = log(target)/log(mean) if < target
                                                           (brightens dark images toward `target`,
                                                            never darkens, never below gamma_min)
        contrast   std L / 255 after the steps above    -> noise-aware CLAHE if < contrast_on

    A well-exposed, clean plate passes through unchanged. Tune the three
    thresholds on the TRAIN split, then compare with the fixed methods on val.

    brighten: "gamma" (above) or "zero_dce": a dark image (mean_lum < target) is brightened
    by Zero-DCE++ (`weights`, `work_height` as in lowlight.zero_dce) instead of the gamma
    curve; the learned curve is then only used where the measurements say it is needed.
    """
    L = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    sigma_hat, mean_lum = mad_sigma(L), float(L.mean() / 255.0)
    out = image
    denoise = sigma_hat > float(sigma_on)
    if denoise:
        out = gat_nlm_denoise(out, strength)[0]
    g = 1.0
    dark = mean_lum < float(target)
    if dark and brighten == "zero_dce":
        out = zero_dce(out, aux, weights=weights, work_height=work_height)
    elif dark:
        g = float(np.clip(np.log(target) / np.log(max(mean_lum, 1e-3)), gamma_min, 1.0))
        out = gamma(out, aux, gamma=g)
    contrast = float(cv2.cvtColor(out, cv2.COLOR_RGB2LAB)[..., 0].std() / 255.0)
    use_clahe = contrast < float(contrast_on)
    if use_clahe:
        out = clahe(out, aux, clip_limit=float(c0) / (1.0 + float(k) * sigma_hat), tile=tile)
    aux.update(sigma_hat=sigma_hat, mean_lum=mean_lum, contrast=contrast, gamma_used=g,
               brightened=dark, denoised=denoise, clahe_used=use_clahe, unchanged=not (denoise or dark or use_clahe))
    return out


# ---------------------------------------------------------------- Zero-DCE++
_ZERO_DCE_CACHE: dict = {}


@register("lowlight.zero_dce")
def zero_dce(image, aux, weights: str | None = None, work_height: int | None = None, device: str = "cpu", **_):
    """Zero-DCE++ (official network). weights: None = official Epoch99.pth, or a checkpoint
    from scripts/train_zero_dce.py (e.g. weights/zero_dce_zeroref.pth).
    work_height: rows of the copy the curve map is estimated on (then upsampled and applied
    at full resolution, Zero-DCE++'s speed trick); None = full resolution. The fine-tuned
    models were trained with work_height 64."""
    import torch

    from alpr import zero_dce as Z

    key = (weights, device)
    if key not in _ZERO_DCE_CACHE:
        _ZERO_DCE_CACHE[key] = Z.load_net(weights).to(device).eval()
    net = _ZERO_DCE_CACHE[key]
    with torch.no_grad():
        out, _ = Z.enhance(net, Z.to_tensor(image)[None].to(device), work_height)
    return np.clip(np.round(out[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
