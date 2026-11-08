"""Low light / noise. Owner: Alex (Zuoming Niu).   Proposal Sec. 3.3 / 5.4

    lowlight.gamma              global gamma curve (weak baseline)
    lowlight.clahe              CLAHE on the L channel of CIELAB (baseline)
    lowlight.noise_aware_clahe  adapted conventional method:
                                Poisson-Gaussian fit -> generalized Anscombe transform ->
                                non-local means -> inverse transform -> CLAHE with
                                clip c0 / (1 + k * sigma_hat); gamma first if very dark
    lowlight.auto               the same building blocks, but the method decides per image
                                whether each one is needed (blind setting: it is never
                                told whether the image is dark or noisy)
    lowlight.zero_dce           Zero-DCE++ (official network + weights). Fine-tuned
                                weights: pass `weights:` in the config.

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


def gat_nlm_denoise(image: np.ndarray, strength: float = 1.0, patch_size: int = 5, patch_distance: int = 6):
    """Denoise the luminance of an sRGB uint8 image in the variance-stabilised domain."""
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


# ---------------------------------------------------------------- blind / adaptive
@register("lowlight.auto")
def auto(image, aux, target: float = 0.45, gamma_min: float = 0.3, sigma_on: float = 3.0,
         strength: float = 1.0, contrast_on: float = 0.18, c0: float = 3.0, k: float = 0.2, tile: int = 8, **_):
    """Decide per image which steps are needed, from three measurements of the input:

        sigma_hat  noise std (Haar MAD, 8-bit L units)  -> GAT + NLM denoising if > sigma_on
        mean_lum   mean L / 255                         -> gamma = log(target)/log(mean) if < target
                                                           (brightens dark images toward `target`,
                                                            never darkens, never below gamma_min)
        contrast   std L / 255 after the steps above    -> noise-aware CLAHE if < contrast_on

    A well-exposed, clean plate passes through unchanged. Tune the three
    thresholds on the TRAIN split, then compare with the fixed methods on val.
    """
    L = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    sigma_hat, mean_lum = mad_sigma(L), float(L.mean() / 255.0)
    out = image
    denoise = sigma_hat > float(sigma_on)
    if denoise:
        out = gat_nlm_denoise(out, strength)[0]
    g = 1.0
    if mean_lum < float(target):
        g = float(np.clip(np.log(target) / np.log(max(mean_lum, 1e-3)), gamma_min, 1.0))
        out = gamma(out, aux, gamma=g)
    contrast = float(cv2.cvtColor(out, cv2.COLOR_RGB2LAB)[..., 0].std() / 255.0)
    use_clahe = contrast < float(contrast_on)
    if use_clahe:
        out = clahe(out, aux, clip_limit=float(c0) / (1.0 + float(k) * sigma_hat), tile=tile)
    aux.update(sigma_hat=sigma_hat, mean_lum=mean_lum, contrast=contrast, gamma_used=g,
               denoised=denoise, clahe_used=use_clahe, unchanged=not (denoise or g < 1.0 or use_clahe))
    return out


# ---------------------------------------------------------------- Zero-DCE++
ZERO_DCE_REPO = "third_party/Zero-DCE_extension/Zero-DCE++"
_ZERO_DCE_CACHE: dict = {}


def _load_zero_dce(repo_dir: str, weights: str | None, scale_factor: int, device: str):
    """Load the official Zero-DCE++ network (model.py from the official repo) once."""
    import importlib.util
    from pathlib import Path

    import torch

    from alpr.data import repo_root

    repo = Path(repo_dir)
    repo = repo if repo.is_absolute() else repo_root() / repo
    wpath = Path(weights) if weights else repo / "snapshots_Zero_DCE++" / "Epoch99.pth"
    wpath = wpath if wpath.is_absolute() else repo_root() / wpath
    key = (str(repo), str(wpath), scale_factor, device)
    if key not in _ZERO_DCE_CACHE:
        if not (repo / "model.py").exists():
            raise FileNotFoundError(f"{repo / 'model.py'} not found. Run: python scripts/setup.py zerodce")
        spec = importlib.util.spec_from_file_location("zero_dce_pp_model", repo / "model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        net = mod.enhance_net_nopool(scale_factor)
        net.load_state_dict(torch.load(wpath, map_location=device))
        _ZERO_DCE_CACHE[key] = net.to(device).eval()
    return _ZERO_DCE_CACHE[key]


@register("lowlight.zero_dce")
def zero_dce(image, aux, repo_dir: str = ZERO_DCE_REPO, weights: str | None = None,
             scale_factor: int = 1, device: str = "cpu", **_):
    """Zero-DCE++ inference. scale_factor = downsampling used to estimate the curve
    map (official demo: 12 for full photos; plate crops are small -> tune 1..4 on val).
    TODO(Alex): zero-reference fine-tuning on UC3M-LP train + own night crops."""
    import torch

    net = _load_zero_dce(repo_dir, weights, int(scale_factor), device)
    h, w = image.shape[:2]
    s = int(scale_factor)
    x = image.astype(np.float32) / 255.0
    if s > 1:  # pad to a multiple of the scale factor, crop back afterwards
        x = np.pad(x, ((0, (-h) % s), (0, (-w) % s), (0, 0)), mode="reflect")
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        out, _ = net(t)
    out = out[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
