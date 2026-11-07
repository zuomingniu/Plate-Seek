"""Recognition and image-quality metrics."""

from __future__ import annotations

import re

import numpy as np


def normalize_plate(text: str, keep: str = r"[A-Z0-9]") -> str:
    """Uppercase and keep only plate characters. With the default pattern this
    also drops hyphens/spaces and the Chinese province character of CCPD plates,
    so every dataset is scored on its alphanumeric part."""
    return "".join(re.findall(keep, (text or "").upper()))


def visible_pair(pred_raw: str, gt_raw: str, keep: str = r"[A-Z0-9]") -> tuple[str, str]:
    """Return (prediction, ground truth) restricted to characters that are visible.

    UC3M-LP masks some plate characters for privacy; its labels mark them with
    '*' (e.g. "24*0JV*"). If the prediction has the same length as the label,
    the masked positions are dropped from both; otherwise only the label's
    masked characters are dropped. Labels without '*' are unchanged.
    """
    pred = normalize_plate(pred_raw, keep)
    if "*" not in (gt_raw or ""):
        return pred, normalize_plate(gt_raw, keep)
    pattern = normalize_plate(gt_raw, keep[:-1] + r"*]" if keep.endswith("]") else keep)
    gt_vis = pattern.replace("*", "")
    if len(pred) == len(pattern):
        pred = "".join(c for c, p in zip(pred, pattern) if p != "*")
    return pred, gt_vis


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, gt: str) -> float:
    """Character error rate (S + D + I) / N on normalised strings."""
    if not gt:
        return 0.0 if not pred else 1.0
    return levenshtein(pred, gt) / len(gt)


def exact_match(pred: str, gt: str) -> bool:
    return pred == gt


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import peak_signal_noise_ratio

    return float(peak_signal_noise_ratio(a, b, data_range=255))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, data_range=255, channel_axis=-1))
