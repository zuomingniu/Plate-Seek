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

    UC3M-LP masks two characters of every plate with a grey box; its labels mark
    them with '*' (e.g. "24*0JV*"). The OCR may read a box as nothing or as one
    character, so the prediction is aligned to the label with an edit-distance DP
    in which each '*' absorbs zero or one predicted character for free. The
    absorbed characters are removed, which leaves the prediction for the visible
    characters only. Labels without '*' are returned unchanged.
    """
    pred = normalize_plate(pred_raw, keep)
    if "*" not in (gt_raw or ""):
        return pred, normalize_plate(gt_raw, keep)
    pat = normalize_plate(gt_raw, keep[:-1] + r"*]" if keep.endswith("]") else keep)
    n, m = len(pat), len(pred)
    INF = 10**9
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            d = D[i][j]
            if d == INF:
                continue
            if i < n and pat[i] == "*":
                D[i + 1][j] = min(D[i + 1][j], d)  # box read as nothing
                if j < m:
                    D[i + 1][j + 1] = min(D[i + 1][j + 1], d)  # box read as one character
            if i < n and pat[i] != "*":
                D[i + 1][j] = min(D[i + 1][j], d + 1)  # deletion
                if j < m:
                    D[i + 1][j + 1] = min(D[i + 1][j + 1], d + (pat[i] != pred[j]))
            if j < m:
                D[i][j + 1] = min(D[i][j + 1], d + 1)  # insertion
    # backtrack and drop the predicted characters absorbed by '*'
    i, j, absorbed = n, m, set()
    while i > 0 or j > 0:
        d = D[i][j]
        if i > 0 and pat[i - 1] == "*" and j > 0 and D[i - 1][j - 1] == d:
            absorbed.add(j - 1)
            i, j = i - 1, j - 1
        elif i > 0 and pat[i - 1] == "*" and D[i - 1][j] == d:
            i -= 1
        elif i > 0 and j > 0 and pat[i - 1] != "*" and D[i - 1][j - 1] + (pat[i - 1] != pred[j - 1]) == d:
            i, j = i - 1, j - 1
        elif i > 0 and pat[i - 1] != "*" and D[i - 1][j] + 1 == d:
            i -= 1
        else:
            j -= 1
    vis = "".join(c for k, c in enumerate(pred) if k not in absorbed)
    return vis, pat.replace("*", "")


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
