"""Zero-DCE++ helpers shared by inference (methods/lowlight.py) and fine-tuning
(scripts/train_zero_dce.py). Needs torch; imported lazily.

    load_net(weights)                 official network (third_party/.../model.py) + weights
    enhance(net, x, work_height)      curve map estimated on a copy resized to `work_height`
                                      rows, upsampled and applied at full resolution
                                      (Zero-DCE++'s own speed trick, with any scale)
    ZeroReferenceLoss                 the four official losses (Myloss.py / lowlight_train.py),
                                      same weights, without the hard-coded .cuda()
    TorchOCR                          the frozen fast-plate-ocr model converted from ONNX to
                                      torch, so a loss can back-propagate through it
    slot_nll / decode                 OCR loss and greedy decoding for its 10 output slots
"""

from __future__ import annotations

import importlib.util
import itertools
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alpr.data import repo_root

REPO = "third_party/Zero-DCE_extension/Zero-DCE++"
# oneDNN's depthwise convolutions were ~3x slower than PyTorch's own kernels on our CPUs
# (Zero-DCE++ is all depthwise-separable convs). ALPR_MKLDNN=1 turns oneDNN back on.
torch.backends.mkldnn.enabled = os.environ.get("ALPR_MKLDNN", "0") == "1"
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
PAD = ALPHABET.index("_")
SLOTS = 10
OCR_H, OCR_W = 64, 128


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else repo_root() / p


def load_net(weights: str | Path | None = None, repo_dir: str | Path = REPO) -> nn.Module:
    """Official enhance_net_nopool (scale_factor=1: scaling is done by enhance())."""
    repo = _abs(repo_dir)
    if not (repo / "model.py").exists():
        raise FileNotFoundError(f"{repo / 'model.py'} not found. Run: python scripts/setup.py zerodce")
    spec = importlib.util.spec_from_file_location("zero_dce_pp_model", repo / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.enhance_net_nopool(1)
    w = _abs(weights) if weights else repo / "snapshots_Zero_DCE++" / "Epoch99.pth"
    state = torch.load(w, map_location="cpu", weights_only=True)
    net.load_state_dict(state["net"] if "net" in state else state)  # our checkpoints wrap it
    return net


def curve_map(net: nn.Module, x: torch.Tensor, work_height: int | None) -> torch.Tensor:
    """x: (N,3,H,W) in [0,1]. Returns the 3-channel curve parameter map at full size."""
    h, w = x.shape[-2:]
    if work_height and h != work_height:
        small = F.interpolate(x, size=(int(work_height), max(1, round(w * work_height / h))),
                              mode="bilinear", align_corners=False)
        _, a = net(small)
        return F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
    _, a = net(x)
    return a


def enhance(net: nn.Module, x: torch.Tensor, work_height: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    a = curve_map(net, x, work_height)
    return net.enhance(x, a), a


# ---------------------------------------------------------------- zero-reference losses
class ZeroReferenceLoss(nn.Module):
    """Official Zero-DCE++ objective: 1600*TV(A) + spa + 5*color + 10*exp(E=0.6, 16x16)."""

    def __init__(self, exposure: float = 0.6, patch: int = 16, w_tv: float = 1600.0,
                 w_spa: float = 1.0, w_col: float = 5.0, w_exp: float = 10.0):
        super().__init__()
        self.E, self.patch = exposure, patch
        self.w = dict(tv=w_tv, spa=w_spa, col=w_col, exp=w_exp)
        k = torch.zeros(4, 1, 3, 3)
        k[0, 0, 1, 0], k[1, 0, 1, 2], k[2, 0, 0, 1], k[3, 0, 2, 1] = -1, -1, -1, -1
        k[:, 0, 1, 1] = 1
        self.register_buffer("k", k)  # left, right, up, down differences

    def spa(self, org, enh):
        o = F.avg_pool2d(org.mean(1, keepdim=True), 4)
        e = F.avg_pool2d(enh.mean(1, keepdim=True), 4)
        return ((F.conv2d(o, self.k, padding=1) - F.conv2d(e, self.k, padding=1)) ** 2).sum(1).mean()

    def exp(self, enh):
        return ((F.avg_pool2d(enh.mean(1, keepdim=True), self.patch) - self.E) ** 2).mean()

    @staticmethod
    def col(enh):
        r, g, b = enh.mean((2, 3)).unbind(1)
        return torch.sqrt((r - g) ** 4 + (r - b) ** 4 + (b - g) ** 4).mean()

    @staticmethod
    def tv(a):
        n, _, h, w = a.shape
        h_tv = ((a[:, :, 1:] - a[:, :, :-1]) ** 2).sum() / ((h - 1) * w)
        w_tv = ((a[:, :, :, 1:] - a[:, :, :, :-1]) ** 2).sum() / (h * (w - 1))
        return 2 * (h_tv + w_tv) / n

    def forward(self, org, enh, a) -> dict[str, torch.Tensor]:
        parts = {"tv": self.tv(a), "spa": self.spa(org, enh), "col": self.col(enh), "exp": self.exp(enh)}
        parts = {k: self.w[k] * v for k, v in parts.items()}
        parts["zeroref"] = sum(parts.values())
        return parts


# ---------------------------------------------------------------- differentiable OCR
def ocr_onnx_path(model: str = "cct-s-v2-global-model") -> Path:
    from fast_plate_ocr import LicensePlateRecognizer

    LicensePlateRecognizer(model, device="cpu")  # downloads on first use
    hits = sorted((Path.home() / ".cache" / "fast-plate-ocr" / model).glob("*.onnx"))
    if not hits:
        raise FileNotFoundError(f"ONNX file of {model} not found under ~/.cache/fast-plate-ocr")
    return hits[0]


class TorchOCR(nn.Module):
    """fast-plate-ocr (frozen) as a torch module. Input (N,3,64,128) in [0,1];
    output (N,10,37) slot probabilities. Identical to the ONNX model up to 1e-14."""

    def __init__(self, model: str = "cct-s-v2-global-model"):
        super().__init__()
        import onnx
        from onnx2torch import convert

        self.net = convert(onnx.load(str(ocr_onnx_path(model)))).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        out = self.net((x * 255.0).permute(0, 2, 3, 1))  # the ONNX graph expects NHWC 0..255
        return out[0] if isinstance(out, (list, tuple)) else out


def ocr_input(img: torch.Tensor, box: tuple[int, int, int, int]) -> torch.Tensor:
    """img (3,H,W); box (x0,y0,x1,y1) = the OCR view. Bilinear resize like the OCR (cv2 linear)."""
    x0, y0, x1, y1 = box
    return F.interpolate(img[None, :, y0:y1, x0:x1], size=(OCR_H, OCR_W), mode="bilinear", align_corners=False)[0]


def _variants(text: str) -> list[list[int]]:
    """Slot targets for a label. Each '*' (masked character in UC3M-LP) is either one
    slot that may hold any character (-1) or nothing at all; pad '_' to 10 slots."""
    stars = [i for i, c in enumerate(text) if c == "*"]
    out = []
    for keep in itertools.product([True, False], repeat=len(stars)):
        drop = {s for s, k in zip(stars, keep) if not k}
        seq = [-1 if c == "*" else ALPHABET.index(c) for i, c in enumerate(text) if i not in drop]
        if len(seq) <= SLOTS:
            out.append(seq + [PAD] * (SLOTS - len(seq)))
    return out


def slot_nll(probs: torch.Tensor, texts: list[str]) -> torch.Tensor:
    """Mean over images of -log P(label), marginalised over the '*' alignments."""
    logp = torch.log(probs.clamp_min(1e-8))
    log_any = torch.log((1 - probs[..., PAD]).clamp_min(1e-8))  # a slot holding some character
    losses = []
    for i, t in enumerate(texts):
        t = "".join(c for c in t.upper() if c in ALPHABET or c == "*")
        v = torch.tensor(_variants(t), dtype=torch.long)  # (V, 10)
        known = logp[i].gather(1, v.clamp_min(0).T).T  # (V, 10)
        ll = torch.where(v >= 0, known, log_any[i].expand_as(known)).sum(1)
        losses.append(-torch.logsumexp(ll, 0) / SLOTS)
    return torch.stack(losses).mean()


def decode(probs: torch.Tensor) -> list[str]:
    idx = probs.argmax(-1).cpu().numpy()
    return ["".join(ALPHABET[j] for j in row).rstrip("_") for row in idx]  # like fast-plate-ocr


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
