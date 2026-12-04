"""NAFNet (Chen et al., "Simple Baselines for Image Restoration", ECCV 2022) for motion
deblurring. Shared by inference (methods/motion.py) and fine-tuning (scripts/train_nafnet.py).
Needs torch; imported lazily by the method.

    build_net(train_size)      the GoPro width-32 architecture (train_size given: official NAFNetLocal)
    load_net(weights, local)   + weights: the official GoPro file or our fine-tuned checkpoint;
                               global pooling by default (see load_net: local pooling breaks on our crops)
    deblur(net, x, work_height) optionally on a resized copy, back at the input size

The network code below is copied from the official repository
(https://github.com/megvii-research/NAFNet, basicsr/models/archs/{NAFNet_arch, arch_util,
local_arch}.py) because those files import the rest of its training framework. Only the
pieces the GoPro model needs are kept; LayerNorm2d uses plain torch ops instead of the
hand-written autograd function (same forward, autograd computes the same gradient).
State-dict keys are unchanged, so the official weights load strictly.

    MIT License, Copyright (c) 2022 megvii-model
    Permission is hereby granted, free of charge, to any person obtaining a copy of this
    software and associated documentation files (the "Software"), to deal in the Software
    without restriction, including without limitation the rights to use, copy, modify,
    merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to the following
    conditions: The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
    WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

Weights: weights/nafnet_gopro_width32.pth (official, {"params": state_dict}), see
weights/README.md. Our checkpoints are {"net": state_dict, "train_size": [N, 3, H, W]}.

Input/output: RGB float in [0, 1], (N, 3, H, W); the network pads to a multiple of 16
itself and returns the input size.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from alpr.data import repo_root

GOPRO_WEIGHTS = "weights/nafnet_gopro_width32.pth"
GOPRO_CFG = dict(width=32, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1])
GOPRO_TRAIN_SIZE = (1, 3, 256, 256)  # official GoPro training patches


# ---------------------------------------------------------------- official architecture
class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, drop_out_rate=0.0):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw_channel, 1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, 3, padding=1, stride=1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, 1, padding=0, stride=1, groups=1, bias=True)
        self.sca = nn.Sequential(  # simplified channel attention
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, 1, padding=0, stride=1, groups=1, bias=True),
        )
        self.sg = SimpleGate()
        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, 1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1, padding=0, stride=1, groups=1, bias=True)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta
        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class NAFNet(nn.Module):
    def __init__(self, img_channel=3, width=16, middle_blk_num=1, enc_blk_nums=(), dec_blk_nums=()):
        super().__init__()
        self.intro = nn.Conv2d(img_channel, width, 3, padding=1, stride=1, groups=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, 3, padding=1, stride=1, groups=1, bias=True)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan = chan * 2
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan = chan // 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp):
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)
        x = self.intro(inp)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)
        x = self.ending(x)
        x = x + inp
        return x[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h))


class AvgPool2d(nn.Module):
    """Test-time local statistics (TLSC, Chu et al. 2021): at test time the channel
    attention averages over a window 1.5x the training patch instead of the whole image.
    Official local_arch.AvgPool2d without the `fast_imp` branch (unused by the GoPro test)."""

    def __init__(self, kernel_size=None, base_size=None, auto_pad=True, train_size=None):
        super().__init__()
        self.kernel_size = kernel_size
        self.base_size = base_size
        self.auto_pad = auto_pad
        self.train_size = train_size

    def forward(self, x):
        if self.kernel_size is None and self.base_size:
            train_size = self.train_size
            if isinstance(self.base_size, int):
                self.base_size = (self.base_size, self.base_size)
            self.kernel_size = list(self.base_size)
            self.kernel_size[0] = x.shape[2] * self.base_size[0] // train_size[-2]
            self.kernel_size[1] = x.shape[3] * self.base_size[1] // train_size[-1]
        if self.kernel_size[0] >= x.size(-2) and self.kernel_size[1] >= x.size(-1):
            return F.adaptive_avg_pool2d(x, 1)
        n, c, h, w = x.shape
        s = x.cumsum(dim=-1).cumsum_(dim=-2)
        s = F.pad(s, (1, 0, 1, 0))
        k1, k2 = min(h, self.kernel_size[0]), min(w, self.kernel_size[1])
        s1, s2, s3, s4 = s[:, :, :-k1, :-k2], s[:, :, :-k1, k2:], s[:, :, k1:, :-k2], s[:, :, k1:, k2:]
        out = (s4 + s1 - s2 - s3) / (k1 * k2)
        if self.auto_pad:
            _h, _w = out.shape[2:]
            pad2d = ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2)
            out = F.pad(out, pad2d, mode="replicate")
        return out


def _replace_layers(model: nn.Module, base_size, train_size) -> None:
    for n, m in model.named_children():
        if len(list(m.children())) > 0:
            _replace_layers(m, base_size, train_size)
        if isinstance(m, nn.AdaptiveAvgPool2d):
            assert m.output_size == 1
            setattr(model, n, AvgPool2d(base_size=base_size, train_size=train_size))


def to_local(net: NAFNet, train_size=GOPRO_TRAIN_SIZE) -> NAFNet:
    """Official NAFNetLocal conversion, in place: global -> local pooling, window sizes fixed
    by one dummy forward of the training size (on CPU, before the net moves to a device)."""
    N, C, H, W = train_size
    _replace_layers(net, (int(H * 1.5), int(W * 1.5)), train_size)
    was_training = net.training
    net.eval()
    with torch.no_grad():
        net(torch.rand(1, C, H, W))
    net.train(was_training)
    return net


# ---------------------------------------------------------------- loading / inference
def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else repo_root() / p


def build_net(train_size=None) -> NAFNet:
    """GoPro width-32 NAFNet. train_size=None: global pooling (what training uses);
    otherwise the test-time local version for that training patch size."""
    net = NAFNet(img_channel=3, **GOPRO_CFG)
    return to_local(net, train_size) if train_size is not None else net


def read_weights(weights: str | Path | None = None) -> tuple[dict, tuple]:
    """(state_dict, training patch size) from the official GoPro file, one of our
    checkpoints ({"net", "train_size"}) or a plain state dict."""
    path = _abs(weights or GOPRO_WEIGHTS)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. GoPro weights: see weights/README.md")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "params" in state:
        return state["params"], GOPRO_TRAIN_SIZE
    if "net" in state:
        return state["net"], tuple(int(v) for v in state.get("train_size", GOPRO_TRAIN_SIZE))
    return state, GOPRO_TRAIN_SIZE


def load_net(weights: str | Path | None = None, local: bool = False) -> NAFNet:
    """Network with weights (None = official GoPro).

    local=False (default): global pooling in the channel attention, as in training.
    local=True: the official test-time NAFNetLocal (pooling window 1.5x the training patch).
    On our plate crops local pooling breaks the GoPro model: crops larger than the window
    (e.g. own 863x580) come out covered in a coloured grid pattern (mean change 45 grey
    levels vs 1.4 with global pooling; same with float64 and on CPU, and the pooling code
    matches torch's avg_pool2d), so it is off unless asked for."""
    state, train_size = read_weights(weights)
    net = build_net(train_size if local else None)
    net.load_state_dict(state, strict=True)
    return net.eval()


def deblur(net: nn.Module, x: torch.Tensor, work_height: int | None = None) -> torch.Tensor:
    """x (N,3,H,W) in [0,1] -> deblurred, same size, clipped to [0,1]. work_height: run the
    network on a copy resized to that many rows (then resize back)."""
    h, w = x.shape[-2:]
    if work_height and h != int(work_height):
        size = (int(work_height), max(1, round(w * int(work_height) / h)))
        small = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=size[0] < h)
        out = F.interpolate(net(small), size=(h, w), mode="bilinear", align_corners=False)
    else:
        out = net(x)
    return out.clamp(0.0, 1.0)
