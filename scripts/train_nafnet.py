"""Fine-tune NAFNet (official GoPro width-32 weights) on synthetic motion blur of plate crops.
Proposal Sec. 5.2. Needs a CUDA GPU in practice (17 M parameters).

    python scripts/train_nafnet.py --run-dir runs/nafnet_ft
    python scripts/train_nafnet.py --run-dir runs/nafnet_ft_enc4 --freeze-enc 4

Training pairs (train split only)
    sharp    UC3M-LP day plates (train) + our clean references (own train); own crops are
             drawn with replacement so they make up --own-frac of every epoch (our test
             plates are Californian, UC3M-LP plates Spanish)
    blurred  linear motion PSF, length U(3, 25) px (--blur-length; with --blur-short S F a share F of the
             patches draws from U(min, S) and the rest from U(S, max)), angle U(0, 180) (alpr.degrade.motion_blur,
             linear light), then Poisson-Gaussian noise at normal exposure (alpr.degrade.low_light,
             full well U(500, 2000), read noise 0.002). Target = the sharp patch without noise.
    patch    --patch H W (128 256) around a random point of the plate box (reflect-padded
             when the crop is smaller), blurred with a margin so the borders are valid; no flips
Model       GoPro weights; --freeze-enc N freezes the input conv and the first N encoder stages
            (with their downsampling convs). The official recipe at a lower learning rate:
            AdamW (betas 0.9/0.9, weight decay 1e-3), cosine decay, gradient-norm clip 0.01,
            PSNR loss.
Validation  after every epoch, with the network as motion.nafnet runs it (global pooling, full
            crop at native resolution), scored like the pipeline
            (OCR view = plate box + 25%, frozen fast-plate-ocr, visible characters):
    synth    every UC3M-LP day/val plate degraded exactly as configs/motion.yaml does
             (same seeds, so the numbers equal run_experiment.py on that config): lengths 5/15/25
    real     own val photos of type blur / blur+perspective / lowlight+blur with a plate at
             least --min-plate-width px wide (smaller ones are low-res previews)
    epoch -1 = no deblurring, epoch 0 = GoPro weights. best.pth = the fine-tuned epoch with the
    highest synthetic accuracy (earliest on ties); real accuracy is logged, not used to choose.
Outputs in --run-dir: args.json, log.csv, last.pth, best.pth, best.json
    checkpoints are {"net": state_dict, "train_size": [1, 3, H, W]} (motion.nafnet `weights:`)
The test split is never read.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from alpr import data as D
from alpr import metrics as M
from alpr import nafnet as N
from alpr.config import load_config
from alpr.degrade import low_light, motion_blur
from alpr.ocr import build_recognizer
from alpr.pipeline import apply_degradations, expand_conditions, ocr_view

KEEP = r"[A-Z0-9]"
REAL_BLUR = ["blur", "blur+perspective", "lowlight+blur"]
MARGIN = 16  # minimum blur margin around a training patch (raised to > half the largest PSF)


# ---------------------------------------------------------------- data
def load_rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.itertuples(index=False):
        out.append({"img": D.imread_rgb(D.resolve_data(r.path)), "corners": D.parse_corners(r.corners),
                    "text": r.plate_text, "image_id": r.image_id, "artifact": r.artifact, "source": r.source})
    return out


def plate_width(corners: np.ndarray) -> float:
    return float(np.linalg.norm(corners[1] - corners[0]))


def crop_pad(img: np.ndarray, top: int, left: int, h: int, w: int) -> np.ndarray:
    """img[top:top+h, left:left+w], reflect-padded where the window leaves the image."""
    import cv2

    H, W = img.shape[:2]
    t, l, b, r = max(top, 0), max(left, 0), min(top + h, H), min(left + w, W)
    part = img[t:b, l:r]
    pads = (t - top, top + h - b, l - left, left + w - r)
    if any(pads):
        part = cv2.copyMakeBorder(part, *pads, borderType=cv2.BORDER_REFLECT_101)
    return part


class BlurPairs(torch.utils.data.Dataset):
    """Index = (epoch, position, source, item): the sample and its degradation are a pure
    function of the index, so runs are reproducible for any number of workers."""

    def __init__(self, sources: dict[str, list[dict]], patch: tuple[int, int], seed: int,
                 blur_length: tuple[float, float] = (3, 25), blur_short: tuple[float, float] | None = None):
        self.sources, self.patch, self.seed = sources, patch, seed
        self.blur_length, self.blur_short = tuple(blur_length), blur_short
        self.margin = max(MARGIN, math.ceil(self.blur_length[1] / 2) + 2)

    def sample_length(self, rng) -> float:
        lo, hi = self.blur_length
        if self.blur_short is None:
            return float(rng.uniform(lo, hi))
        split, frac = self.blur_short
        return float(rng.uniform(lo, split) if rng.uniform() < frac else rng.uniform(split, hi))

    def __len__(self):  # unused (the sampler gives the indices)
        return sum(len(v) for v in self.sources.values())

    def __getitem__(self, idx):
        epoch, pos, src, i = idx
        rec = self.sources[src][i]
        rng = np.random.default_rng([self.seed, epoch, pos])
        ph, pw = self.patch
        m = self.margin
        hh, ww = ph + 2 * m, pw + 2 * m
        img, c = rec["img"], rec["corners"]
        H, W = img.shape[:2]
        (x0, y0), (x1, y1) = c.min(0), c.max(0)
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        left = int(np.clip(round(cx - ww / 2), 0, W - ww)) if W >= ww else (W - ww) // 2
        top = int(np.clip(round(cy - hh / 2), 0, H - hh)) if H >= hh else (H - hh) // 2
        win = crop_pad(img, top, left, hh, ww)
        blurred = motion_blur(win, rng, {}, length=self.sample_length(rng), angle=float(rng.uniform(0, 180)))
        noisy = low_light(blurred, rng, {}, exposure=1.0, full_well=float(rng.uniform(500, 2000)), read_noise=0.002)
        sl = (slice(m, m + ph), slice(m, m + pw))

        def t(a):
            return torch.from_numpy(np.ascontiguousarray(a[sl], dtype=np.float32) / 255.0).permute(2, 0, 1)

        return t(noisy), t(win)


def epoch_order(n_uc: int, n_own: int, own_frac: float, epoch: int, seed: int) -> list[tuple]:
    g = np.random.default_rng([seed, epoch, 7])
    items = [("uc3m", int(i)) for i in g.permutation(n_uc)]
    if n_own and own_frac > 0:
        k = round(n_uc * own_frac / (1 - own_frac))
        items += [("own", int(i)) for i in g.integers(0, n_own, k)]
    items = [items[i] for i in g.permutation(len(items))]
    return [(epoch, pos, s, i) for pos, (s, i) in enumerate(items)]


# ---------------------------------------------------------------- validation
def synthetic_val(rows: list[dict], cfg: dict) -> list[dict]:
    """Every row degraded under every condition of configs/motion.yaml, same seeds as the pipeline."""
    seed = int(cfg.get("seed", 253))
    out = []
    for r in rows:
        for ci, (label, steps) in enumerate(expand_conditions(cfg.get("degradation"))):
            rng = np.random.default_rng([seed, zlib.crc32(r["image_id"].encode()), ci])
            side = {"corners": r["corners"].copy()}
            out.append({**r, "clean": r["img"], "img": apply_degradations(r["img"], steps, rng, side),
                        "condition": label})
    return out


@torch.no_grad()
def run_net(net: nn.Module | None, img: np.ndarray, device: str) -> np.ndarray:
    if net is None:
        return img
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    out = N.deblur(net, x)
    return np.clip(np.round(out[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)


def evaluate(net, recs: list[dict], ocr, device: str, margin: float, batch: int = 64) -> pd.DataFrame:
    rows = []
    for i in range(0, len(recs), batch):
        chunk = recs[i:i + batch]
        outs = [run_net(net, r["img"], device) for r in chunk]
        preds = ocr([ocr_view(o, r["corners"], margin) for o, r in zip(outs, chunk)])
        for r, o, p in zip(chunk, outs, preds):
            pred, gt = M.visible_pair(p, r["text"], KEEP)
            rows.append({"condition": r.get("condition", r["artifact"]), "exact": M.exact_match(pred, gt),
                         "cer": M.cer(pred, gt), "psnr": M.psnr(r["clean"], o) if "clean" in r else np.nan})
    return pd.DataFrame(rows)


def val_metrics(net, synth, real, ocr, device, margin) -> dict:
    s, r = evaluate(net, synth, ocr, device, margin), evaluate(net, real, ocr, device, margin)
    out = {"acc_synth": float(s.exact.mean()), "cer_synth": float(s.cer.mean()), "psnr_synth": float(s.psnr.mean()),
           "acc_real": float(r.exact.mean()) if len(r) else np.nan, "cer_real": float(r.cer.mean()) if len(r) else np.nan}
    for cond, g in s.groupby("condition", sort=False):
        out[f"acc_{cond}"] = float(g.exact.mean())
        out[f"psnr_{cond}"] = float(g.psnr.mean())
    return out


def eval_net(train_net: nn.Module) -> nn.Module:
    """The network as motion.nafnet runs it (global pooling, eval mode)."""
    return train_net.eval()


# ---------------------------------------------------------------- main
def psnr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Official NAFNet PSNRLoss: 10/ln(10) * mean over images of log(MSE)."""
    return (10 / math.log(10)) * torch.log(((pred - target) ** 2).mean(dim=(1, 2, 3)) + 1e-8).mean()


def freeze_encoder(net: N.NAFNet, n: int) -> None:
    mods = [net.intro] + [m for k in range(n) for m in (net.encoders[k], net.downs[k])] if n > 0 else []
    for m in mods:
        for p in m.parameters():
            p.requires_grad_(False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, nargs=2, default=[128, 256], metavar=("H", "W"))
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=0.01)
    ap.add_argument("--freeze-enc", type=int, default=2, choices=range(5),
                    help="freeze the input conv + this many encoder stages (0 = train everything)")
    ap.add_argument("--own-frac", type=float, default=0.25, help="share of own clean crops in each epoch")
    ap.add_argument("--min-plate-width", type=float, default=80, help="real val: skip smaller plates (previews)")
    ap.add_argument("--val-config", default="configs/motion.yaml", help="synthetic val = this config's degradation")
    ap.add_argument("--blur-length", type=float, nargs=2, default=[3, 25], metavar=("MIN", "MAX"),
                    help="training PSF lengths in px")
    ap.add_argument("--blur-short", type=float, nargs=2, default=None, metavar=("SPLIT", "FRAC"),
                    help="draw FRAC of the lengths from U(MIN, SPLIT), the rest from U(SPLIT, MAX)")
    ap.add_argument("--val-every", type=int, default=1, help="validate every N epochs (and after the last)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=253)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    run = Path(args.run_dir)
    run = run if run.is_absolute() else D.repo_root() / run
    if (run / "log.csv").exists():
        raise SystemExit(f"{run} already has a log.csv: choose a new --run-dir (no resume)")
    run.mkdir(parents=True, exist_ok=True)
    from alpr.pipeline import git_info

    (run / "args.json").write_text(json.dumps({**vars(args), "git": git_info()}, indent=2))

    root = D.data_root()
    uc = D.load_manifest(root / "manifests" / "uc3m_crops.csv")
    own = D.load_manifest(root / "manifests" / "own_crops.csv")
    sources = {"uc3m": load_rows(uc[(uc.split == "train") & (uc.artifact == "day")]),
               "own": load_rows(own[(own.split == "train") & (own.artifact == "clean")])}
    cfg = load_config(D.repo_root() / args.val_config)
    synth = synthetic_val(load_rows(uc[(uc.split == "val") & (uc.artifact == "day")]), cfg)
    real = [r for r in load_rows(own[(own.split == "val") & own.artifact.isin(REAL_BLUR)])
            if plate_width(r["corners"]) >= args.min_plate_width]
    margin = cfg.get("ocr_crop_margin", 0.25)
    ocr = build_recognizer(cfg.get("ocr") or {})
    print(f"train: {len(sources['uc3m'])} UC3M-LP + {len(sources['own'])} own sharp crops "
          f"(own = {args.own_frac:.0%} of each epoch); val: {len(synth)} synthetic, {len(real)} real")

    dev = args.device
    train_size = (1, 3, *args.patch)
    state, _ = N.read_weights(None)
    net = N.build_net(None)
    net.load_state_dict(state, strict=True)
    freeze_encoder(net, args.freeze_enc)
    net = net.to(dev)
    params = [p for p in net.parameters() if p.requires_grad]
    n_all, n_tr = sum(p.numel() for p in net.parameters()), sum(p.numel() for p in params)
    print(f"NAFNet: {n_all / 1e6:.2f} M weights, {n_tr / 1e6:.2f} M trainable (freeze-enc {args.freeze_enc})")

    rows = []
    for epoch, note, model in [(-1, "no deblurring", None), (0, "GoPro weights", N.load_net(None).to(dev))]:
        vm = val_metrics(model, synth, real, ocr, dev, margin)
        rows.append({"epoch": epoch, "note": note, **vm, "seconds": round(time.time() - t0)})
        print(f"epoch {epoch:2d} ({note}): " + ", ".join(f"{k}={v:.3f}" for k, v in vm.items() if k.startswith(("acc", "psnr_s"))))
        pd.DataFrame(rows).to_csv(run / "log.csv", index=False)

    ds = BlurPairs(sources, tuple(args.patch), args.seed, args.blur_length, args.blur_short)
    per_epoch = len(epoch_order(len(sources["uc3m"]), len(sources["own"]), args.own_frac, 1, args.seed)) // args.batch
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.9), weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=per_epoch * args.epochs, eta_min=1e-7)
    best = (-1.0, None)
    for epoch in range(1, args.epochs + 1):
        order = epoch_order(len(sources["uc3m"]), len(sources["own"]), args.own_frac, epoch, args.seed)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, sampler=order, num_workers=args.workers,
                                         pin_memory=True, drop_last=True)
        net.train()
        losses = []
        for inp, tgt in dl:
            inp, tgt = inp.to(dev, non_blocking=True), tgt.to(dev, non_blocking=True)
            loss = psnr_loss(net(inp), tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            sched.step()
            losses.append(float(loss))
        ckpt = {"net": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "train_size": list(train_size)}
        torch.save(ckpt, run / "last.pth")
        if epoch % args.val_every and epoch != args.epochs:
            print(f"epoch {epoch:2d}: loss {np.mean(losses):.3f} [{time.time() - t0:.0f} s]")
            continue
        vm = val_metrics(eval_net(net), synth, real, ocr, dev, margin)
        rows.append({"epoch": epoch, "note": "", "loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0], **vm,
                     "seconds": round(time.time() - t0)})
        pd.DataFrame(rows).to_csv(run / "log.csv", index=False)
        if vm["acc_synth"] > best[0]:
            best = (vm["acc_synth"], epoch)
            torch.save(ckpt, run / "best.pth")
        print(f"epoch {epoch:2d}: loss {np.mean(losses):.3f}, " + ", ".join(
            f"{k}={v:.3f}" for k, v in vm.items() if k.startswith(("acc", "psnr_s"))) + f" [{time.time() - t0:.0f} s]")

    info = {"best_epoch": best[1], **{k: v for k, v in rows[[r["epoch"] for r in rows].index(best[1])].items()
                                      if isinstance(v, (int, float))}}
    (run / "best.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"done. best epoch {best[1]} (synthetic accuracy {best[0]:.3f}) -> {run / 'best.pth'}")


if __name__ == "__main__":
    main()
