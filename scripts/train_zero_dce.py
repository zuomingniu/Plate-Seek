"""Fine-tune Zero-DCE++ on plate crops (CPU is enough: the network has 10k parameters).

    python scripts/train_zero_dce.py --variant zeroref --run-dir runs/zdce_zeroref --time-limit 600
    python scripts/train_zero_dce.py --variant ocr     --run-dir runs/zdce_ocr     --time-limit 600
    (run the same command again to continue; it stops by itself after --epochs)

Variants
    zeroref  the official zero-reference objective only (Proposal Sec. 4.3): no labels,
             no clean references. 1600*TV(A) + spatial + 5*colour + 10*exposure(E=0.6).
    ocr      zeroref + lambda * OCR loss: the frozen OCR (fast-plate-ocr, converted to torch)
             reads the enhanced plate and the loss is -log P(true plate text). This uses
             the train labels, so it is an extension/ablation, not zero-reference.

Data (train split only; val split selects the epoch; test is never read here)
    own      our night crops, train split (real low light, often with motion blur)
    uc3m_n   UC3M-LP night plates, train split (real)
    synth    UC3M-LP day plates, train split, darkened on the fly: exposure log-uniform
             [0.02, 1] (so some stay bright), Poisson-Gaussian noise (full well 500-2000)
    Each epoch = all real night crops + as many random synthetic ones.
    --cv-fold k: 5-fold cross-validation over ALL UC3M-LP night plates (fold =
    crc32(plate_id) % 5): fold k is left out of training (evaluate it afterwards with
    run_experiment.py); no epoch selection, train for the epoch chosen in the main run.
    --no-uc3m-night: train on own + synthetic only, so all 343 UC3M-LP night plates can be
    used as test data (what our final models do); no epoch selection either.

Scale: every crop is cached at --image-height rows (128); the curve map is estimated on a
copy with --work-height rows (64), upsampled and applied to the 128-row image (losses are
computed there). At test time lowlight.zero_dce(work_height=64) estimates the curve map the
same way and applies it at full resolution. The OCR loss reads the plate box + 25% (the
same view the evaluation gives the OCR), resized to the OCR's 64x128.

Validation after every epoch (epoch 0 = the official weights): plate accuracy of the
frozen OCR on own val + UC3M val night ("real") and on 80 UC3M val day plates darkened
to exposure 0.3/0.1/0.03 ("synth"). best.pth = epoch with the highest mean of the two.
Outputs in --run-dir: log.csv, epoch_NN.pth, best.pth, best.json, state.pt (for resuming).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from alpr import data as D
from alpr import metrics as M
from alpr import zero_dce as Z
from alpr.degrade import low_light

KEEP = r"[A-Z0-9]"


# ---------------------------------------------------------------- data cache
def _record(row, root: Path, work_height: int, kind: str, margin: float = 0.25) -> dict:
    img = D.imread_rgb(D.resolve_data(row.path) if not Path(row.path).is_absolute() else row.path)
    s = work_height / img.shape[0]
    img = cv2.resize(img, (max(8, round(img.shape[1] * s)), work_height), interpolation=cv2.INTER_LINEAR)
    c = D.parse_corners(row.corners) * s
    (x0, y0), (x1, y1) = c.min(0), c.max(0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    H, W = img.shape[:2]
    box = (int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, np.ceil(x1 + mx))), int(min(H, np.ceil(y1 + my))))
    return {"img": img, "box": box, "text": row.plate_text, "plate_id": row.plate_id,
            "image_id": row.image_id, "kind": kind}


def build_cache(path: Path, work_height: int, time_limit: float, t0: float) -> dict | None:
    """Resized crops of every image this script may use. Built in pieces (resumable)."""
    if path.exists():
        return pickle.loads(path.read_bytes())
    part = path.with_suffix(".part")
    recs = pickle.loads(part.read_bytes()) if part.exists() else {}
    root = D.data_root()
    uc = D.load_manifest(root / "manifests" / "uc3m_crops.csv")
    own = D.load_manifest(root / "manifests" / "own_crops.csv")
    rng = np.random.default_rng(253)
    val_day = uc[(uc.split == "val") & (uc.artifact == "day")]
    val_day = val_day.iloc[np.sort(rng.choice(len(val_day), 80, replace=False))]
    jobs = ([(r, "own") for r in own[own.split.isin(["train", "val"])].itertuples()]
            + [(r, "uc3m_n") for r in uc[uc.artifact == "night"].itertuples()]  # all splits: CV folds
            + [(r, "synth") for r in uc[(uc.split == "train") & (uc.artifact == "day")].itertuples()]
            + [(r, "synth_val") for r in val_day.itertuples()])
    for n, (row, kind) in enumerate(jobs):
        if row.image_id in recs:
            continue
        rec = _record(row, root, work_height, kind)
        rec["split"] = row.split
        recs[row.image_id] = rec
        if time.time() - t0 > time_limit:
            part.write_bytes(pickle.dumps(recs))
            print(f"cache: {len(recs)}/{len(jobs)} images, run again to continue")
            return None
    # fixed synthetic validation set: each val day plate at three exposures
    val = []
    for rec in [r for r in recs.values() if r["kind"] == "synth_val"]:
        for e in (0.3, 0.1, 0.03):
            g = np.random.default_rng([253, zlib.crc32(rec["image_id"].encode()), int(e * 1000)])
            val.append({**rec, "img": low_light(rec["img"], g, {}, exposure=e, full_well=1000, read_noise=0.002),
                        "kind": f"synth_e{e}"})
    cache = {"recs": [r for r in recs.values() if r["kind"] != "synth_val"], "synth_val": val,
             "work_height": work_height}
    path.write_bytes(pickle.dumps(cache))
    part.unlink(missing_ok=True)
    print(f"cache ready: {len(cache['recs'])} images + {len(val)} synthetic val -> {path}")
    return cache


def fold_of(plate_id: str) -> int:
    return zlib.crc32(plate_id.encode()) % 5


def split_sets(cache: dict, cv_fold: int | None, no_uc3m_night: bool = False):
    recs = cache["recs"]
    if no_uc3m_night:  # final models: every UC3M-LP night plate stays unseen
        train_real = [r for r in recs if r["kind"] == "own" and r["split"] == "train"]
        val_real = [r for r in recs if r["kind"] == "own" and r["split"] == "val"]
    elif cv_fold is None:
        train_real = [r for r in recs if r["kind"] in ("own", "uc3m_n") and r["split"] == "train"]
        val_real = [r for r in recs if r["kind"] in ("own", "uc3m_n") and r["split"] == "val"]
    else:
        train_real = ([r for r in recs if r["kind"] == "own" and r["split"] == "train"]
                      + [r for r in recs if r["kind"] == "uc3m_n" and fold_of(r["plate_id"]) != cv_fold])
        val_real = [r for r in recs if r["kind"] == "own" and r["split"] == "val"]
    synth = [r for r in recs if r["kind"] == "synth"]
    return train_real, synth, val_real, cache["synth_val"][:240]  # 80 plates x 3 exposures


def degrade_synth(rec: dict, rng: np.random.Generator) -> np.ndarray:
    e = float(np.exp(rng.uniform(np.log(0.02), np.log(1.0))))
    return low_light(rec["img"], rng, {}, exposure=e, full_well=float(rng.uniform(500, 2000)), read_noise=0.002)


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(net, ocr, recs: list[dict], work_height: int, enhance: bool = True, batch: int = 32) -> list[bool]:
    hits = []
    for i in range(0, len(recs), batch):
        views = []
        for r in recs[i:i + batch]:
            x = Z.to_tensor(r["img"])
            if enhance:
                x = Z.enhance(net, x[None], work_height)[0][0]
            views.append(Z.ocr_input(x, r["box"]))
        for r, p in zip(recs[i:i + batch], Z.decode(ocr(torch.stack(views)))):
            pred, gt = M.visible_pair(p, r["text"], KEEP)
            hits.append(bool(M.exact_match(pred, gt)))
    return hits


def val_metrics(net, ocr, val_real, val_synth, work_height, enhance=True) -> dict:
    hr = evaluate(net, ocr, val_real, work_height, enhance)
    hs = evaluate(net, ocr, val_synth, work_height, enhance)
    out = {"acc_real": float(np.mean(hr)) if hr else np.nan, "acc_synth": float(np.mean(hs))}
    for kind in sorted({r["kind"] for r in val_real + val_synth}):
        h = [x for x, r in zip(hr + hs, val_real + val_synth) if r["kind"] == kind]
        out[f"acc_{kind}"] = float(np.mean(h))
    out["score"] = float(np.nanmean([out["acc_real"], out["acc_synth"]]))
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["zeroref", "ocr"], required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)  # official
    ap.add_argument("--weight-decay", type=float, default=1e-4)  # official
    ap.add_argument("--grad-clip", type=float, default=0.1)  # official
    ap.add_argument("--lambda-ocr", type=float, default=1.0, help="weight of the OCR loss (variant ocr)")
    ap.add_argument("--image-height", type=int, default=128, help="rows of the cached crops (losses)")
    ap.add_argument("--work-height", type=int, default=64, help="rows the curve map is estimated at")
    ap.add_argument("--cv-fold", type=int, choices=range(5), help="leave this UC3M-LP night fold out")
    ap.add_argument("--no-uc3m-night", action="store_true",
                    help="train without any UC3M-LP night plate (own + synthetic only); no epoch selection")
    ap.add_argument("--cache", default=None, help="default: <data root>/cache/zero_dce_h<image-height>.pkl")
    ap.add_argument("--time-limit", type=float, default=float("inf"), help="seconds per call; run again to resume")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = all cores)")
    ap.add_argument("--seed", type=int, default=253)
    ap.add_argument("--exposure", type=float, default=0.6,
                    help="target exposure E of the exposure-control loss (official 0.6); 12/1 val sensitivity")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads or max(1, os.cpu_count() or 1))
    cache_path = Path(args.cache) if args.cache else D.data_root() / "cache" / f"zero_dce_h{args.image_height}.pkl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = build_cache(cache_path, args.image_height, args.time_limit, t0)
    if cache is None:
        return
    train_real, synth, val_real, val_synth = split_sets(cache, args.cv_fold, args.no_uc3m_night)
    run = Path(args.run_dir)
    run = run if run.is_absolute() else D.repo_root() / run
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))

    net = Z.load_net()  # official Epoch99.pth = starting point
    ocr = Z.TorchOCR()
    loss_fn = Z.ZeroReferenceLoss(exposure=args.exposure)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log_path, state_path = run / "log.csv", run / "state.pt"
    state = {"epoch": 0, "pos": 0, "order": None, "sums": {}}
    if state_path.exists():
        s = torch.load(state_path, weights_only=False)
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        state = s["state"]
        print(f"resumed at epoch {state['epoch'] + 1}, batch {state['pos'] // args.batch}")
    else:
        net.eval()
        base = val_metrics(net, ocr, val_real, val_synth, args.work_height, enhance=False)
        pre = val_metrics(net, ocr, val_real, val_synth, args.work_height)
        pd.DataFrame([{"epoch": -1, "note": "no enhancement", **base},
                      {"epoch": 0, "note": "official weights", **pre}]).to_csv(log_path, index=False)
        torch.save({"net": net.state_dict()}, run / "epoch_00.pth")
        print(f"train: {len(train_real)} real + {len(train_real)} of {len(synth)} synthetic per epoch; "
              f"val: {len(val_real)} real, {len(val_synth)} synthetic")
        print("no enhancement :", {k: round(v, 3) for k, v in base.items()})
        print("official (ep 0):", {k: round(v, 3) for k, v in pre.items()})

    def save_state():
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "state": state}, state_path)

    while state["epoch"] < args.epochs:
        e = state["epoch"] + 1
        if state["order"] is None:  # this epoch's samples: all real + same number of synthetic
            g = np.random.default_rng([args.seed, e])
            pick = g.choice(len(synth), min(len(synth), len(train_real)), replace=False)
            items = [("r", i) for i in range(len(train_real))] + [("s", int(i)) for i in pick]
            state["order"] = [items[i] for i in g.permutation(len(items))]
            state["pos"], state["sums"] = 0, {}
        net.train()
        while state["pos"] < len(state["order"]):
            if time.time() - t0 > args.time_limit:
                save_state()
                print(f"time limit: epoch {e}, {state['pos']}/{len(state['order'])} samples; run again to continue")
                return
            chunk = state["order"][state["pos"]:state["pos"] + args.batch]
            parts, views, texts = [], [], []
            for j, (src, i) in enumerate(chunk):
                rec = train_real[i] if src == "r" else synth[i]
                img = rec["img"] if src == "r" else degrade_synth(
                    rec, np.random.default_rng([args.seed, e, state["pos"] + j]))
                x = Z.to_tensor(img)[None]
                enh, a = Z.enhance(net, x, args.work_height)
                parts.append(loss_fn(x, enh, a))
                views.append(Z.ocr_input(enh[0], rec["box"]))
                texts.append(rec["text"])
            loss_parts = {k: torch.stack([p[k] for p in parts]).mean() for k in parts[0]}
            loss = loss_parts["zeroref"]
            if args.variant == "ocr":
                loss_parts["ocr"] = Z.slot_nll(ocr(torch.stack(views)), texts)
                loss = loss + args.lambda_ocr * loss_parts["ocr"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            for k, v in loss_parts.items():
                state["sums"][k] = state["sums"].get(k, 0.0) + float(v) * len(chunk)
            state["pos"] += len(chunk)
        net.eval()
        vm = val_metrics(net, ocr, val_real, val_synth, args.work_height)
        n = len(state["order"])
        row = {"epoch": e, "note": "", **{f"loss_{k}": v / n for k, v in state["sums"].items()}, **vm,
               "seconds": round(time.time() - t0)}
        log = pd.read_csv(log_path)
        pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(log_path, index=False)
        torch.save({"net": net.state_dict()}, run / f"epoch_{e:02d}.pth")
        print(f"epoch {e}: " + ", ".join(f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)))
        state["epoch"], state["order"] = e, None
        save_state()

    log = pd.read_csv(log_path)
    trained = log[log.epoch >= 0]
    fixed = args.cv_fold is not None or args.no_uc3m_night  # epochs chosen in the main run
    best = int(trained.epoch.iloc[-1]) if fixed else int(trained.loc[trained.score.idxmax(), "epoch"])
    shutil.copy(run / f"epoch_{best:02d}.pth", run / "best.pth")
    info = {"best_epoch": best, **{k: v for k, v in trained[trained.epoch == best].iloc[0].items()
                                   if isinstance(v, (int, float))}}
    (run / "best.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"done. best epoch {best} -> {run / 'best.pth'}")


if __name__ == "__main__":
    main()
