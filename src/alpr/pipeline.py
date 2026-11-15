"""Experiment runner: degrade -> preprocess (method chain) -> fixed OCR -> metrics.

Config keys used here (see configs/*.yaml):

seed: 253
dataset: {manifest (path or list), split, sources, artifacts, limit}
ocr: {backend, model, device}
text: {keep}
oracle: [corners | ...]          # side info every chain may see (default: none)
degradation:                     # optional; omit for real degraded data
  - {name: low_light, params: {exposure: [1.0, 0.1], full_well: {uniform: [500, 2000]}}}
methods:                         # name -> chain (list of steps) or {steps, oracle}
  none: []
  clahe: [{name: lowlight.clahe, params: {clip_limit: 2.0}}]
select:                          # optional: per image, keep the method the OCR is most sure of
  pick: {from: [none, clahe], score: mean}     # (see add_selection; never looks at the true text)

List-valued params form a sweep (cartesian product = one "condition" each);
{uniform: [a, b]} / {loguniform: [a, b]} / {choice: [...]} are sampled per image with a fixed seed
(the sampled value is saved per row in results.csv, e.g. column `exposure`).
"""

from __future__ import annotations

import itertools
import json
import platform
import subprocess
import time
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpr import data as D
from alpr import metrics as M
from alpr.degrade import DEGRADATIONS
from alpr.ocr import Recognizer, build_recognizer
from alpr.registry import get_method


# ------------------------------------------------------------------ conditions
def _fmt(v: Any) -> str:
    if isinstance(v, dict) and "uniform" in v:
        return f"U({v['uniform'][0]},{v['uniform'][1]})"
    if isinstance(v, dict) and "choice" in v:
        return "C(" + ",".join(map(str, v["choice"])) + ")"
    if isinstance(v, dict) and "loguniform" in v:
        return f"logU({v['loguniform'][0]},{v['loguniform'][1]})"
    return str(v)


def expand_conditions(steps: list[dict] | None) -> list[tuple[str, list[tuple[str, dict]]]]:
    """Expand list-valued params into a grid. Returns [(label, [(name, params), ...])]."""
    if not steps:
        return [("clean", [])]
    axes: list[tuple[int, str, list]] = []
    for i, step in enumerate(steps):
        if step["name"] not in DEGRADATIONS:
            raise KeyError(f"Unknown degradation '{step['name']}'. Available: {sorted(DEGRADATIONS)}")
        for k, v in (step.get("params") or {}).items():
            if isinstance(v, list):
                axes.append((i, k, v))
    out = []
    for combo in itertools.product(*[a[2] for a in axes]) if axes else [()]:
        concrete = [(s["name"], dict(s.get("params") or {})) for s in steps]
        for (i, k, _), value in zip(axes, combo):
            concrete[i][1][k] = value
        if axes:  # short label: only the swept parameters (the rest is in config_resolved.yaml)
            label = ",".join(f"{k}={_fmt(v)}" for (_, k, _), v in zip(axes, combo))
        else:
            label = " > ".join(f"{n}(" + ",".join(f"{k}={_fmt(v)}" for k, v in p.items()) + ")" for n, p in concrete)
        out.append((label, concrete))
    return out


def _sample_param(v: Any, rng: np.random.Generator) -> Any:
    if isinstance(v, dict) and "uniform" in v:
        return float(rng.uniform(*v["uniform"]))
    if isinstance(v, dict) and "choice" in v:
        return v["choice"][int(rng.integers(len(v["choice"])))]
    if isinstance(v, dict) and "loguniform" in v:
        lo, hi = v["loguniform"]
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return v


def apply_degradations(image, steps, rng, side):
    """Apply the steps; per-image sampled values go to side["sampled"] (and into results.csv)."""
    side["sampled"] = {}
    for name, params in steps:
        concrete = {k: _sample_param(v, rng) for k, v in params.items()}
        side["sampled"].update({k: concrete[k] for k, v in params.items() if isinstance(v, dict)})
        image = DEGRADATIONS[name](image, rng, side, **concrete)
    return image


# ------------------------------------------------------------------ methods
def normalize_methods(methods: dict, default_oracle: list[str]) -> dict[str, dict]:
    out = {}
    for name, spec in (methods or {"none": []}).items():
        if isinstance(spec, dict):
            out[name] = {"steps": spec.get("steps") or [], "oracle": spec.get("oracle", default_oracle)}
        else:
            out[name] = {"steps": spec or [], "oracle": default_oracle}
    return out


def apply_chain(image, steps, aux):
    t0 = time.perf_counter()
    for step in steps:
        image = get_method(step["name"])(image, aux, **(step.get("params") or {}))
    return image, (time.perf_counter() - t0) * 1000.0


def corner_error(pred, true) -> float:
    """Mean corner distance divided by the plate diagonal (Proposal Sec. 5.3)."""
    if pred is None or true is None:
        return np.nan
    pred, true = np.asarray(pred, np.float32), np.asarray(true, np.float32)
    diag = 0.5 * (np.linalg.norm(true[2] - true[0]) + np.linalg.norm(true[3] - true[1]))
    return float(np.linalg.norm(pred - true, axis=1).mean() / max(diag, 1e-6))


# ------------------------------------------------------------------ data
def load_dataset(cfg: dict) -> pd.DataFrame:
    """The manifest rows an experiment uses (dataset.manifest/split/sources/artifacts/limit)."""
    ds = cfg.get("dataset") or {}
    root = D.data_root(cfg)
    seed = int(cfg.get("seed", 253))
    manifests = ds["manifest"] if isinstance(ds["manifest"], list) else [ds["manifest"]]
    frames = []
    for m in manifests:
        m = Path(m) if Path(m).is_absolute() else root / m
        if not m.exists():
            print(f"[warn] manifest not found, skipped: {m}")
            continue
        frames.append(D.load_manifest(m, ds.get("split"), ds.get("sources"), artifacts=ds.get("artifacts")))
    if not frames:
        raise FileNotFoundError(f"No manifest found among {manifests} under {root}. "
                                "Run `python scripts/setup.py check` to see what is prepared.")
    df = pd.concat(frames, ignore_index=True)
    if ds.get("limit"):  # random but fixed subset, so a quick run still mixes the datasets
        df = df.sample(min(int(ds["limit"]), len(df)), random_state=seed).sort_index()
    return df


def ocr_view(image: np.ndarray, corners, margin) -> np.ndarray:
    """What the OCR reads: the plate box + `margin` x plate size per side, when the
    plate corners are known and the method kept the image geometry. Crops are stored
    with wide margins (context for the methods); this keeps the plate the same size
    in the 128x64 OCR input for every dataset."""
    if margin is None or corners is None:
        return image
    c = np.asarray(corners, np.float32)
    (x0, y0), (x1, y1) = c.min(0), c.max(0)
    mx, my = (x1 - x0) * float(margin), (y1 - y0) * float(margin)
    H, W = image.shape[:2]
    a, b = int(max(0, x0 - mx)), int(max(0, y0 - my))
    e, f = int(min(W, np.ceil(x1 + mx))), int(min(H, np.ceil(y1 + my)))
    return image[b:f, a:e] if e - a >= 8 and f - b >= 4 else image


# ------------------------------------------------------------------ main loop
def run_experiment(cfg: dict, recognizer: Recognizer | None = None, samples=None, progress: bool = True) -> pd.DataFrame:
    seed = int(cfg.get("seed", 253))
    keep = (cfg.get("text") or {}).get("keep", r"[A-Z0-9]")
    conditions = expand_conditions(cfg.get("degradation"))
    methods = normalize_methods(cfg.get("methods"), list(cfg.get("oracle") or []))
    for spec in methods.values():  # fail fast on typos
        for step in spec["steps"]:
            get_method(step["name"])
    recognizer = recognizer or build_recognizer(cfg.get("ocr") or {})

    if samples is None:
        df = load_dataset(cfg)
        samples = D.iter_samples(df, D.data_root(cfg))
        total = len(df)
    else:
        samples = list(samples)
        total = len(samples)

    iterator = samples
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(samples, total=total, desc=cfg.get("experiment", "run"))
        except ImportError:
            pass

    rows = []
    for s in iterator:
        for ci, (label, steps) in enumerate(conditions):
            rng = np.random.default_rng([seed, zlib.crc32(s.image_id.encode()), ci])
            side: dict = {"corners": None if s.corners is None else s.corners.copy()}
            degraded = apply_degradations(s.image, steps, rng, side)
            outputs, times, extras = [], [], []
            for mname, spec in methods.items():
                aux = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in side.items() if k in spec["oracle"]}
                aux["source"] = s.source  # metadata every method may use (e.g. plate aspect ratio)
                out, ms = apply_chain(degraded, spec["steps"], aux)
                outputs.append(out)
                times.append(ms)
                extras.append({"corner_err": corner_error(aux.get("pred_corners"), side.get("corners")),
                               "failed": bool(aux.get("failed", False)),
                               **side.get("sampled", {}),
                               # what an adaptive method measured / decided, e.g. aux_gamma_used
                               **{f"aux_{k}": v for k, v in aux.items()
                                  if k not in ("source", "failed") and isinstance(v, (bool, int, float, np.number))}})
            margin = cfg.get("ocr_crop_margin", 0.25)
            views = [ocr_view(o, side.get("corners"), margin) if o.shape == degraded.shape else o for o in outputs]
            preds = recognizer.predict(views)
            for (mname, _), out, ms, (raw, probs), extra in zip(methods.items(), outputs, times, preds, extras):
                pred, gt = M.visible_pair(raw, s.plate_text, keep)
                row = {
                    "experiment": cfg.get("experiment", "run"),
                    "condition": label,
                    "method": mname,
                    "image_id": s.image_id,
                    "plate_id": s.plate_id,
                    "source": s.source,
                    "split": s.split,
                    "artifact": s.artifact,
                    "gt": gt,
                    "pred": pred,
                    "exact": M.exact_match(pred, gt),
                    "cer": M.cer(pred, gt),
                    "runtime_ms": ms,
                    "conf_mean": float(np.mean(probs)),  # OCR confidence (slots incl. padding)
                    "conf_min": float(np.min(probs)),
                    **extra,
                    "psnr": np.nan,
                    "ssim": np.nan,
                }
                if steps and not side.get("geometric") and out.shape == s.image.shape:  # pixel-aligned only
                    row["psnr"] = M.psnr(s.image, out)
                    row["ssim"] = M.ssim(s.image, out)
                rows.append(row)
    return add_selection(pd.DataFrame(rows), cfg.get("select"))


def add_selection(df: pd.DataFrame, select: dict | None) -> pd.DataFrame:
    """Rows for confidence-based selection: for each image and condition, a selector keeps
    the prediction of the candidate method whose OCR confidence (`score`: mean or min of the
    per-slot probabilities) is highest; ties go to the earlier candidate. It never sees the
    true text. runtime_ms = all candidates together (they all have to run); `selected` says
    which candidate won."""
    if not select or df.empty or "conf_mean" not in df:
        return df
    new = []
    for name, spec in select.items():
        cands = [m for m in (spec.get("from") or list(dict.fromkeys(df["method"]))) if m in set(df["method"])]
        col = f"conf_{spec.get('score', 'mean')}"
        sub = df[df["method"].isin(cands)].assign(_rank=lambda d: d["method"].map(cands.index))
        sub = sub.sort_values([col, "_rank"], ascending=[False, True], kind="stable")
        best = sub.drop_duplicates(["condition", "image_id"]).copy()
        best["runtime_ms"] = best.set_index(["condition", "image_id"]).index.map(
            sub.groupby(["condition", "image_id"])["runtime_ms"].sum())
        best["selected"], best["method"] = best["method"], name
        new.append(best.drop(columns="_rank"))
    return pd.concat([df, *new], ignore_index=True)


# ------------------------------------------------------------------ saving
def git_info() -> dict:
    def _git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=D.repo_root(), stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return ""

    return {"commit": _git("rev-parse", "--short", "HEAD") or "nogit", "dirty": bool(_git("status", "--porcelain"))}


def new_run_dir(cfg: dict, results_dir: str | Path | None = None) -> Path:
    """results/<experiment>_<timestamp>_<commit>[-dirty] (one level, no nesting)"""
    git = git_info()
    root = Path(results_dir or cfg.get("results_dir", "results"))
    root = root if root.is_absolute() else D.repo_root() / root
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return root / f"{cfg.get('experiment', 'run')}_{stamp}_{git['commit']}{'-dirty' if git['dirty'] else ''}"


def save_results(df: pd.DataFrame, cfg: dict, results_dir: str | Path | None = None, out: Path | None = None) -> Path:
    import cv2
    import yaml

    git = git_info()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(out) if out else new_run_dir(cfg, results_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results.csv", index=False)
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    env = {
        "git": git,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "timestamp": stamp,
    }
    (out / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    return out
