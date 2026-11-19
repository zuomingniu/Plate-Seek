"""Run one experiment config end to end and save results.

    python scripts/run_experiment.py --config configs/lowlight.yaml
    python scripts/run_experiment.py --config configs/lowlight.yaml --limit 30   # quick check, random 30 plates
    python scripts/run_experiment.py --config configs/lowlight.yaml --split test # FINAL run only
    python scripts/run_experiment.py --config configs/lowlight.yaml --set methods.clahe.0.params.clip_limit=3
    python scripts/run_experiment.py --config configs/sanity.yaml --manifest manifests/openalpr_crops.csv --set dataset.artifacts=null

Long runs in pieces (stop any time, run the same command again to continue):
    python scripts/run_experiment.py --config configs/lowlight.yaml --run-dir results/lowlight_val --time-limit 600
Each call processes images until the time limit, appends their rows to
<run-dir>/results.part.csv and skips images already done; the call that finishes the
last image writes results.csv and the summary tables. The first call stores the
resolved config in <run-dir>; later calls reuse it (their --config/--set are ignored).

Results go to results/<experiment>_<timestamp>_<git-commit>/ (or --run-dir): results.csv,
summary.csv, summary_by_*.csv, decisions.csv, tests_vs_none.csv, config_resolved.yaml, env.json.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from alpr import data as D
from alpr.config import load_config
from alpr.ocr import build_recognizer
from alpr.pipeline import load_dataset, run_experiment, save_results
from alpr.summary import report


def build_config(args) -> dict:
    cfg = load_config(args.config)
    cfg.setdefault("dataset", {})
    if args.split:
        cfg["dataset"]["split"] = args.split
    if args.limit:
        cfg["dataset"]["limit"] = args.limit
    if args.manifest:
        cfg["dataset"]["manifest"] = args.manifest
    for item in args.set:
        key, value = item.split("=", 1)
        *path, last = key.split(".")
        node = cfg
        for k in path:
            node = node[int(k)] if isinstance(node, list) else node.setdefault(k, {})
        if isinstance(node, list):
            node[int(last)] = yaml.safe_load(value)
        else:
            node[last] = yaml.safe_load(value)
    return cfg


def run_in_pieces(cfg: dict, out: Path, time_limit: float, chunk: int) -> None:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    stored = out / "config_resolved.yaml"
    if stored.exists():
        cfg = yaml.safe_load(stored.read_text(encoding="utf-8"))
        print(f"continuing {out} (config from {stored.name})")
    else:
        stored.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    part = out / "results.part.csv"
    done = set(pd.read_csv(part, usecols=["image_id"], dtype=str)["image_id"]) if part.exists() else set()
    df = load_dataset(cfg)
    todo = df[~df["image_id"].isin(done)]
    print(f"{len(df) - len(todo)}/{len(df)} images done before this call")
    recognizer = build_recognizer(cfg.get("ocr") or {})
    for start in range(0, len(todo), chunk):
        if time.time() - t0 > time_limit:
            break
        piece = todo.iloc[start:start + chunk]
        rows = run_experiment(cfg, recognizer, samples=D.iter_samples(piece, D.data_root(cfg)), progress=False)
        rows.to_csv(part, mode="a", header=not part.exists(), index=False)
        print(f"  {len(df) - len(todo) + start + len(piece)}/{len(df)}  ({time.time() - t0:.0f} s)", flush=True)
    res = pd.read_csv(part, dtype={"image_id": str, "plate_id": str, "gt": str, "pred": str}, keep_default_na=False,
                      na_values=[""])
    if res["image_id"].nunique() < len(df):
        print(f"not finished: {res['image_id'].nunique()}/{len(df)} images. Run the same command again.")
        return
    res["gt"], res["pred"] = res["gt"].fillna(""), res["pred"].fillna("")
    save_results(res, cfg, out=out)
    report(res, cfg, out)
    part.unlink()  # results.csv now holds everything
    print(f"\nFinished. Saved to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", help="override dataset.split (val while tuning; test only for the locked final run)")
    ap.add_argument("--limit", type=int, help="use only N images (random, fixed subset)")
    ap.add_argument("--manifest", nargs="+", help="override dataset.manifest (paths relative to data root)")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="override any config value, dotted path, list index allowed; value parsed as YAML")
    ap.add_argument("--out", help="results directory (default: results/)")
    ap.add_argument("--run-dir", help="resumable run: results go to this directory, see above")
    ap.add_argument("--time-limit", type=float, default=float("inf"), help="seconds per call (with --run-dir)")
    ap.add_argument("--chunk", type=int, default=8, help="images per saved piece (with --run-dir)")
    args = ap.parse_args()

    cfg = build_config(args)
    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_in_pieces(cfg, run_dir if run_dir.is_absolute() else D.repo_root() / run_dir, args.time_limit, args.chunk)
        return
    df = run_experiment(cfg)
    out = save_results(df, cfg, args.out)
    report(df, cfg, out)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
