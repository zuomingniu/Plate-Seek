"""Run one experiment config end to end and save results.

    python scripts/run_experiment.py --config configs/lowlight.yaml
    python scripts/run_experiment.py --config configs/motion.yaml --limit 50     # quick check
    python scripts/run_experiment.py --config configs/geometry.yaml --split test # FINAL run only
    python scripts/run_experiment.py --config configs/sanity.yaml --manifest manifests/uc3m_crops.csv
    python scripts/run_experiment.py --config configs/lowlight.yaml --set methods.clahe.0.params.clip_limit=3

Results go to results/<experiment>/<timestamp>_<git-commit>/ (results.csv,
summary.csv, tests_vs_none.csv, config_resolved.yaml, env.json). Commit only summary tables you
cite in the report, never raw images.
"""

import argparse

import yaml

from alpr.config import load_config
from alpr.pipeline import run_experiment, save_results
from alpr.stats import compare_to_baseline
from alpr.summary import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", help="override dataset.split (val while tuning; test only for the locked final run)")
    ap.add_argument("--limit", type=int, help="use only the first N images")
    ap.add_argument("--manifest", nargs="+", help="override dataset.manifest (paths relative to data root)")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="override any config value, dotted path, list index allowed; value parsed as YAML")
    ap.add_argument("--out", help="results directory (default: results/)")
    args = ap.parse_args()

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

    df = run_experiment(cfg)
    out = save_results(df, cfg, args.out)
    table = summarize(df)
    table.to_csv(out / "summary.csv", index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if "none" in set(df["method"]) and df["method"].nunique() > 1:
        compare_to_baseline(df, "none").to_csv(out / "tests_vs_none.csv", index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
