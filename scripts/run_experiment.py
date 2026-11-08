"""Run one experiment config end to end and save results.

    python scripts/run_experiment.py --config configs/lowlight.yaml
    python scripts/run_experiment.py --config configs/motion.yaml --limit 50     # quick check
    python scripts/run_experiment.py --config configs/geometry.yaml --split test # FINAL run only
    python scripts/run_experiment.py --config configs/sanity.yaml --manifest manifests/uc3m_crops.csv
    python scripts/run_experiment.py --config configs/lowlight.yaml --set methods.clahe.0.params.clip_limit=3

Results go to results/<experiment>/<timestamp>_<git-commit>/ (results.csv,
summary.csv, summary_by_*.csv, decisions.csv, tests_vs_none.csv, config_resolved.yaml, env.json). Commit only summary tables you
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
    show = ["condition", "method", "n", "exact_acc", "acc_ci_lo", "acc_ci_hi", "cer", "runtime_ms", "psnr", "ssim"]
    fmt = lambda x: f"{x:.4f}"  # noqa: E731
    print(table[[c for c in show if c in table]].to_string(index=False, float_format=fmt))
    # breakdowns: per dataset / per image type / per sampled degradation level (choice params)
    sampled = [k for step in (cfg.get("degradation") or []) for k, v in (step.get("params") or {}).items()
               if isinstance(v, dict) and "choice" in v]
    for col in ["source", "artifact", *sampled]:
        if col in df and df[col].nunique() > 1:
            t = summarize(df, by=(col, "condition", "method"), n_boot=200)
            t.to_csv(out / f"summary_by_{col}.csv", index=False)
            print(f"\nexact_acc by {col}:")
            print(t.pivot_table(index=["condition", "method"], columns=col, values="exact_acc", sort=False)
                  .to_string(float_format=fmt))
    # what adaptive methods decided (share of images where each step was used)
    flags = [c for c in df if c.startswith("aux_") and df[c].dropna().isin([True, False]).all() and df[c].notna().any()]
    if flags:
        by = [c for c in ["condition", *sampled, "artifact"] if c in df and (c == "condition" or df[c].nunique() > 1)]
        sub = df.dropna(subset=flags, how="all")
        used = sub.assign(**{c: sub[c].astype(float) for c in flags}).groupby(["method", *by], sort=False)[flags].mean()
        used.columns = [c[4:] for c in used.columns]
        used.to_csv(out / "decisions.csv")
        print("\nadaptive decisions (share of images):")
        print(used.to_string(float_format=lambda x: f"{x:.2f}"))
    if "none" in set(df["method"]) and df["method"].nunique() > 1:
        compare_to_baseline(df, "none").to_csv(out / "tests_vs_none.csv", index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
