"""Re-summarise results and run paired tests against the baseline.

    python scripts/summarize.py results/<run>/results.csv
    python scripts/summarize.py results/*/results.csv --by condition method source
    python scripts/summarize.py <run>/results.csv --baseline none --tests

--tests adds McNemar (exact match) and Wilcoxon (CER) p-values for every
method vs the baseline, per condition.
--select configs/lowlight_v2.yaml recomputes that config's confidence selectors from the
candidates' rows (old selector rows are dropped), so a new selector needs no re-run.
"""

import argparse

import pandas as pd

from alpr.config import load_config
from alpr.pipeline import add_selection
from alpr.stats import compare_to_baseline
from alpr.summary import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--by", nargs="+", default=["condition", "method"])
    ap.add_argument("--baseline", default="none")
    ap.add_argument("--tests", action="store_true", help="paired tests vs the baseline")
    ap.add_argument("--out", help="write the table(s) to this CSV prefix")
    ap.add_argument("--select", metavar="CONFIG", help="recompute the `select:` rows of this config")
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p, dtype={"gt": str, "pred": str}, keep_default_na=False, na_values=[""])
                    for p in args.csv], ignore_index=True)
    if args.select:
        sel = load_config(args.select).get("select") or {}
        if "selected" in df:
            df = df[df["selected"].isna()].drop(columns="selected")
        df = add_selection(df.drop(columns=[c for c in df if c.startswith("Unnamed")]), sel)
    fmt = lambda x: f"{x:.4f}"  # noqa: E731
    table = summarize(df, by=tuple(args.by))
    print(table.to_string(index=False, float_format=fmt))
    if args.out:
        table.to_csv(f"{args.out}_summary.csv", index=False)
    if args.tests:
        tests = compare_to_baseline(df, args.baseline)
        print("\nPaired tests vs", args.baseline)
        print(tests.to_string(index=False, float_format=fmt))
        if args.out:
            tests.to_csv(f"{args.out}_tests.csv", index=False)


if __name__ == "__main__":
    main()
