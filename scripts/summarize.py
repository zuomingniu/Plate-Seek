"""Re-summarise results and run paired tests against the baseline.

    python scripts/summarize.py results/lowlight_synthetic/<run>/results.csv
    python scripts/summarize.py results/*/*/results.csv --by condition method source
    python scripts/summarize.py <run>/results.csv --baseline none --tests

--tests adds McNemar (exact match) and Wilcoxon (CER) p-values for every
method vs the baseline, per condition.
"""

import argparse

import pandas as pd

from alpr.stats import compare_to_baseline
from alpr.summary import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--by", nargs="+", default=["condition", "method"])
    ap.add_argument("--baseline", default="none")
    ap.add_argument("--tests", action="store_true", help="paired tests vs the baseline")
    ap.add_argument("--out", help="write the table(s) to this CSV prefix")
    args = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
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
