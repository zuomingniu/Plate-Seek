"""Pick the parameters of each low-light method family from tuning runs on the train split.

    python scripts/pick_lowlight_params.py results/tune_night results/tune_day results/tune_synth

Each argument is a finished run directory of configs/tune_lowlight.yaml. Method names are
<family>_<setting> (e.g. nac_c3_k1). The score of a setting is the mean of its plate accuracy
over the runs (each run = one kind of data, weighted equally); ties go to the earlier setting.
"""

import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    runs = [Path(p) for p in sys.argv[1:]]
    acc = {}
    for r in runs:
        df = pd.read_csv(r / "results.csv", usecols=["method", "exact"])
        acc[r.name] = df.groupby("method", sort=False)["exact"].mean()
    t = pd.DataFrame(acc)
    t["score"] = t.mean(axis=1)
    t["family"] = [m.split("_")[0] for m in t.index]
    print((t.drop(columns="family") * 100).round(1).to_string())
    print("\nchosen:")
    for fam, g in t.groupby("family", sort=False):
        best = g["score"].idxmax()
        print(f"  {fam:<8} {best:<16} score {100 * g.loc[best, 'score']:.1f}")
    out = runs[0].parent / "tune_lowlight_choice.csv"
    t.to_csv(out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
