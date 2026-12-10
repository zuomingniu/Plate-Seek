"""Pick the geometry.contour parameters from validation runs of configs/tune_geometry.yaml.

    python scripts/perspective/pick_contour_params.py results/tune_contour_real results/tune_contour_synth
    python scripts/perspective/pick_contour_params.py results/tune_contour_real results/tune_contour_synth --write

Rule (fixed before the runs): highest exact accuracy averaged over the runs (each run pooled over
its conditions), then lowest mean CER, then lowest failure rate, then the order in the config.
Only validation runs are accepted. --write puts the chosen parameters into the `contour:` line
(marked LOCKED-BY-PICK) of configs/real_geometry.yaml and configs/geometry.yaml, and saves
results/contour_choice.json.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
TARGETS = [ROOT / "configs/real_geometry.yaml", ROOT / "configs/geometry.yaml"]
MARK = "# LOCKED-BY-PICK"


def load_run(run: Path) -> tuple[pd.DataFrame, dict]:
    results = pd.read_csv(run / "results.csv", dtype={"image_id": str}, keep_default_na=False, na_values=[""])
    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text(encoding="utf-8"))
    splits = set(results["split"].astype(str))
    if splits - {"val"}:
        raise SystemExit(f"{run}: only validation runs may be used for the pick, found splits {sorted(splits)}")
    return results, cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run directories of configs/tune_geometry.yaml")
    ap.add_argument("--write", action="store_true", help="write the pick into the experiment configs")
    ap.add_argument("--out", type=Path, default=ROOT / "results/contour_choice.json")
    args = ap.parse_args()

    tables, methods = [], None
    for run in args.runs:
        results, cfg = load_run(run)
        names = [m for m in cfg["methods"] if m.startswith("contour")]
        methods = methods or {m: cfg["methods"][m] for m in names}
        sub = results[results["method"].isin(names + ["none"])]
        t = sub.groupby("method").agg(exact=("exact", "mean"), cer=("cer", "mean"), fail=("failed", "mean"),
                                      corner_err=("corner_err", "mean"), n=("exact", "size"))
        t["run"] = run.name
        tables.append(t.reset_index())
    table = pd.concat(tables)
    mean = table.groupby("method")[["exact", "cer", "fail", "corner_err"]].mean()
    order = {m: i for i, m in enumerate(methods)}
    cands = mean.loc[[m for m in methods if m in mean.index]].copy()
    cands["order"] = cands.index.map(order)
    best = cands.sort_values(["exact", "cer", "fail", "order"], ascending=[False, True, True, True]).index[0]
    params = methods[best][0]["params"]

    print(table.pivot_table(index="method", columns="run", values="exact").to_string(float_format="{:.4f}".format))
    print("\nmean over runs:")
    print(mean.to_string(float_format="{:.4f}".format))
    print(f"\nchosen: {best}  params={params}")

    choice = {"method": best, "params": params, "rule": "max mean exact, then min CER, then min failure rate",
              "runs": [str(r) for r in args.runs], "mean": mean.loc[best].to_dict(),
              "baseline_mean": mean.loc["none"].to_dict() if "none" in mean.index else None}
    if not args.write:
        print("\n(dry run; add --write to lock it into the configs)")
        return
    line = "  contour: [{name: geometry.contour, params: " + yaml.safe_dump(params, default_flow_style=True).strip() + "}]"
    for path in TARGETS:
        text = path.read_text(encoding="utf-8")
        new, count = re.subn(r"^  contour: \[.*" + re.escape(MARK) + r".*$", line + "   " + MARK, text, flags=re.M)
        if count != 1:
            raise SystemExit(f"{path}: expected one line marked {MARK}")
        path.write_text(new, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(choice, indent=2, default=float), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
