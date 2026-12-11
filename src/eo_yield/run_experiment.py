"""Run all models x validation schemes on a feature table and write results.

    python -m eo_yield.run_experiment --demo                       # synthetic data, no downloads
    python -m eo_yield.run_experiment --table data/wheat_table.csv  # real data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .synthetic import make_table
from .validate import evaluate

SCHEMES = ["hindcast", "loyo", "loro", "loryo", "transfer"]


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--table", type=Path)
    g.add_argument("--demo", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()

    df = make_table() if a.demo else pd.read_csv(a.table)
    if "country" not in df:
        df["country"] = df["region"].str[:2]
    res = evaluate(df, SCHEMES, n_boot=a.n_boot)

    a.out.mkdir(parents=True, exist_ok=True)
    res.predictions.to_csv(a.out / "predictions.csv", index=False)
    res.summary.to_csv(a.out / "summary.csv", index=False)
    cols = ["scheme", "pair", "model", "rmse", "rmse_ci_low", "rmse_ci_high", "rrmse_pct", "r2", "skill_vs_trend"]
    with pd.option_context("display.width", 140, "display.precision", 3, "display.max_rows", 200):
        print(res.summary[cols].to_string(index=False))
    print(f"\nWrote {a.out/'summary.csv'} and {a.out/'predictions.csv'}")


if __name__ == "__main__":
    main()
