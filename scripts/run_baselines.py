"""
Stage 2: run the 3 baselines through the scoring harness.

Run (after Stage 1):  python scripts/run_baselines.py
Reads outputs/clean.parquet and outputs/series_summary.csv from Stage 1.
Writes outputs/baseline_predictions.csv and outputs/baseline_results.csv
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.data import build_tasks
from effectcast.baselines import ALL_BASELINES
from effectcast.evaluate import run_backtest, naive_b0_ranges, summarize, bootstrap_ci

OUT = Path("outputs")


def main():
    clean = pd.read_parquet(OUT / "clean.parquet")
    keep = pd.read_csv(OUT / "series_summary.csv")
    tasks = build_tasks(clean, keep)
    print(f"Tasks: {len(tasks)} series from {len({t.experiment_id for t in tasks})} experiments\n")

    preds = pd.concat([run_backtest(m, tasks) for m in ALL_BASELINES] + [naive_b0_ranges(tasks)])
    preds.to_csv(OUT / "baseline_predictions.csv", index=False)

    for label, df in [("ALL series", preds),
                      ("DRIFT series only (|drift z| > 2)", preds[preds.drift_z.abs() > 2])]:
        res = summarize(df)
        ci = bootstrap_ci(df, "abs_err_pct")
        res["MAE 95% CI"] = [f"{ci[m][0]:.3f} to {ci[m][1]:.3f}" for m in res.index]
        print(f"=== {label}: {df.groupby('method').size().iloc[0]} series ===")
        print(res.round(3).to_string(), "\n")
        if label.startswith("ALL"):
            res.to_csv(OUT / "baseline_results.csv")


if __name__ == "__main__":
    main()
