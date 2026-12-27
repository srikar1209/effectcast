"""
Stage 6: SRM sensitivity analysis. Do the conclusions change with a less strict cleaning rule?

STRICT (main results): drop all 12 test-variants flagged by SRM (p < 0.001).
LENIENT: keep the probable planned split (eeefa3, ratio 2.0) and the tiny gaps (< 0.5%):
         26bd38, a68bf4, 834947, 530a76. The other 7 stay dropped (gaps of 3% to 97%).

This script builds the lenient data in ./lenient/outputs, fits shopper numbers and shape curves
for any experiment that is new, then you rerun Stage 2 and Stage 5 from inside ./lenient.
(All model settings stay frozen.)

Run:  python scripts/check_srm_sensitivity.py
"""

import math
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from explore_asos_data import load, add_effects, summarize_series, MIN_EARLY_POINTS, KEYS
from calibrate_abm import early_shoppers, curves_for, to_z

KEEP_LENIENT = {("eeefa3", 3), ("26bd38", 1), ("a68bf4", 1), ("834947", 1), ("530a76", 1)}
OUT = ROOT / "outputs"
LOUT = ROOT / "lenient" / "outputs"


def main():
    LOUT.mkdir(parents=True, exist_ok=True)
    srm = pd.read_csv(OUT / "srm_check.csv")
    flagged = {(e, v) for e, v, f in zip(srm.experiment_id, srm.variant_id, srm.srm_flag) if f}
    drop = flagged - KEEP_LENIENT
    print(f"Strict drops {len(flagged)} test-variants; lenient drops {len(drop)}")

    df = add_effects(load(ROOT / "data" / "asos.parquet"))
    df = df[[(e, v) not in drop for e, v in zip(df.experiment_id, df.variant_id)]]
    df = df[(df.count_c > 0) & (df.count_t > 0) & df.se.notna() & (df.se > 0) & (df.mean_c != 0)]
    summary = summarize_series(df)
    summary = summary[summary.n_early >= MIN_EARLY_POINTS]
    df.to_parquet(LOUT / "clean.parquet")
    summary.to_csv(LOUT / "series_summary.csv", index=False)
    strict = pd.read_csv(OUT / "series_summary.csv")
    print(f"Series: strict {len(strict)}, lenient {len(summary)} "
          f"(metric 1: {int((strict.metric_id == 1).sum())} -> {int((summary.metric_id == 1).sum())})")

    # shopper numbers and shape curves: reuse, and fit only for experiments that are new
    shutil.copy(OUT / "shopper_params.csv", LOUT / "shopper_params.csv")
    early = pd.read_csv(OUT / "shopper_params_early.csv")
    curves = np.load(OUT / "shape_curves.npz", allow_pickle=True)["curves"].item()
    full = pd.read_csv(OUT / "shopper_params.csv").set_index("experiment_id")
    Z = {e: to_z(full.loc[e]) for e in full.index}
    ctrl = (df[(df.metric_id == 1) & df.experiment_id.isin(set(summary.experiment_id))]
            .groupby(["experiment_id", "time_since_start"])[["count_c", "mean_c"]].first().reset_index())
    new = sorted(set(ctrl.experiment_id) - set(curves))
    print(f"New experiments needing shopper fits and shape curves: {new}")
    if new:
        others = np.array(list(Z.values()))
        typical = np.median(others, axis=0)
        spread = np.maximum(1.4826 * np.median(np.abs(others - typical), axis=0), 0.1)
        jobs = [(e, g.time_since_start.to_numpy(), g.count_c.to_numpy(), g.mean_c.to_numpy())
                for e, g in ctrl.groupby("experiment_id") if e in new]
        with Pool() as pool:
            fitted = pd.DataFrame(pool.map(early_shoppers, [(j, typical, spread) for j in jobs]))
            shop = fitted.set_index("experiment_id").to_dict("index")
            for e, gL, gB in pool.map(curves_for, [(j[0], j[1], shop[j[0]]) for j in jobs]):
                curves[e] = (gL, gB)
        early = pd.concat([early, fitted], ignore_index=True)
    early.to_csv(LOUT / "shopper_params_early.csv", index=False)
    np.savez(LOUT / "shape_curves.npz", curves=np.array(curves, dtype=object))
    print("Lenient data ready in", LOUT)


if __name__ == "__main__":
    main()
