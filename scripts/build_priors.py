"""
Save what the ABM learned from all real ASOS tests, so the tool can forecast NEW tests
without the ASOS data:

  - typical shopper behavior (and its spread) from the 67 control groups
  - prior sizes for lift and boost (empirical Bayes over all 79 metric-1 series)
  - range scale (conformal factor) from the Stage 5 backtest errors

Writes effectcast/priors.json (shipped inside the package).
Run after backtest_abm_on_asos.py:  python scripts/build_priors.py
"""

import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from effectcast.calibrate import log_marginal
from effectcast.fit_shoppers import to_z
from calibrate_abm import TAU_LIFT, TAU_BOOST, STRENGTH

OUT = Path("outputs")


def main():
    full = pd.read_csv(OUT / "shopper_params.csv")
    Z = np.array([to_z(r) for r in full.drop(columns="experiment_id").to_dict("records")])
    typical = np.median(Z, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(Z - typical), axis=0), 0.1)

    # prior sizes: best over ALL real metric-1 series (same grid and rule as Stage 5)
    clean = pd.read_parquet(OUT / "clean.parquet")
    keep = pd.read_csv(OUT / "series_summary.csv")
    keep = keep[keep.metric_id == 1]
    curves = np.load(OUT / "shape_curves.npz", allow_pickle=True)["curves"].item()
    ctrl_t = (clean[clean.metric_id == 1].groupby(["experiment_id", "time_since_start"]).size()
              .reset_index().groupby("experiment_id").time_since_start.apply(np.array).to_dict())
    grid = [(a, b) for a in TAU_LIFT for b in TAU_BOOST]
    total = np.zeros(len(grid))
    for _, k in keep.iterrows():
        s = clean[(clean.experiment_id == k.experiment_id) & (clean.variant_id == k.variant_id)
                  & (clean.metric_id == 1)].sort_values("time_since_start")
        idx = np.searchsorted(ctrl_t[k.experiment_id], s.time_since_start.to_numpy())
        gL, gB = curves[k.experiment_id]
        y, se = s.rel_effect.to_numpy(), s.rel_se.to_numpy()
        total += [log_marginal(y, se, gL[idx], gB[:, idx], a, b) for a, b in grid]
    tau_lift, tau_boost = grid[int(np.argmax(total))]

    # range scale: errors of the frozen ABM in the real backtest, in units of its own Bayesian sd
    p = pd.read_csv(OUT / "asos_backtest_predictions.csv")
    a = p[p.method == "ABM (frozen)"]
    sd_raw = (a.width_pct / 200) / a.conformal_q            # undo the per-test conformal scale
    zabs = (a["final"] - a.pred).abs() / sd_raw
    q = float(np.quantile(zabs, 0.80))

    priors = dict(
        built=str(date.today()), source="ASOS Digital Experiments Dataset (Liu et al. 2021), metric 1",
        n_control_groups=int(len(full)), n_series=int(len(keep)),
        shopper_typical_z=[float(x) for x in typical], shopper_spread_z=[float(x) for x in spread],
        shopper_pull_strength=STRENGTH,
        # every past control group's fitted population: the synthetic-population library for pre-launch plans
        shopper_library_z=[[round(float(x), 6) for x in z] for z in Z],
        tau_lift=tau_lift, tau_boost=tau_boost,
        range_scale_80=q, early_rule="model sees all data given; forecasts the planned end of the test")
    path = ROOT / "effectcast" / "priors.json"
    path.write_text(json.dumps(priors, indent=2))
    print(json.dumps(priors, indent=2))


if __name__ == "__main__":
    main()
