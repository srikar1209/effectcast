"""
Stage 6: what-if demo. Can the calibrated ABM answer questions that were never tested?

We use fake tests from family A (novelty, made by the ABM with KNOWN true numbers),
so every what-if answer can be checked against the truth.

From the first 25% of each test, the ABM forecasts:
  Q1 "What will the effect be if we run twice as long?"   (effect at 2x the test length)
  Q2 "What is the lasting effect once the excitement is gone?"
     (the effect path with the same lift but NO novelty boost, at the end of the test)

Truth comes from re-running the ABM with the TRUE numbers and the TRUE shopper behavior.
The ABM forecast uses only shopper numbers fitted on early control data (so it is not cheating).

Baselines a company could use without an ABM:
  B0: "the effect stays as it is now" (last early value)
  B2: the cross-experiment rule (final = alpha + beta * early), learned on the other fake tests

Run:  python scripts/what_if_demo.py
"""

import math
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from effectcast.abm import simulate_test
from effectcast.calibrate import shape_curves, fit_forecast, log_marginal
from calibrate_abm import TAU_LIFT, TAU_BOOST

OUT = Path("outputs")


def one(args):
    f, true_shop, early_shop = args
    t = f["t"]
    dt = np.median(np.diff(t))
    t2 = np.concatenate([t, np.arange(t[-1] + dt, 2 * t[-1] + dt / 2, dt)])   # twice as long
    lift, boost, fade = f["true_numbers"]
    truth_2x = simulate_test(t2, true_shop, lift, boost, fade)[3][-1]
    truth_lasting = simulate_test(t, true_shop, lift, 0.0, fade)[3][-1]
    gL2, gB2 = shape_curves(t2, early_shop)                  # ABM's own shapes (early shopper fit)
    return dict(id=f["id"], truth_2x=truth_2x, truth_lasting=truth_lasting, gL2=gL2, gB2=gB2, n_t=len(t))


def main():
    truth = pd.read_csv(OUT / "fake_truth.csv")
    truth = truth[truth.family == "A"].set_index("experiment_id")
    fake = pd.read_parquet(OUT / "fake_tests.parquet")
    full = pd.read_csv(OUT / "shopper_params.csv").set_index("experiment_id")
    early = pd.read_csv(OUT / "shopper_params_early.csv").set_index("experiment_id")

    F = []
    for fid, row in truth.iterrows():
        s = fake[fake.experiment_id == fid].sort_values("time_since_start")
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+", row.description)]
        F.append(dict(id=fid, base=row.based_on, t=s.time_since_start.to_numpy(),
                      y=(s.mean_t / s.mean_c - 1).to_numpy(),
                      se=(np.sqrt(s.variance_t / s.count_t + s.variance_c / s.count_c) / s.mean_c).to_numpy(),
                      true_numbers=nums, true_final=row.true_final_effect))
    jobs = [(f, full.loc[f["base"]].to_dict(), early.loc[f["base"]].to_dict()) for f in F]
    print(f"Simulating truth and ABM shapes for {len(F)} novelty tests...")
    with Pool() as pool:
        res = {r["id"]: r for r in pool.map(one, jobs)}

    # prior sizes: empirical Bayes over the OTHER tests (same frozen rule)
    grid = [(a, b) for a in TAU_LIFT for b in TAU_BOOST]
    LL = np.array([[log_marginal(f["y"], f["se"], res[f["id"]]["gL2"][:len(f["t"])],
                                 res[f["id"]]["gB2"][:, :len(f["t"])], a, b) for a, b in grid] for f in F])

    # B2 rule learned across the fake tests (leave one out): final = alpha + beta * early
    k_of = {f["id"]: max(4, math.ceil(0.25 * len(f["y"]))) for f in F}
    early_obs = np.array([f["y"][k_of[f["id"]] - 1] for f in F])
    finals = np.array([f["true_final"] for f in F])

    rows = []
    for i, f in enumerate(F):
        r, k, n = res[f["id"]], k_of[f["id"]], len(f["t"])
        a, b = grid[int(np.argmax(LL.sum(0) - LL[i]))]
        gL, gB = r["gL2"], r["gB2"]
        # Q1: effect at 2x length -> shapes evaluated at the last time of the longer run
        q1 = fit_forecast(f["y"], f["se"], np.append(gL[:k], gL[-1]), np.column_stack([gB[:, :k], gB[:, -1]]), k, a, b)
        # Q2: lasting effect only -> same lift, boost switched off (its shape set to 0 at the end)
        q2 = fit_forecast(f["y"], f["se"], np.append(gL[:k], gL[n - 1]), np.column_stack([gB[:, :k], 0 * gB[:, -1]]), k, a, b)
        mask = np.arange(len(F)) != i
        beta, alpha = np.polyfit(early_obs[mask], finals[mask], 1)
        rows.append(dict(id=f["id"], truth_2x=r["truth_2x"], truth_lasting=r["truth_lasting"],
                         abm_2x=q1.mean, abm_2x_lo=q1.quantile(.1), abm_2x_hi=q1.quantile(.9),
                         abm_lasting=q2.mean, abm_lasting_lo=q2.quantile(.1), abm_lasting_hi=q2.quantile(.9),
                         b0=early_obs[i], b2=alpha + beta * early_obs[i]))
    W = pd.DataFrame(rows)
    W.to_csv(OUT / "what_if_results.csv", index=False)

    print("\nAverage error in % points (lower is better), 100 novelty tests with known truth:")
    out = []
    for q, tcol in [("Q1: effect if run 2x longer", "truth_2x"), ("Q2: lasting effect, no novelty", "truth_lasting")]:
        abm_col = "abm_2x" if q.startswith("Q1") else "abm_lasting"
        lo, hi = W[abm_col + "_lo"], W[abm_col + "_hi"]
        out.append(dict(question=q,
                        ABM=100 * (W[abm_col] - W[tcol]).abs().mean(),
                        B0=100 * (W.b0 - W[tcol]).abs().mean(),
                        B2=100 * (W.b2 - W[tcol]).abs().mean(),
                        **{"ABM 80% range coverage": ((W[tcol] >= lo) & (W[tcol] <= hi)).mean(),
                           "ABM better than B2": ((W[abm_col] - W[tcol]).abs() < (W.b2 - W[tcol]).abs()).mean()}))
    table = pd.DataFrame(out).set_index("question")
    print(table.round(3).to_string())
    table.to_csv(OUT / "what_if_summary.csv")


if __name__ == "__main__":
    main()
