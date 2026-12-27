"""
Stage 4: calibrate the ABM on the first 25% and test it on 400 fake tests with known answers.

Steps
 1. Shopper numbers from the EARLY control data only (first 25%), pulled gently toward the
    typical values of the OTHER real tests (the method that won on Stage 3).
 2. Shape curves (gL, gB) for each real control group. Fake tests reuse their base group's curves.
 3. Learn the prior sizes (tau_lift, tau_boost) from the OTHER fake tests (empirical Bayes).
 4. Forecast every fake test's TRUE final effect with an 80% range.
 5. Compare with B0 (nothing changes) and B2 (cross-experiment regression), scored the same way.

Real ASOS treatment data is NOT used here. Settings get frozen after this (pre-registration).

Run:  python scripts/calibrate_abm.py
"""

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from effectcast.calibrate import shape_curves, fit_forecast, log_marginal, FADES
from effectcast.data import Task
from effectcast.baselines import NothingChanges, CrossExperimentRegression
from effectcast.evaluate import run_backtest, _score
from check_shopper_rules import MODELS, loss
from learn_from_past_tests import load_jobs

OUT = Path("outputs")
MODEL = "new rules + arrivals"
STRENGTH = 0.003            # pull toward typical values (chosen on Stage 3)
EARLY_FRAC = 0.25
TAU_LIFT = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
TAU_BOOST = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]


def to_z(p):
    """Shopper numbers -> the unbounded numbers the optimizer works with."""
    return np.array([math.log(p.rate_shape), math.log(p.rate_mean), math.log(p.churn_a),
                     math.log(p.churn_b), logit(p.buy_prob), math.log(p.inflow)])


def early_shoppers(args):
    """Fit shopper numbers on the first 25% of one control group, pulled toward typical."""
    (e, t, c, m), typical, spread = args
    k = max(4, math.ceil(EARLY_FRAC * len(t)))

    def penalized(z):
        return loss(z, MODEL, t[:k], c[:k], m[:k]) + STRENGTH * np.mean(((z - typical) / spread) ** 2)

    best = None
    for z0 in [typical] + MODELS[MODEL][2]:
        r = minimize(penalized, np.asarray(z0, float), method="Nelder-Mead",
                     options=dict(maxiter=800, xatol=1e-3, fatol=1e-8))
        if best is None or r.fun < best.fun:
            best = r
    return dict(experiment_id=e, **MODELS[MODEL][1](best.x))


def curves_for(args):
    e, t, shopper = args
    gL, gB = shape_curves(t, shopper)
    return e, gL, gB


def main():
    jobs = load_jobs()
    full = pd.read_csv(OUT / "shopper_params.csv").set_index("experiment_id")
    Z = {e: to_z(full.loc[e]) for e in full.index}

    # ---- 1. early-only shopper numbers ----
    path = OUT / "shopper_params_early.csv"
    if path.exists():
        early = pd.read_csv(path)
    else:
        print("Step 1: shopper numbers from early control data only...")
        tasks = []
        for j in jobs:
            others = np.array([Z[e] for e in Z if e != j[0]])
            typical = np.median(others, axis=0)
            spread = np.maximum(1.4826 * np.median(np.abs(others - typical), axis=0), 0.1)
            tasks.append((j, typical, spread))
        with Pool() as pool:
            early = pd.DataFrame(pool.map(early_shoppers, tasks))
        early.to_csv(path, index=False)
    shop = early.set_index("experiment_id").to_dict("index")

    # ---- 2. shape curves per real control group ----
    cpath = OUT / "shape_curves.npz"
    if cpath.exists():
        npz = np.load(cpath, allow_pickle=True)
        curves = npz["curves"].item()
    else:
        print("Step 2: shape curves...")
        with Pool() as pool:
            res = pool.map(curves_for, [(e, t, shop[e]) for e, t, _, _ in jobs])
        curves = {e: (gL, gB) for e, gL, gB in res}
        np.savez(cpath, curves=np.array(curves, dtype=object))

    # ---- fake tests as arrays ----
    fake = pd.read_parquet(OUT / "fake_tests.parquet")
    truth = pd.read_csv(OUT / "fake_truth.csv").set_index("experiment_id")
    F = []
    for fid, s in fake.groupby("experiment_id"):
        s = s.sort_values("time_since_start")
        y = (s.mean_t / s.mean_c - 1).to_numpy()
        se = (np.sqrt(s.variance_t / s.count_t + s.variance_c / s.count_c) / s.mean_c).to_numpy()
        n = (s.count_c + s.count_t).to_numpy()
        F.append(dict(id=fid, base=truth.loc[fid, "based_on"], family=truth.loc[fid, "family"],
                      t=s.time_since_start.to_numpy(), y=y, se=se, n=n,
                      k=max(4, math.ceil(EARLY_FRAC * len(y))), true=truth.loc[fid, "true_final_effect"]))

    # ---- 3. learn prior sizes from the OTHER fake tests ----
    print("Step 3: learning prior sizes (empirical Bayes, leave one test out)...")
    grid = [(a, b) for a in TAU_LIFT for b in TAU_BOOST]
    LL = np.array([[log_marginal(f["y"], f["se"], *curves[f["base"]], a, b) for a, b in grid] for f in F])
    total = LL.sum(0)

    # ---- 4. forecasts ----
    print("Step 4: forecasting 400 fake tests...")
    rows, picked = [], []
    for i, f in enumerate(F):
        a, b = grid[int(np.argmax(total - LL[i]))]          # best priors WITHOUT this test
        picked.append((a, b))
        gL, gB = curves[f["base"]]
        fc = fit_forecast(f["y"], f["se"], gL, gB, f["k"], a, b)
        lo, hi = fc.quantile(0.10), fc.quantile(0.90)
        task = _make_task(f)
        row = _score("ABM (Bayesian)", task, fc.mean, lo, hi)
        row.update(family=f["family"], fit_lift=fc.lift, fit_boost=fc.boost,
                   top_fade=float(FADES[np.argmax(fc.weights)]))
        rows.append(row)
    abm = pd.DataFrame(rows)
    print("  priors picked (most common):", pd.Series(picked).value_counts().head(3).to_dict())

    # ---- 5. baselines, scored the same way (targets = TRUE final effects) ----
    tasks = [_make_task(f) for f in F]
    fam = {f["id"]: f["family"] for f in F}
    base = pd.concat([run_backtest(NothingChanges, tasks), run_backtest(CrossExperimentRegression, tasks)])
    base["family"] = base.experiment_id.map(fam)
    allp = pd.concat([abm, base])
    allp.to_csv(OUT / "fake_test_predictions.csv", index=False)

    def agg(g):
        return pd.Series({"MAE (% pts)": g.abs_err_pct.mean(), "80% coverage": g.covered.mean(),
                          "range width (% pts)": g.width_pct.mean(), "interval score": g.interval_score_pct.mean(),
                          "sign accuracy": g.sign_ok.mean()})
    print("\n=== ALL 400 fake tests ===")
    print(allp.groupby("method").apply(agg, include_groups=False).round(3).to_string())
    print("\n=== By family ===")
    print(allp.groupby(["family", "method"]).apply(agg, include_groups=False).round(3).to_string())
    allp.groupby(["family", "method"]).apply(agg, include_groups=False).to_csv(OUT / "fake_test_results.csv")

    # paired check: does the ABM beat B2 on the same tests?
    a = abm.set_index("experiment_id").abs_err_pct
    b2 = base[base.method.str.startswith("B2")].set_index("experiment_id").abs_err_pct
    d = (a - b2.loc[a.index]).groupby(a.index.map(fam)).agg(["mean", lambda x: (x < 0).mean()])
    d.columns = ["ABM minus B2 error (neg = ABM better)", "share of tests ABM better"]
    print("\n", d.round(3).to_string())


def _make_task(f):
    """Wrap a fake test as a Day-2 Task so baselines and scoring are identical."""
    k = f["k"]
    return Task(experiment_id=f["id"], variant_id=1, metric_id=1, t=f["t"][:k], rel=f["y"][:k],
                rel_se=f["se"][:k], n=f["n"][:k], t_final=float(f["t"][-1]), n_final=float(f["n"][-1]),
                final_rel=float(f["true"]), final_rel_se=float(f["se"][-1]))


if __name__ == "__main__":
    main()
