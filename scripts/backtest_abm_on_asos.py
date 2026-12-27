"""
Stage 5: the real test. Run the FROZEN ABM (see preregistration/PREREGISTRATION.json) on real ASOS
metric-1 series and compare with B0 and B2 on exactly the same series and scoring.

Target: the observed final relative effect (what a company would see at the end of the test).
Fair rules: leave one EXPERIMENT out for everything learned from other tests
(prior sizes, conformal range scale, B2), and the ABM only sees the first 25%.

Run:  python scripts/backtest_abm_on_asos.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from effectcast.calibrate import fit_forecast, log_marginal, FADES
from effectcast.data import build_tasks, KEYS
from effectcast.baselines import NothingChanges, CrossExperimentRegression
from effectcast.evaluate import run_backtest, _score
from calibrate_abm import TAU_LIFT, TAU_BOOST

OUT = Path("outputs")
Z80 = 1.2816


def main():
    clean = pd.read_parquet(OUT / "clean.parquet")
    keep = pd.read_csv(OUT / "series_summary.csv")
    keep = keep[keep.metric_id == 1]
    tasks = build_tasks(clean, keep)                         # same Day-2 tasks, metric 1 only
    curves = np.load(OUT / "shape_curves.npz", allow_pickle=True)["curves"].item()

    # control times per experiment (the shape curves were built on these)
    ctrl_t = (clean[clean.metric_id == 1].groupby(["experiment_id", "time_since_start"]).size()
              .reset_index().groupby("experiment_id").time_since_start.apply(np.array).to_dict())

    S = []
    for task in tasks:
        s = clean[(clean.experiment_id == task.experiment_id) & (clean.variant_id == task.variant_id)
                  & (clean.metric_id == 1)].sort_values("time_since_start")
        t = s.time_since_start.to_numpy()
        idx = np.searchsorted(ctrl_t[task.experiment_id], t)   # line up series times with curve times
        assert np.allclose(ctrl_t[task.experiment_id][idx], t), "series times must match curve times"
        gL, gB = curves[task.experiment_id]
        assert len(gL) == len(ctrl_t[task.experiment_id]), "shape curves built on a different time grid"
        k = len(task.t)
        S.append(dict(task=task, y=s.rel_effect.to_numpy(), se=s.rel_se.to_numpy(),
                      n=(s.count_c + s.count_t).to_numpy(), gL=gL[idx], gB=gB[:, idx], k=k))
    exps = np.array([s["task"].experiment_id for s in S])
    print(f"{len(S)} metric-1 series from {len(set(exps))} experiments")

    # prior sizes: empirical Bayes over OTHER experiments (frozen rule)
    grid = [(a, b) for a in TAU_LIFT for b in TAU_BOOST]
    LL = np.array([[log_marginal(s["y"], s["se"], s["gL"], s["gB"], a, b) for a, b in grid] for s in S])

    rows = []
    for i, s in enumerate(S):
        a, b = grid[int(np.argmax(LL[exps != exps[i]].sum(0)))]
        task, k = s["task"], s["k"]
        final_se = s["se"][k - 1] * math.sqrt(s["n"][k - 1] / s["n"][-1])   # from planned final size
        fc = fit_forecast(s["y"], s["se"], s["gL"], s["gB"], k, a, b, final_se=final_se)
        lo, hi = fc.quantile(0.10), fc.quantile(0.90)
        rows.append(dict(i=i, exp=exps[i], pred=fc.mean, sd=(hi - lo) / (2 * Z80),
                         lift=fc.lift, boost=fc.boost, fade=float(FADES[np.argmax(fc.weights)]),
                         tau=(a, b)))
    R = pd.DataFrame(rows)

    # conformal layer: scale ranges using errors on OTHER experiments (frozen rule)
    y_final = np.array([s["task"].final_rel for s in S])
    zabs = np.abs(y_final - R.pred) / R.sd
    out = []
    for i, s in enumerate(S):
        q = np.quantile(zabs[exps != exps[i]], 0.80)
        r = R.iloc[i]
        row = _score("ABM (frozen)", s["task"], r.pred, r.pred - q * r.sd, r.pred + q * r.sd)
        row.update(fit_lift=r.lift, fit_boost=r.boost, top_fade=r.fade, conformal_q=q,
                   tau_lift=r.tau[0], tau_boost=r.tau[1], variant_id=s["task"].variant_id)
        out.append(row)
    abm = pd.DataFrame(out)

    base = pd.concat([run_backtest(NothingChanges, tasks), run_backtest(CrossExperimentRegression, tasks)])
    allp = pd.concat([abm, base], ignore_index=True)
    # match every row to its series with a unique key (experiment, early value, final value)
    key = {(s["task"].experiment_id, round(s["task"].early_rel, 12), round(s["task"].final_rel, 12)): i
           for i, s in enumerate(S)}
    allp["series"] = [key[(e, round(a, 12), round(b, 12))]
                      for e, a, b in zip(allp.experiment_id, allp.early, allp.final)]
    assert allp.groupby("method").series.nunique().eq(len(S)).all()
    allp.to_csv(OUT / "asos_backtest_predictions.csv", index=False)
    report(allp, exps)
    explain(abm)


def agg(g):
    ps, ts = g.pred_ship, g.true_ship
    return pd.Series({"MAE (% pts)": g.abs_err_pct.mean(), "80% coverage": g.covered.mean(),
                      "range width (% pts)": g.width_pct.mean(), "interval score": g.interval_score_pct.mean(),
                      "sign accuracy": g.sign_ok.mean(),
                      "ship precision": (ps & ts).sum() / max(ps.sum(), 1),
                      "ship recall": (ps & ts).sum() / max(ts.sum(), 1)})


def paired(allp, exps, col, other, label):
    """ABM minus other, per series; bootstrap whole experiments. Negative = ABM better."""
    a = allp[allp.method == "ABM (frozen)"].set_index("series")[col]
    b = allp[allp.method == other].set_index("series")[col]
    d = (a - b).sort_index().to_numpy()
    rng = np.random.default_rng(0)
    groups = [np.where(exps == e)[0] for e in np.unique(exps)]
    boots = []
    for _ in range(5000):
        pick = rng.integers(0, len(groups), len(groups))
        boots.append(np.concatenate([d[groups[j]] for j in pick]).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    wins = int((d < 0).sum())
    print(f"  {label}: ABM minus {other.split()[0]} = {d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); "
          f"ABM better in {wins}/{len(d)} series (p={binomtest(wins, len(d)).pvalue:.3f})")


def report(allp, exps):
    for name, df in [("ALL metric-1 series", allp),
                     ("DRIFTING series only (|drift z| > 2)", allp[allp.drift_z.abs() > 2])]:
        print(f"\n=== {name}: {df.series.nunique()} series ===")
        t = df.groupby("method").apply(agg, include_groups=False)
        print(t.round(3).to_string())
        if name.startswith("ALL"):
            t.to_csv(OUT / "asos_backtest_results.csv")
        else:
            t.to_csv(OUT / "asos_backtest_results_drifting_tests.csv")
    print("\nPaired comparisons (bootstrap by experiment):")
    for other in ["B0 nothing changes", "B2 cross-experiment regression"]:
        paired(allp, exps, "abs_err_pct", other, "error")
        paired(allp, exps, "interval_score_pct", other, "interval score")


def explain(abm):
    nov = np.sign(abm.fit_boost) == np.sign(abm.fit_lift)
    big = abm.fit_boost.abs() > abm.fit_lift.abs()
    print(f"\nWhat the ABM found in real tests:")
    print(f"  boost in same direction as lift (novelty): {nov.mean():.0%}; opposite (primacy): {(~nov).mean():.0%}")
    print(f"  boost bigger than lift: {big.mean():.0%}")
    print(f"  most likely fade (days): {abm.top_fade.value_counts().sort_index().to_dict()}")
    print(f"  conformal scale factor median: {abm.conformal_q.median():.2f} (1.28 = Bayesian ranges were right)")


if __name__ == "__main__":
    main()
