"""
Stage 3 (part 2): learn from other tests ("borrowing strength", empirical Bayes).

Idea: to forecast test X from its first 25%, start from the TYPICAL shopper numbers
of the OTHER tests, and only move away from them as far as X's early data clearly says.

Steps
 1. Fit every test's full control curve -> each test's shopper numbers (parameters).
    Past tests are history, so using their full data is fair (like B2 on Stage 2).
 2. For test X: typical value = median of the OTHER tests' numbers, spread = their spread.
 3. Fit X's first 25% with an extra penalty for moving far from typical:
        loss = data error + strength * mean( ((z - typical) / spread)^2 )
 4. Pick `strength` fairly: split tests into two halves; choose it on one half, use it on the other.
 5. Also try an ensemble: average of this forecast and the simple power-law forecast.

Run:  python scripts/learn_from_past_tests.py   (after check_shopper_rules.py)
"""

import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_shopper_rules import MODELS, predict, loss, fit, power_law_forecast, EARLY_FRAC

OUT = Path("outputs")
POOLED_MODELS = ["new rules", "new rules + arrivals"]
STRENGTHS = [0.003, 0.03, 0.3]


def load_jobs():
    clean = pd.read_parquet(OUT / "clean.parquet")
    keep = set(pd.read_csv(OUT / "series_summary.csv").experiment_id)
    ctrl = (clean[(clean.metric_id == 1) & clean.experiment_id.isin(keep)]
            .groupby(["experiment_id", "time_since_start"])[["count_c", "mean_c"]].first().reset_index())
    return [(e, g.time_since_start.to_numpy(), g.count_c.to_numpy(), g.mean_c.to_numpy())
            for e, g in ctrl.groupby("experiment_id")]


def full_fit(args):
    model, (e, t, c, m) = args
    return model, e, fit(model, t, c, m)


def pooled_forecast(args):
    """Fit first 25% of one test, pulled toward the other tests' typical values."""
    model, strength, (e, t, c, m), typical, spread = args
    k = max(4, math.ceil(EARLY_FRAC * len(t)))
    tk, ck, mk = t[:k], c[:k], m[:k]

    def penalized(z):
        return loss(z, model, tk, ck, mk) + strength * np.mean(((z - typical) / spread) ** 2)

    best = None
    for z0 in [typical] + MODELS[model][2]:        # start at typical values, plus the usual starts
        r = minimize(penalized, np.asarray(z0, float), method="Nelder-Mead",
                     options=dict(maxiter=800, xatol=1e-3, fatol=1e-8))
        if best is None or r.fun < best.fun:
            best = r
    ent_e, _ = predict(model, best.x, tk)
    n = (ent_e @ ck) / (ent_e @ ent_e)
    ent, conv = predict(model, best.x, t)
    return dict(model=model, strength=strength, experiment_id=e,
                pred_count=n * ent[-1], pred_rate=conv[-1], true_count=c[-1], true_rate=m[-1],
                pl_rate=power_law_forecast(tk, mk, t[-1]), pl_count=power_law_forecast(tk, ck, t[-1]))


def main():
    jobs = load_jobs()
    exps = [j[0] for j in jobs]
    with Pool() as pool:
        print("Step 1: fitting full curves of every test...")
        Z = {}
        for model, e, z in pool.map(full_fit, [(m, j) for m in POOLED_MODELS for j in jobs]):
            Z[(model, e)] = np.asarray(z, float)

        print("Steps 2-3: pooled forecasts for every test and every strength...")
        tasks = []
        for model in POOLED_MODELS:
            for j in jobs:
                others = np.array([Z[(model, e)] for e in exps if e != j[0]])
                typical = np.median(others, axis=0)
                spread = np.maximum(1.4826 * np.median(np.abs(others - typical), axis=0), 0.1)  # robust spread
                for s in STRENGTHS:
                    tasks.append((model, s, j, typical, spread))
        res = pd.DataFrame(pool.map(pooled_forecast, tasks))

    res["err_rate"] = 100 * (res.pred_rate - res.true_rate).abs() / res.true_rate
    res["err_count"] = 100 * (res.pred_count - res.true_count).abs() / res.true_count
    res["fold"] = res.experiment_id.map({e: i % 2 for i, e in enumerate(exps)})

    # Step 4: choose strength on the OTHER half (score = buy-rate error + user-count error)
    picked = []
    for model in POOLED_MODELS:
        r = res[res.model == model]
        for fold in [0, 1]:
            other = r[r.fold != fold]
            score = other.groupby("strength").apply(lambda g: g.err_rate.median() + g.err_count.median(),
                                                    include_groups=False)
            best = score.idxmin()
            print(f"  {model}: half {fold} uses strength {best}")
            picked.append(r[(r.fold == fold) & (r.strength == best)])
    final = pd.concat(picked)

    # Step 5: ensemble = average of pooled ABM forecast and the power-law curve
    final["ens_rate"] = (final.pred_rate + final.pl_rate) / 2
    final["err_ens_rate"] = 100 * (final.ens_rate - final.true_rate).abs() / final.true_rate
    final.to_csv(OUT / "past_test_learning.csv", index=False)

    # Compare with the earlier (not pooled) results
    old = pd.read_csv(OUT / "shopper_rule_check.csv").set_index("experiment_id")
    print("\nMedian forecast error from the first 25% (smaller is better):")
    rows = []
    for model in POOLED_MODELS:
        f = final[final.model == model].set_index("experiment_id").loc[old.index]
        rows.append((f"{model} (alone)", old[f"{model} | forecast error buy-rate %"].median(),
                     old[f"{model} | forecast error count %"].median()))
        rows.append((f"{model} (learn from other tests)", f.err_rate.median(), f.err_count.median()))
        rows.append((f"{model} (learn from others) + power law average", f.err_ens_rate.median(), np.nan))
        for label, a, b in [("buy rate", f.err_rate, old[f"{model} | forecast error buy-rate %"]),
                            ("user count", f.err_count, old[f"{model} | forecast error count %"])]:
            k = int((a < b).sum())
            print(f"  {model}: pooled beats alone on {label} in {k}/{len(a)} tests (p={binomtest(k, len(a)).pvalue:.4f})")
        pl = old["power law | forecast error buy-rate %"]
        for label, a in [("pooled", f.err_rate), ("ensemble", f.err_ens_rate)]:
            k = int((a < pl).sum())
            print(f"  {model}: {label} beats power law on buy rate in {k}/{len(a)} tests (p={binomtest(k, len(a)).pvalue:.4f})")
    rows.append(("power law", old["power law | forecast error buy-rate %"].median(),
                 old["power law | forecast error count %"].median()))
    table = pd.DataFrame(rows, columns=["method", "buy-rate error %", "user-count error %"])
    print("\n" + table.round(2).to_string(index=False))
    table.to_csv(OUT / "past_test_learning_summary.csv", index=False)


if __name__ == "__main__":
    main()
