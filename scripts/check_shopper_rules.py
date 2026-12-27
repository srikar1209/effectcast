"""
Stage 3 (part 1): do our shopper rules match real ASOS shoppers?

We use only CONTROL groups (no treatment = normal behavior) and metric 1
("has the user bought at least once so far?").

For each experiment we fit two rule sets:
    OLD rules: everyone the same, habit grows with each visit, same churn for all
    NEW rules: each shopper has their own visit rate and churn chance (BTYD style)

Test 1 (fit):      fit the whole control curve. How closely can each rule set follow it?
Test 2 (forecast): fit only the first 25%, predict the last point. The real job.
Simple benchmark for test 2: a power-law curve, y = a * t^b, fit to the first 25%.

Run:  python scripts/check_shopper_rules.py
"""

import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.shoppers import new_rules, old_rules

OUT = Path("outputs")
EARLY_FRAC = 0.25


# ---------- parameters: optimizer works on unbounded numbers, we map them to valid ranges ----------
def new_params(z):
    z = np.clip(z, -10, 10)                             # keep every value in a sane range
    return dict(rate_shape=math.exp(z[0]), rate_mean=math.exp(z[1]),
                churn_a=math.exp(z[2]), churn_b=math.exp(z[3]), buy_prob=expit(z[4]))


def old_params(z):
    z = np.clip(z, -10, 10)
    return dict(rate0=math.exp(z[0]), habit=math.exp(np.clip(z[1], -1, 1)),
                churn=expit(z[2]), buy_prob=expit(z[3]))


def with_arrivals(to_params):
    """Same rules plus one extra number: daily inflow of brand-new possible shoppers."""
    def f(z):
        d = to_params(z[:-1])
        d["inflow"] = math.exp(np.clip(z[-1], -12, 3))
        return d
    return f


MODELS = {
    "new rules": (new_rules, new_params, [[math.log(0.5), math.log(0.3), 0.0, math.log(5), -1.5],
                                          [math.log(2.0), math.log(0.1), 0.0, math.log(20), -2.5]]),
    "old rules": (old_rules, old_params, [[math.log(0.3), 0.1, -2.0, -1.5],
                                          [math.log(0.1), 0.3, -3.0, -2.5]]),
}
for name in ["new rules", "old rules"]:
    fn, to_params, starts = MODELS[name]
    MODELS[name + " + arrivals"] = (fn, with_arrivals(to_params), [z + [math.log(0.02)] for z in starts])


def predict(model, z, times):
    fn, to_params, _ = MODELS[model]
    return fn(times, **to_params(z))


def loss(z, model, t, count, mean):
    """Squared error on both curves, each scaled by its last value so they count equally."""
    ent, conv = predict(model, z, t)
    n = (ent @ count) / max(ent @ ent, 1e-18)           # best total population size, solved directly
    e1 = (n * ent - count) / count[-1]
    e2 = (conv - mean) / mean[-1]
    return float(np.mean(e1 ** 2) + np.mean(e2 ** 2))


def fit(model, t, count, mean):
    best = None
    for z0 in MODELS[model][2]:                         # 2 starting points, keep the best
        r = minimize(loss, z0, args=(model, t, count, mean), method="Nelder-Mead",
                     options=dict(maxiter=800, xatol=1e-3, fatol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def power_law_forecast(t, y, t_new):
    b, log_a = np.polyfit(np.log(t), np.log(y), 1)      # straight line in log-log space
    return math.exp(log_a) * t_new ** b


def check_one(args):
    exp_id, t, count, mean = args
    k = max(4, math.ceil(EARLY_FRAC * len(t)))
    row = {"experiment_id": exp_id, "n_points": len(t), "days": t[-1]}
    for model in MODELS:
        # Test 1: fit whole curve
        z = fit(model, t, count, mean)
        ent, conv = predict(model, z, t)
        n = (ent @ count) / (ent @ ent)
        row[f"{model} | fit error count %"] = 100 * np.mean(np.abs(n * ent - count) / count)
        row[f"{model} | fit error buy-rate %"] = 100 * np.mean(np.abs(conv - mean) / mean)
        # Test 2: fit first 25%, forecast the end
        z = fit(model, t[:k], count[:k], mean[:k])
        ent_e, _ = predict(model, z, t[:k])
        n = (ent_e @ count[:k]) / (ent_e @ ent_e)
        ent, conv = predict(model, z, t)
        row[f"{model} | forecast error count %"] = 100 * abs(n * ent[-1] - count[-1]) / count[-1]
        row[f"{model} | forecast error buy-rate %"] = 100 * abs(conv[-1] - mean[-1]) / mean[-1]
    row["power law | forecast error count %"] = 100 * abs(power_law_forecast(t[:k], count[:k], t[-1]) - count[-1]) / count[-1]
    row["power law | forecast error buy-rate %"] = 100 * abs(power_law_forecast(t[:k], mean[:k], t[-1]) - mean[-1]) / mean[-1]
    return row


def main():
    clean = pd.read_parquet(OUT / "clean.parquet")
    keep = set(pd.read_csv(OUT / "series_summary.csv").experiment_id)
    ctrl = (clean[(clean.metric_id == 1) & clean.experiment_id.isin(keep)]
            .groupby(["experiment_id", "time_since_start"])[["count_c", "mean_c"]].first().reset_index())
    jobs = [(e, g.time_since_start.to_numpy(), g.count_c.to_numpy(), g.mean_c.to_numpy())
            for e, g in ctrl.groupby("experiment_id")]
    print(f"Fitting {len(jobs)} control groups with both rule sets...")
    with Pool() as pool:
        rows = pool.map(check_one, jobs)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "shopper_rule_check.csv", index=False)

    cols = [c for c in res.columns if "|" in c]
    summary = res[cols].median().rename("median error %").to_frame()
    summary["share of tests: NEW+arrivals beats OLD+arrivals"] = np.nan
    for c in cols:
        if c.startswith("new rules + arrivals"):
            other = c.replace("new rules + arrivals", "old rules + arrivals")
            summary.loc[c, "share of tests: NEW+arrivals beats OLD+arrivals"] = (res[c] < res[other]).mean()
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
