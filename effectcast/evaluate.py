"""
Scoring harness. Every method is scored the same way.

Rule 1: leave one EXPERIMENT out. All variants and metrics of a test leave together,
        because they share users and the same control group.
Rule 2: every method gets an 80% range the same way (split conformal, see below),
        so ranges are compared fairly.
Rule 3: every average gets a bootstrap confidence interval, resampling whole experiments.
"""

import numpy as np
import pandas as pd

ALPHA = 0.20                # 80% ranges
Z80 = 1.2816                # normal 90th percentile, for the naive B0 range


def _predict_all(method_cls, train, test):
    m = method_cls().fit(train)
    return np.array([m.predict(t) for t in test])


# Methods that learn from other experiments. They must be refit inside every fold.
# The others look only at the task itself, so their predictions can be computed once.
FIT_METHODS = {"CrossExperimentRegression"}


def conformal_q(method_cls, train, cache=None):
    """
    How wide should the 80% range be?
    For each training experiment f: predict f's tasks with a model that never saw f,
    and measure the error in noise units:  r = |final - pred| / drift_se.
    The 80th percentile of r is the range half-width (in noise units).
    """
    exps = sorted({t.experiment_id for t in train})
    r = []
    for f in exps:
        inner_train = [t for t in train if t.experiment_id != f]
        inner_test = [t for t in train if t.experiment_id == f]
        if cache is not None:                       # method learns nothing: reuse predictions
            preds = np.array([cache[id(t)] for t in inner_test])
        else:
            preds = _predict_all(method_cls, inner_train, inner_test)
        for t, p in zip(inner_test, preds):
            r.append(abs(t.final_rel - p) / t.drift_se)
    return float(np.quantile(r, 1 - ALPHA))


def run_backtest(method_cls, tasks):
    """Leave-one-experiment-out backtest. Returns one row per task."""
    learns = method_cls.__name__ in FIT_METHODS
    cache = None if learns else {id(t): p for t, p in zip(tasks, _predict_all(method_cls, [], tasks))}
    rows = []
    for e in sorted({t.experiment_id for t in tasks}):
        train = [t for t in tasks if t.experiment_id != e]
        test = [t for t in tasks if t.experiment_id == e]
        preds = (_predict_all(method_cls, train, test) if learns
                 else np.array([cache[id(t)] for t in test]))
        q = conformal_q(method_cls, train, cache)
        for t, p in zip(test, preds):
            rows.append(_score(method_cls.name, t, p, p - q * t.drift_se, p + q * t.drift_se))
    return pd.DataFrame(rows)


def naive_b0_ranges(tasks):
    """B0 with the textbook range: assume no drift, only noise. early +- 1.28 * drift_se."""
    return pd.DataFrame([
        _score("B0 naive range (no conformal)", t, t.early_rel,
               t.early_rel - Z80 * t.drift_se, t.early_rel + Z80 * t.drift_se)
        for t in tasks])


def _score(name, t, pred, lo, hi):
    y = t.final_rel
    width = hi - lo
    # interval score: width, plus a penalty when the truth falls outside the range
    penalty = (2 / ALPHA) * (max(lo - y, 0) + max(y - hi, 0))
    return {
        "method": name, "experiment_id": t.experiment_id, "metric_id": t.metric_id,
        "pred": pred, "final": y, "early": t.early_rel,
        "abs_err_pct": 100 * abs(pred - y),
        "z_err": (pred - y) / t.drift_se,
        "covered": lo <= y <= hi,
        "width_pct": 100 * width,
        "interval_score_pct": 100 * (width + penalty),
        "sign_ok": np.sign(pred) == np.sign(y),
        "pred_ship": lo > 0,                                 # range sits fully above zero
        "true_ship": y / t.final_rel_se > 1.96,              # significant win at the end
        "drift_z": (y - t.early_rel) / t.drift_se,
    }


def summarize(df):
    """Averages per method."""
    def agg(g):
        ps, ts = g.pred_ship, g.true_ship
        return pd.Series({
            "MAE (% pts)": g.abs_err_pct.mean(),
            "median |z err|": g.z_err.abs().median(),
            "80% coverage": g.covered.mean(),
            "range width (% pts)": g.width_pct.mean(),
            "interval score": g.interval_score_pct.mean(),
            "sign accuracy": g.sign_ok.mean(),
            "ship precision": (ps & ts).sum() / max(ps.sum(), 1),
            "ship recall": (ps & ts).sum() / max(ts.sum(), 1),
        })
    return df.groupby("method").apply(agg, include_groups=False)


def bootstrap_ci(df, col, n_boot=2000, seed=0):
    """95% interval for the mean of `col`, per method, resampling whole experiments."""
    rng = np.random.default_rng(seed)
    exps = df.experiment_id.unique()
    by_exp = {m: g.groupby("experiment_id")[col].agg(["sum", "count"]) for m, g in df.groupby("method")}
    out = {}
    for m, s in by_exp.items():
        s = s.reindex(exps).fillna(0)
        draws = rng.integers(0, len(exps), size=(n_boot, len(exps)))
        sums, counts = s["sum"].to_numpy()[draws].sum(1), s["count"].to_numpy()[draws].sum(1)
        means = sums / counts
        out[m] = (np.percentile(means, 2.5), np.percentile(means, 97.5))
    return out
