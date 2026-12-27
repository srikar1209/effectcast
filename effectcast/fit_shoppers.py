"""
Fit the shopper rules ("new rules + arrivals") to a control group's curve.

This is the same model and the same loss as scripts/check_shopper_rules.py, kept inside the package
so the forecasting tool works on its own (a test checks that both give identical numbers).

The optimizer works on 6 unbounded numbers z; we map them to valid shopper numbers:
    z0 -> rate_shape (gamma shape of visit rates)    z1 -> rate_mean (average visits per day)
    z2 -> churn_a, z3 -> churn_b (beta distribution of the chance to leave after a visit)
    z4 -> buy_prob (chance a visit leads to a first purchase)   z5 -> inflow (new shoppers per day)
"""

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .shoppers import new_rules

STARTS = [[math.log(0.5), math.log(0.3), 0.0, math.log(5), -1.5, math.log(0.02)],
          [math.log(2.0), math.log(0.1), 0.0, math.log(20), -2.5, math.log(0.02)]]


def to_params(z):
    """Unbounded numbers -> shopper numbers (same clipping as the Stage 3 script)."""
    z = np.asarray(z, float)
    zz = np.clip(z[:5], -10, 10)
    return dict(rate_shape=math.exp(zz[0]), rate_mean=math.exp(zz[1]), churn_a=math.exp(zz[2]),
                churn_b=math.exp(zz[3]), buy_prob=float(expit(zz[4])),
                inflow=math.exp(float(np.clip(z[5], -12, 3))))


def to_z(p):
    """Shopper numbers -> unbounded numbers."""
    return np.array([math.log(p["rate_shape"]), math.log(p["rate_mean"]), math.log(p["churn_a"]),
                     math.log(p["churn_b"]), float(logit(p["buy_prob"])), math.log(p["inflow"])])


def loss(z, t, count, mean):
    """Squared error on the user-count curve and the buy-rate curve, each scaled by its last value."""
    ent, conv = new_rules(t, **to_params(z))
    n = (ent @ count) / max(ent @ ent, 1e-18)       # best total population size, solved directly
    e1 = (n * ent - count) / count[-1]
    e2 = (conv - mean) / mean[-1]
    return float(np.mean(e1 ** 2) + np.mean(e2 ** 2))


def fit_control(t, count, mean, typical=None, spread=None, strength=0.0):
    """
    Fit shopper numbers to a control curve. With `typical` and `spread`, the fit is pulled gently
    toward typical values learned from past tests (empirical Bayes). Returns (shopper dict, population size).
    """
    t, count, mean = (np.asarray(a, float) for a in (t, count, mean))

    def objective(z):
        base = loss(z, t, count, mean)
        if typical is not None:
            base += strength * np.mean(((z - typical) / spread) ** 2)
        return base

    starts = ([np.asarray(typical, float)] if typical is not None else []) + [np.array(s) for s in STARTS]
    best = None
    for z0 in starts:
        r = minimize(objective, z0, method="Nelder-Mead", options=dict(maxiter=800, xatol=1e-3, fatol=1e-8))
        if best is None or r.fun < best.fun:
            best = r
    shopper = to_params(best.x)
    ent, _ = new_rules(t, **shopper)
    population = float((ent @ count) / max(ent @ ent, 1e-18))
    return shopper, population
