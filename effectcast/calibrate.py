"""
Calibrate the ABM's 3 treatment numbers (lift, boost, fade) on the EARLY part of a test,
and forecast the final effect with an honest range.

WHY THIS IS FAST AND EXACT
Real effects are tiny (median 0.18%). For tiny effects the ABM's effect path is a straight-line
mix of two "shape" curves (checked: error under 0.2% of the effect):
        effect(t) = lift * gL(t) + boost * gB(t; fade)
  gL = the path made by a lasting lift of 1 (per unit)
  gB = the path made by a novelty boost of 1 that fades with `fade` days
For each fade value on a grid, the unknowns (lift, boost) enter in a straight line, and the
noise is Gaussian, so the Bayesian answer has an exact formula (no MCMC needed).
Then we average over the fade grid, weighting each fade by how well it explains the data.

NOISE MODEL (cumulative data)
Each point includes all earlier users, so noise at time s and t (s before t) is shared:
        Cov(noise_s, noise_t) = Var(noise_t) = se_t^2     (se from the data's own variances)

PRIORS ("learn from other tests")
        lift  ~ Normal(0, tau_lift^2),   boost ~ Normal(0, tau_boost^2),   fade ~ equal weight on grid
tau values are chosen by how well they explain OTHER tests (empirical Bayes).
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from .abm import simulate_test

FADES = np.array([0.5, 1, 2, 3, 5, 8, 13, 21, 34, 55])   # days, spread evenly on a log scale
H = 0.01                                                  # step used to build the shape curves


def shape_curves(times, shopper):
    """gL(t) and gB(t; fade) for every fade on the grid. Shape: gB is (n_fades, n_times)."""
    gL = simulate_test(times, shopper, H, 0.0, 7.0)[3] / H
    gB = np.array([simulate_test(times, shopper, 0.0, H, f)[3] / H for f in FADES])
    return gL, gB


def cumulative_cov(se):
    """Cov(i, j) = se[max(i, j)]^2 : later points contain the earlier users.
    Noise can only shrink as users are added, so we force se to never go up (keeps the math valid)."""
    se = np.minimum.accumulate(se)
    idx = np.arange(len(se))
    later = np.maximum.outer(idx, idx)
    # + a small independent part (1% of each variance): keeps the matrix invertible when two
    # points have the same noise, and allows that the shared-users model is only approximate
    return se[later] ** 2 + np.diag(0.01 * se ** 2)


@dataclass
class Forecast:
    weights: np.ndarray      # weight of each fade value
    means: np.ndarray        # forecast of the final effect, for each fade
    sds: np.ndarray          # its uncertainty, for each fade
    lift: float              # weighted average lift (for explaining the result)
    boost: float

    @property
    def mean(self):
        return float(self.weights @ self.means)

    def cdf(self, x):
        return float(self.weights @ stats.norm.cdf(x, self.means, self.sds))

    def quantile(self, p):
        lo = (self.means - 8 * self.sds).min()
        hi = (self.means + 8 * self.sds).max()
        return brentq(lambda x: self.cdf(x) - p, lo, hi)


def fit_forecast(y, se, gL, gB, k, tau_lift, tau_boost, extra_final_var=0.0, final_se=None):
    """
    y, se:   observed relative effect and its standard error at every time point
    gL, gB:  shape curves over ALL time points (the model may look at the future SHAPE,
             because the shape comes from shopper rules, not from the treatment data)
    k:       number of early points the model is allowed to see
    Returns a Forecast of the TRUE final effect. If final_se is given, the forecast is of the
    OBSERVED final effect instead (adds the noise of the final estimate, given the early noise).
    """
    yk = y[:k]
    S = cumulative_cov(se[:k])
    prior = np.diag([tau_lift ** 2, tau_boost ** 2])
    logml, means, sds, lifts, boosts = [], [], [], [], []
    for b in range(len(FADES)):
        G = np.column_stack([gL[:k], gB[b, :k]])            # early part of the 2 shapes
        h = np.array([gL[-1], gB[b, -1]])                    # how lift and boost show up at the end
        # marginal likelihood: y ~ Normal(0, S + G prior G')
        C = S + G @ prior @ G.T
        Lc = np.linalg.cholesky(C)
        a = np.linalg.solve(Lc, yk)
        logml.append(-0.5 * a @ a - np.log(np.diag(Lc)).sum())
        # posterior of (lift, boost): exact formula for a linear Gaussian model
        Si_G = np.linalg.solve(S, G)
        post_cov = np.linalg.inv(G.T @ Si_G + np.linalg.inv(prior))
        post_mean = post_cov @ (Si_G.T @ yk)
        m, v = h @ post_mean, h @ post_cov @ h
        if final_se is not None:
            # noise of the observed final value, given the early noise we already saw:
            # it shares a part (se_T^2 / se_k^2) of the last early noise, plus new noise
            r = min(final_se ** 2 / np.minimum.accumulate(se[:k])[-1] ** 2, 1.0)
            resid_k = yk[-1] - G[-1] @ post_mean
            m = m + r * resid_k
            v = v + final_se ** 2 * (1 - r) + extra_final_var
        means.append(m)
        sds.append(math.sqrt(max(v, 1e-14)))
        lifts.append(post_mean[0])
        boosts.append(post_mean[1])
    logml = np.array(logml)
    w = np.exp(logml - logml.max())
    w /= w.sum()
    return Forecast(w, np.array(means), np.array(sds), float(w @ lifts), float(w @ boosts))


def log_marginal(y, se, gL, gB, tau_lift, tau_boost):
    """How well a test's FULL path is explained by given priors (used to learn tau)."""
    S = cumulative_cov(se)
    prior = np.diag([tau_lift ** 2, tau_boost ** 2])
    vals = []
    for b in range(len(FADES)):
        G = np.column_stack([gL, gB[b]])
        Lc = np.linalg.cholesky(S + G @ prior @ G.T)
        a = np.linalg.solve(Lc, y)
        vals.append(-0.5 * a @ a - np.log(np.diag(Lc)).sum())
    vals = np.array(vals)
    return float(vals.max() + np.log(np.mean(np.exp(vals - vals.max()))))
