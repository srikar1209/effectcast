"""
Smart traffic: a bandit that moves visitors to the better headline WHILE the test runs.

A normal A/B test splits visitors equally until the end, so many visitors see the worse headlines.
A bandit updates its beliefs many times during the test and sends more visitors to headlines that
look better. This is the simplest kind of reinforcement learning: choose (a headline), get a reward
(a click), learn, choose again. The method here is Thompson sampling:

  1. BELIEF   for every headline, a bell curve for its click rate (on the log-odds scale)
  2. CHOOSE   draw one random value from each bell curve and show the headline with the highest draw
              (unsure headlines sometimes draw high, so they still get tried)
  3. LEARN    count impressions and clicks, update the bell curves, repeat

Where the headline picker comes in (the "warm start"):
  cold start   before any data, all headlines are believed to be equally good
  warm start   before any data, headlines the picker likes start a bit higher

  log-odds(click rate of headline k) = base of this test + slope * picker score_k + luck_k
      base   ~ Normal(base_mean, base_sd^2)    tests differ a lot (shared by all headlines in a test)
      luck_k ~ Normal(0, arm_sd^2)             what the picker cannot know
  All four numbers are learned from PAST tests (learn_prior). Cold start = slope 0, bigger arm_sd.

Because the base is shared, the bandit learns about "this test's audience" from all headlines at once.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

PRIOR_PATH = Path(__file__).with_name("bandit_prior.json")


@dataclass
class Prior:
    base_mean: float      # average log-odds of a click across past tests
    base_sd: float        # how much tests differ from each other
    arm_sd: float         # how much headlines in one test differ, beyond the picker's guess
    slope: float = 0.0    # log-odds of a click per point of picker score (0 = cold start)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- tests as groups of headlines


def build_groups(packages):
    """
    One group per test: the different headlines that share one image (so only the words differ).
    If a test used several images, keep the image with the most impressions. Needs 2+ headlines.
    Returns one row per headline, sorted by test, oldest headline first.
    """
    keys = ["clickability_test_id", "eyecatcher_id"]
    g = packages.groupby(keys).agg(K=("headline", "size"), n=("impressions", "sum")).reset_index()
    g = (g[g.K >= 2].sort_values(["n", "eyecatcher_id"], ascending=[False, True])
         .drop_duplicates("clickability_test_id"))
    out = packages.merge(g[keys + ["K"]], on=keys).rename(columns={"clickability_test_id": "test_id"})
    out = out.sort_values(["test_id", "created_at", "headline"]).reset_index(drop=True)
    return out[["test_id", "headline", "K", "impressions", "clicks"]]


def picker_scores(groups, model):
    """
    One score per headline from a pairwise headline model: how much better than the first headline
    of its test (log-odds of winning). Centered to mean 0 in each test, so only differences count.
    """
    first = groups.groupby("test_id").headline.transform("first")
    pairs = pd.DataFrame(dict(headline_a=first.to_numpy(), headline_b=groups.headline.to_numpy()))
    s = pd.Series(model.scale * np.asarray(model.raw_score(pairs)).ravel(), index=groups.index)
    return (s - s.groupby(groups.test_id).transform("mean")).to_numpy()


def learn_prior(groups, scores=None):
    """
    Learn the four prior numbers from past tests. `scores` must come from a picker that did NOT see
    these tests (out-of-fold), otherwise the slope would be too optimistic. No scores = cold start.
    Method: weighted regression inside tests; spreads by the method of moments (noise subtracted).
    """
    n, c = groups.impressions.to_numpy(float), groups.clicks.to_numpy(float)
    y = np.log((c + 0.5) / (n - c + 0.5))
    v = 1 / (c + 0.5) + 1 / (n - c + 0.5)                 # noise variance of y
    t = pd.factorize(groups.test_id)[0]
    T = t.max() + 1
    x = np.zeros(len(y)) if scores is None else np.asarray(scores, float)

    def center(a, w):
        return a - (np.bincount(t, w * a, T) / np.bincount(t, w, T))[t]

    tau2, slope = 0.05, 0.0
    for _ in range(50):
        w = 1 / (v + tau2)
        xc, yc = center(x, w), center(y, w)
        slope = 0.0 if scores is None else float(np.sum(w * xc * yc) / np.sum(w * xc ** 2))
        # spread left over between headlines of a test, after removing noise (DerSimonian-Laird)
        w0 = 1 / v
        r = center(y - slope * x, w0)
        s1, s2 = np.bincount(t, w0, T), np.bincount(t, w0 ** 2, T)
        new = max((np.sum(w0 * r ** 2) - (len(y) - T)) / np.sum(s1 - s2 / s1), 1e-6)
        if abs(new - tau2) < 1e-12:
            break
        tau2 = new
    w = 1 / (v + tau2)
    base = np.bincount(t, w * (y - slope * x), T) / np.bincount(t, w, T)
    base_var = max(base.var() - np.mean(1 / np.bincount(t, w, T)), 1e-6)
    return Prior(float(base.mean()), float(np.sqrt(base_var)), float(np.sqrt(tau2)), float(slope))


# ---------------------------------------------------------------- beliefs (vectorized over many tests)


def _kappa(prior, K):
    """The shared base makes headlines of one test move together: precision = I/a^2 - kappa * 11'."""
    a2, s2 = prior.arm_sd ** 2, prior.base_sd ** 2
    return s2 / (a2 * (a2 + K * s2))


def posterior(n, c, start, prior, theta=None, steps=6):
    """
    Beliefs after seeing c clicks in n impressions. All arrays are (tests, headlines).
    start = slope * picker score (0 for a cold start). Returns the center of the belief for each
    headline (log-odds) and D, the diagonal of its precision (used by draw()).
    Newton's method on the exact click likelihood; the bell curve is fitted at the top (Laplace).
    """
    K = n.shape[1]
    k, ia2 = _kappa(prior, K), 1 / prior.arm_sd ** 2
    m = prior.base_mean + start
    theta = m.copy() if theta is None else theta
    for _ in range(steps):
        p = 1 / (1 + np.exp(-theta))
        r = theta - m
        g = c - n * p - ia2 * r + k * r.sum(1, keepdims=True)
        D = n * p * (1 - p) + ia2
        gD = g / D
        step = gD + (k * gD.sum(1, keepdims=True) / (1 - k * (1 / D).sum(1, keepdims=True))) / D
        theta = theta + np.clip(step, -2, 2)
    p = 1 / (1 + np.exp(-theta))
    return theta, n * p * (1 - p) + ia2


def draw(theta, D, prior, rng, size):
    """`size` random draws from the beliefs, shape (size, tests, headlines), incl. the shared base."""
    k = _kappa(prior, theta.shape[1])
    shared = np.sqrt(k / (1 - k * (1 / D).sum(1, keepdims=True)))
    z = rng.standard_normal((size,) + theta.shape, dtype=np.float32)
    z0 = rng.standard_normal((size, theta.shape[0], 1), dtype=np.float32)
    return theta + z / np.sqrt(D) + z0 * shared / D


def chance_best(theta, D, prior, rng, size):
    """Chance that each headline is the best one, from `size` draws."""
    best = draw(theta, D, prior, rng, size).argmax(2)
    return np.stack([(best == j).mean(0) for j in range(theta.shape[1])], axis=1)


# ---------------------------------------------------------------- policies (how to split traffic)


def run_policy(kind, rate, visitors, rng, prior=None, start=None, ship_after=None, updates=50, draws=50,
               shape=None):
    """
    Play one policy on many simulated tests at once.
      rate      true click rates, (tests, headlines); hidden from the policy
      visitors  visitors in each test, (tests,)
      kind      "equal"      normal A/B test: equal split until the end
                "ship"       equal split for the first `ship_after` share, then only the leader
                "thompson"   the bandit (needs prior and start)
                "pick"       no test: everyone sees the picker's favorite (needs start)
                "oracle"     everyone sees the truly best headline (impossible; the upper limit)
      shape     optional (updates, tests, headlines) multiplier on rate, for rates that change in time
    Traffic comes in `updates` equal parts; the split can change after each part.
    Returns dict: clicks (expected clicks, so no extra luck in the score), n, c (what was observed)
    and final (the headline the method would keep after the test).
    """
    R, K = rate.shape
    n, c, clicks = np.zeros((R, K)), np.zeros((R, K)), np.zeros(R)
    edges = np.round(np.linspace(0, 1, updates + 1)[:, None] * visitors).astype(np.int64)
    theta = None
    rows = np.arange(R)
    start = np.zeros((R, K)) if start is None else start
    tie = rng.random((R, K)) * 1e-9                          # break exact ties at random
    for u in range(updates):
        size = edges[u + 1] - edges[u]
        now = rate if shape is None else rate * shape[u]
        if kind == "equal" or (kind == "ship" and u < round(ship_after * updates)):
            share = np.full((R, K), 1 / K)
        else:
            if kind == "ship":
                j = (c / np.maximum(n, 1) + tie).argmax(1) if u == round(ship_after * updates) else j
            elif kind == "pick":
                j = (start + tie).argmax(1)
            elif kind == "oracle":
                j = now.argmax(1)
            if kind == "thompson":
                theta, D = posterior(n, c, start, prior, theta, steps=8 if u == 0 else 3)
                share = chance_best(theta, D, prior, rng, draws)
            else:
                share = np.zeros((R, K))
                share[rows, j] = 1.0
        got = rng.multinomial(size, share)
        clicks += (got * now).sum(1)
        n += got
        c += rng.binomial(got, np.clip(now, 0, 1))
    if kind == "thompson":
        final = posterior(n, c, start, prior, theta, steps=5)[0].argmax(1)
    elif kind in ("pick", "oracle", "ship"):
        final = j
    else:
        final = (c / np.maximum(n, 1) + tie).argmax(1)
    return dict(clicks=clicks, n=n, c=c, final=final)


# ---------------------------------------------------------------- the tool


def load_prior(kind="text", path=PRIOR_PATH):
    """kind: "cold" (no picker), "text" (text model) or "embeddings"."""
    return Prior(**json.load(open(path))["priors"][kind])


def allocate(headlines, impressions, clicks, start="text", draws=20000, seed=0):
    """
    The tool: given the counts so far, how should the NEXT visitors be split?
    Returns a table: chance each headline is the best (= recommended share of the next visitors),
    expected click rate, and an 80% range for it.
    start: "text", "embeddings" or "cold" (ignore the picker).
    """
    headlines = [str(h).strip() for h in headlines]
    n, c = np.asarray(impressions, float), np.asarray(clicks, float)
    if len(headlines) < 2 or len(set(headlines)) < len(headlines) or not all(headlines):
        raise ValueError("Need at least 2 different, non-empty headlines.")
    if not (len(n) == len(c) == len(headlines)) or np.isnan(n).any() or np.isnan(c).any():
        raise ValueError("Every headline needs impressions and clicks (0 is fine before launch).")
    if (n < 0).any() or (c < 0).any() or (c > n).any():
        raise ValueError("Clicks must be between 0 and impressions.")
    prior = load_prior(start)
    s = np.zeros(len(headlines))
    if start != "cold":
        from .headlines import load_model
        from .picker import load_embed_model
        model = load_embed_model() if start == "embeddings" else load_model()
        s = picker_scores(pd.DataFrame(dict(test_id=0, headline=headlines)), model)
    rng = np.random.default_rng(seed)
    theta, D = posterior(n[None], c[None], prior.slope * s[None], prior, steps=25)
    x = draw(theta, D, prior, rng, draws)[:, 0, :]
    rate = 1 / (1 + np.exp(-x))
    share = np.bincount(x.argmax(1), minlength=len(headlines)) / draws
    lo, hi = np.quantile(rate, [0.1, 0.9], axis=0)
    return pd.DataFrame(dict(headline=headlines, impressions=n.astype(int), clicks=c.astype(int),
                             next_share=share, expected_rate=rate.mean(0), rate_lo=lo, rate_hi=hi,
                             picker_score=s))
