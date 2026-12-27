"""
Stage 10, step 1 (development): build the bandit simulation using ONLY the exploratory file.

  1. Out-of-fold picker scores (5 folds, tests kept together): every test is scored by a picker
     that never saw it, as in real life.
  2. Learn the bandit's starting beliefs (cold and warm) from those tests.
  3. Tune the strongest simple competitor, "test then ship": what share of traffic to test on?
  4. Look at how everything behaves. Then freeze.

How the simulated truth is made (same code for the later locked test):
  We cannot replay a different traffic split on real visitors, so we need click rates to simulate.
  Raw click rates exaggerate differences (noise). So for every real test we take the beliefs about
  its true rates given ALL its real clicks (cold prior, the picker is NOT used), and draw the
  "true" rates from them, 20 times per test. The picker gets no help from this step.

Run:  python scripts/develop_bandit.py       (after embed_headlines.py; about 5 minutes)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from effectcast.bandit import build_groups, picker_scores, learn_prior, posterior, draw, run_policy
from effectcast.headlines import load_packages, build_pairs
from effectcast.headlines_embed import load_embeddings
from evaluate_embedding_picker import train

DATA, OUT = Path("data/upworthy"), Path("outputs")
REPS = 20                     # simulated copies of each real test
UPDATES = 50                  # the split can change 50 times during a test
TRAFFIC = [0.10, 0.25, 0.50, 1.00]     # share of the test's real traffic


def configs():
    text = json.load(open(OUT / "headline_picker_settings.json"))
    emb = json.load(open(OUT / "embedding_picker_settings.json"))
    return {"text": text, "emb": emb}


def out_of_fold_scores(groups, pairs, kind, cfg, lookup, folds=5):
    """Score each test with a picker trained on the other folds only."""
    s = np.full(len(groups), np.nan)
    for tr, te in GroupKFold(folds).split(groups, groups=groups.test_id):
        test_ids = set(groups.test_id.iloc[te])
        m = train(kind, cfg, lookup, pairs[~pairs.test_id.isin(test_ids)], cfg["scale"])
        s[te] = picker_scores(groups.iloc[te], m)
    return s


def as_blocks(groups, scores):
    """Split tests by number of headlines, so each block is a plain (tests, headlines) table."""
    blocks = []
    for K, g in groups.assign(**scores).groupby("K"):
        g = g.sort_values(["test_id"], kind="stable")
        shape = (-1, K)
        blocks.append(dict(K=K, test_id=g.test_id.to_numpy().reshape(shape)[:, 0],
                           n=g.impressions.to_numpy(float).reshape(shape),
                           c=g.clicks.to_numpy(float).reshape(shape),
                           **{k: g[k].to_numpy(float).reshape(shape) for k in scores}))
    return blocks


def true_rates(block, cold, rng, reps, raw=False):
    """`reps` plausible sets of true click rates per real test, given its real data (no picker)."""
    if raw:                                             # sensitivity: treat observed rates as true
        r = block["c"] / block["n"]
        return np.repeat(r, reps, axis=0)
    theta, D = posterior(block["n"], block["c"], np.zeros_like(block["n"]), cold, steps=25)
    x = draw(theta, D, cold, rng, reps)                 # (reps, tests, headlines)
    return 1 / (1 + np.exp(-np.swapaxes(x, 0, 1).reshape(-1, block["K"])))


def simulate(blocks, priors, ship_after, traffic=1.0, reps=REPS, updates=UPDATES, raw=False, scenario=None,
             only=None, seed=0):
    """
    Run every method on every test. Returns one row per (test, method), averaged over `reps`.
    priors: dict with "cold", "text", "emb" (starting beliefs).
    scenario: None, "drift" (all click rates fall to half by the end), "novelty" (one random headline
    that is NOT the best starts +30% and the boost fades), "shuffled" (picker scores shuffled).
    """
    rows = []
    for b in blocks:
        rng = np.random.default_rng([seed, b["K"]])
        rate = true_rates(b, priors["cold"], rng, reps, raw)
        R, K = rate.shape
        visitors = np.repeat(np.round(b["n"].sum(1) * traffic), reps).astype(np.int64)
        s = {k: np.repeat(b[k], reps, axis=0) for k in ["text", "emb"]}
        if scenario == "shuffled":
            order = rng.random((R, K)).argsort(1)
            s = {k: np.take_along_axis(v, order, 1) for k, v in s.items()}
        time = (np.arange(updates) + 0.5) / updates
        shape = None
        if scenario == "drift":
            shape = np.broadcast_to((1 - 0.5 * time)[:, None, None], (updates, 1, 1))
        if scenario == "novelty":
            other = np.where(rate == rate.max(1, keepdims=True), -1.0, rng.random((R, K))).argmax(1)
            bump = np.zeros((R, K))
            bump[np.arange(R), other] = 1.0
            shape = 1 + 0.30 * np.exp(-time / 0.2)[:, None, None] * bump
        methods = {
            "Normal A/B test": dict(kind="equal"),
            "Test then ship": dict(kind="ship", ship_after=ship_after),
            "Picker only (no test)": dict(kind="pick", start=s["emb"]),
            "Bandit, cold start": dict(kind="thompson", prior=priors["cold"]),
            "Bandit + text picker": dict(kind="thompson", prior=priors["text"], start=priors["text"].slope * s["text"]),
            "Bandit + embedding picker": dict(kind="thompson", prior=priors["emb"], start=priors["emb"].slope * s["emb"]),
            "Best possible": dict(kind="oracle"),
        }
        best = rate.max(1)
        for name, kw in methods.items():
            if only and name not in only:
                continue
            r = run_policy(rate=rate, visitors=visitors, rng=np.random.default_rng([seed, K, 7]), shape=shape,
                           updates=updates, **kw)
            kept = rate[np.arange(R), r["final"]]
            rows.append(pd.DataFrame(dict(
                test_id=b["test_id"], K=K, method=name, visitors=visitors[::reps],
                clicks=r["clicks"].reshape(-1, reps).mean(1),
                kept_vs_best=(kept / best).reshape(-1, reps).mean(1),
                kept_is_best=(kept == best).reshape(-1, reps).mean(1),
                leader_share=(r["n"].max(1) / r["n"].sum(1)).reshape(-1, reps).mean(1))))
    D = pd.concat(rows, ignore_index=True)
    base = D[D.method == "Normal A/B test"].set_index("test_id").clicks
    D["lift"] = D.clicks / D.test_id.map(base).to_numpy() - 1          # extra clicks vs a normal A/B test
    return D


def table(D):
    T = D.groupby("method", sort=False).agg(extra_clicks=("lift", "mean"), kept_is_best=("kept_is_best", "mean"),
                                            kept_vs_best=("kept_vs_best", "mean"), leader_share=("leader_share", "mean"))
    T["share_of_possible"] = T.extra_clicks / T.extra_clicks["Best possible"] if "Best possible" in T.index else np.nan
    return T


def main():
    pk = load_packages(DATA / "exploratory.csv")
    groups, pairs = build_groups(pk), build_pairs(pk)
    lookup, cfg = load_embeddings(), configs()
    print(f"Exploratory: {groups.test_id.nunique()} tests with 2+ headlines on one image")
    scores = {k: out_of_fold_scores(groups, pairs, k, cfg[k], lookup) for k in ["text", "emb"]}
    priors = {"cold": learn_prior(groups), **{k: learn_prior(groups, s) for k, s in scores.items()}}
    for k, p in priors.items():
        print(f"  {k:5s} base {p.base_mean:.2f} +/- {p.base_sd:.2f}, headlines differ by {p.arm_sd:.3f}, slope {p.slope:.3f}")
    print(f"  The picker explains {100 * (1 - (priors['emb'].arm_sd / priors['cold'].arm_sd) ** 2):.0f}% of the "
          f"true difference between headlines (text only: {100 * (1 - (priors['text'].arm_sd / priors['cold'].arm_sd) ** 2):.0f}%)")
    blocks = as_blocks(groups, scores)

    # tune the simple competitor fairly: best testing share, averaged over the four traffic sizes
    shares = [0.10, 0.20, 0.30, 0.40, 0.50]
    ship = {f: np.mean([simulate(blocks, priors, f, traffic=t, reps=5, only=["Normal A/B test", "Test then ship"])
                        .query("method == 'Test then ship'").lift.mean() for t in TRAFFIC]) for f in shares}
    best = max(ship, key=ship.get)
    print("\nTest then ship, extra clicks by testing share:", {f: f"{100 * v:.2f}%" for f, v in ship.items()}, "-> use", best)

    for t in TRAFFIC:
        print(f"\nTraffic {int(100 * t)}% of the real test:")
        print((100 * table(simulate(blocks, priors, best, traffic=t))).round(2).to_string())
    json.dump(dict(ship_after=best, reps=REPS, updates=UPDATES, traffic=TRAFFIC),
              open(OUT / "bandit_settings.json", "w"), indent=2)


if __name__ == "__main__":
    main()
