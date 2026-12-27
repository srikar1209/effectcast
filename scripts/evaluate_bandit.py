"""
Stage 10, step 2 (locked test): how many more clicks does the bandit earn than a normal A/B test?

Rules frozen in PREREGISTRATION_BANDIT.json before this script first ran.

Holdout file (main test): picker and starting beliefs learned from exploratory + confirmatory.
  PRIMARY 1: Bandit + embedding picker vs Normal A/B test, extra clicks, full real traffic
  PRIMARY 2: Bandit + embedding picker vs Bandit, cold start (is the picker's head start worth it?)
Confirmatory file (second test, more tests, weaker picker): everything learned from exploratory only.
Secondary: vs Test then ship; text picker; less traffic; is the kept headline still right?;
  stress tests on the holdout (clicks fading, novelty, a useless picker, fewer updates, raw rates).
Each real test counts once. Uncertainty: bootstrap over tests.

Also saves the starting beliefs used by the tool: effectcast/bandit_prior.json

Run:  python scripts/evaluate_bandit.py       (after develop_bandit.py; about 15 minutes)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from effectcast.bandit import build_groups, picker_scores, learn_prior, PRIOR_PATH
from effectcast.headlines import load_packages, build_pairs, load_model
from effectcast.headlines_embed import load_embeddings
from effectcast.picker import load_embed_model
from evaluate_embedding_picker import train
from develop_bandit import (configs, out_of_fold_scores, as_blocks, true_rates, simulate, table,
                              DATA, OUT, TRAFFIC, REPS, UPDATES)

BEST, COLD, AB, SHIP = "Bandit + embedding picker", "Bandit, cold start", "Normal A/B test", "Test then ship"


def compare(D, a, b, label, value="lift"):
    """a minus b, each test counts once; 95% range from a bootstrap over tests."""
    W = D.pivot(index="test_id", columns="method", values=value)
    d = (W[a] - W[b]).to_numpy()
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)], [2.5, 97.5])
    print(f"  {label}: {a} minus {b} = {100 * d.mean():+.2f} points (95% CI {100 * lo:+.2f} to {100 * hi:+.2f}), "
          f"better in {100 * np.mean(d > 0):.0f}% of tests")
    return dict(label=label, a=a, b=b, value=value, diff=d.mean(), lo=lo, hi=hi, share_better=np.mean(d > 0),
                tests=len(d))


def realism(blocks, cold):
    """Do simulated tests look like the real ones? Spread between headlines compared with pure noise."""
    out = {}
    for name in ["real", "simulated"]:
        v = []
        for b in blocks:
            rng = np.random.default_rng(b["K"])
            n, c = b["n"], b["c"]
            if name == "simulated":
                n = np.repeat(b["n"], 5, 0)
                c = rng.binomial(n.astype(int), true_rates(b, cold, rng, 5))
            p = c.sum(1, keepdims=True) / n.sum(1, keepdims=True)
            v.append(((c - n * p) ** 2 / (n * p * (1 - p))).sum(1) / (b["K"] - 1))
        out[name] = float(np.concatenate(v).mean())
    return out


def run_file(name, groups, scores, priors, ship_after):
    blocks = as_blocks(groups, scores)
    print(f"\n=== {name}: {groups.test_id.nunique()} tests, {len(groups)} headlines, "
          f"{int(groups.impressions.sum()):,} visitors ===")
    r = realism(blocks, priors["cold"])
    print(f"  Realism: spread between headlines vs noise: real {r['real']:.2f}, simulated {r['simulated']:.2f}")
    tabs, comps = [], []
    for t in TRAFFIC:
        D = simulate(blocks, priors, ship_after, traffic=t, seed=1)
        T = table(D)
        tabs.append(T.assign(dataset=name, scenario="main", traffic=t).reset_index())
        print(f"\n  Traffic {int(100 * t)}% of the real test (all numbers in %):")
        print((100 * T).round(2).to_string())
        tag = "PRIMARY" if t == 1.0 and name == "Holdout" else "secondary"
        for b in [AB, COLD, SHIP]:
            comps.append(dict(dataset=name, scenario="main", traffic=t, **compare(
                D, BEST, b, tag if b != SHIP else "secondary")))
        comps.append(dict(dataset=name, scenario="main", traffic=t,
                          **compare(D, BEST, AB, "secondary, right headline kept", "kept_is_best")))
        comps.append(dict(dataset=name, scenario="main", traffic=t,
                          **compare(D, BEST, SHIP, "secondary, right headline kept", "kept_is_best")))
        if t == 1.0:
            D.to_csv(OUT / f"bandit_tests_by_method_{name.lower()}_tests.csv", index=False)
    return blocks, tabs, comps


def main():
    choice, cfg = json.load(open(OUT / "bandit_settings.json")), configs()
    lookup = load_embeddings()
    pk = {f: load_packages(DATA / f"{f}.csv") for f in ["exploratory", "confirmatory", "holdout"]}
    G = {f: build_groups(p) for f, p in pk.items()}
    pairs = {f: build_pairs(pk[f]) for f in ["exploratory", "confirmatory"]}

    def beliefs(groups, prs):
        oof = {k: out_of_fold_scores(groups, prs, k, cfg[k], lookup) for k in ["text", "emb"]}
        return {"cold": learn_prior(groups), **{k: learn_prior(groups, s) for k, s in oof.items()}}

    def show(p):
        for k, v in p.items():
            print(f"  {k:5s} base {v.base_mean:.2f} +/- {v.base_sd:.2f}, headlines differ by {v.arm_sd:.3f}, slope {v.slope:.3f}")

    # ---- holdout: shipped pickers (exploratory + confirmatory)
    both_g = pd.concat([G["exploratory"], G["confirmatory"]], ignore_index=True)
    both_p = pd.concat([pairs["exploratory"], pairs["confirmatory"]], ignore_index=True)
    priors = beliefs(both_g, both_p)
    print("Starting beliefs learned from exploratory + confirmatory:")
    show(priors)
    text, emb = load_model(), load_embed_model()
    emb.lookup = lookup
    H = G["holdout"]
    scores = {"text": picker_scores(H, text), "emb": picker_scores(H, emb)}
    blocks, tabs, comps = run_file("Holdout", H, scores, priors, choice["ship_after"])

    print("\n--- Stress tests (holdout, full traffic) ---")
    for sc, kw in {"clicks fade to half": dict(scenario="drift"), "novelty on a weaker headline": dict(scenario="novelty"),
                   "useless picker (shuffled)": dict(scenario="shuffled"), "only 10 updates": dict(updates=10),
                   "raw click rates as truth": dict(raw=True)}.items():
        D = simulate(blocks, priors, choice["ship_after"], seed=1, **kw)
        T = table(D)
        tabs.append(T.assign(dataset="Holdout", scenario=sc, traffic=1.0).reset_index())
        print(f"\n  {sc}:")
        print((100 * T[["extra_clicks", "kept_is_best", "share_of_possible"]]).round(2).to_string())
        for b in [AB, COLD, SHIP]:
            comps.append(dict(dataset="Holdout", scenario=sc, traffic=1.0, **compare(D, BEST, b, "stress")))

    # ---- confirmatory: everything learned from exploratory only
    p1 = beliefs(G["exploratory"], pairs["exploratory"])
    print("\nStarting beliefs learned from exploratory only:")
    show(p1)
    C = G["confirmatory"]
    s1 = {k: picker_scores(C, train(k, cfg[k], lookup, pairs["exploratory"], cfg[k]["scale"])) for k in ["text", "emb"]}
    _, t2, c2 = run_file("Confirmatory", C, s1, p1, choice["ship_after"])

    pd.concat(tabs + t2).to_csv(OUT / "bandit_results.csv", index=False)
    pd.DataFrame(comps + c2).to_csv(OUT / "bandit_comparisons.csv", index=False)
    names = {"cold": "cold", "text": "text", "emb": "embeddings"}
    json.dump(dict(priors={names[k]: v.to_dict() for k, v in priors.items()},
                   meta=dict(trained_on="Upworthy exploratory + confirmatory files", tests=int(both_g.test_id.nunique()),
                             reps=REPS, updates=UPDATES)), open(PRIOR_PATH, "w"), indent=2)
    print(f"\nSaved {PRIOR_PATH.name}")


if __name__ == "__main__":
    main()
