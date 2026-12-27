"""
Stage 3 (part 3): fake A/B tests where we KNOW the true final effect.

They are "semi-synthetic": built on REAL ASOS control groups (real traffic, real buy rates,
real noise level), with a treatment effect path that WE choose. So the answer is known.

Four families, 100 tests each. Only A and D come from our own ABM, so the ABM can't win
just because it made the data (the "inverse crime"):
  A  ABM novelty:   ABM with a boost in the same direction as the lift (effect fades)
  B  other shapes:  smooth switch, straight-line trend, or sudden step (NOT from the ABM)
  C  no drift:      the effect is the same from start to end
  D  ABM primacy:   ABM with a boost against the lift (effect grows)

Noise: the treatment curve gets random noise of the same size real tests have.
Because the data is cumulative, the noise is cumulative too (a random walk divided by users).

Outputs:
  outputs/shopper_params.csv   shopper numbers fitted to each real control group
  outputs/fake_tests.parquet   fake tests, in the same columns as the ASOS data
  outputs/fake_truth.csv       the true (noise-free) final effect of each fake test
  outputs/fig_fake_examples.png

Run:  python scripts/make_fake_tests.py
"""

import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from effectcast.abm import simulate_test
from check_shopper_rules import MODELS, fit
from learn_from_past_tests import load_jobs

OUT = Path("outputs")
N_PER_FAMILY = 100
SEED = 2026
MODEL = "new rules + arrivals"


def fit_shoppers(job):
    e, t, c, m = job
    z = fit(MODEL, t, c, m)
    return dict(experiment_id=e, **MODELS[MODEL][1](np.asarray(z)))


def effect_path(family, t, shopper, rng):
    """Return the TRUE relative effect at every time point, plus a description."""
    T = t[-1]
    if family in ("A", "D"):
        lift = rng.uniform(-0.006, 0.006)             # sized to match real ASOS effects (median 0.2%)
        size = rng.uniform(0.002, 0.015)
        sign = np.sign(lift) if family == "A" else -np.sign(lift)   # A: novelty, D: primacy
        boost, fade = sign * size, math.exp(rng.uniform(math.log(1), math.log(20)))
        eff = simulate_test(t, shopper, lift, boost, fade)[3]
        return eff, f"lift={lift:+.3f} boost={boost:+.3f} fade={fade:.1f}d"
    final = rng.uniform(-0.01, 0.01)
    if family == "C":
        return np.full_like(t, final), "constant"
    start = final + rng.choice([-1, 1]) * rng.uniform(0.002, 0.012)
    shape = rng.choice(["switch", "trend", "step"])
    if shape == "switch":                                   # smooth change around day t0
        t0, w = rng.uniform(0.1, 0.6) * T, rng.uniform(0.5, 3)
        eff = final + (start - final) / (1 + np.exp((t - t0) / w))
    elif shape == "trend":                                  # straight line from start to final
        eff = start + (final - start) * t / T
    else:                                                   # sudden jump on day t0
        t0 = rng.uniform(0.1, 0.6) * T
        eff = np.where(t < t0, start, final)
    return eff, shape


def cumulative_noise(n, p, rng):
    """
    Noise of a cumulative difference in means.
    Each new user adds variance p(1-p) to each group; the difference of two groups doubles it.
    noise(t) = (running sum of new users' noise) / users so far.
    """
    new_users = np.diff(np.concatenate([[0], n]))
    steps = rng.normal(0, np.sqrt(np.maximum(new_users, 1) * 2 * p * (1 - p)))
    return np.cumsum(steps) / n


def main():
    rng = np.random.default_rng(SEED)
    jobs = load_jobs()
    if (OUT / "shopper_params.csv").exists():
        params = pd.read_csv(OUT / "shopper_params.csv")
    else:
        print(f"Fitting shopper numbers to {len(jobs)} real control groups...")
        with Pool() as pool:
            params = pd.DataFrame(pool.map(fit_shoppers, jobs))
        params.to_csv(OUT / "shopper_params.csv", index=False)
    pmap = params.set_index("experiment_id").to_dict("index")
    job_map = {j[0]: j for j in jobs}

    rows, truth = [], []
    for family in "ABCD":
        for i in range(N_PER_FAMILY):
            base = rng.choice(list(job_map))                # a random REAL control group
            _, t, n, p = job_map[base]
            eff, desc = effect_path(family, t, pmap[base], rng)
            mean_t = p * (1 + eff) + cumulative_noise(n, p, rng)
            fid = f"fake_{family}_{i:03d}"
            for k in range(len(t)):
                rows.append(dict(experiment_id=fid, variant_id=1, metric_id=1, time_since_start=t[k],
                                 count_c=n[k], mean_c=p[k], variance_c=p[k] * (1 - p[k]),
                                 count_t=n[k], mean_t=mean_t[k],
                                 variance_t=mean_t[k] * (1 - mean_t[k])))
            truth.append(dict(experiment_id=fid, family=family, based_on=base, description=desc,
                              true_final_effect=eff[-1], true_early_effect=eff[max(4, math.ceil(.25 * len(t))) - 1]))
    fake = pd.DataFrame(rows)
    truth = pd.DataFrame(truth)
    fake.to_parquet(OUT / "fake_tests.parquet")
    truth.to_csv(OUT / "fake_truth.csv", index=False)

    truth["drift"] = truth.true_final_effect - truth.true_early_effect
    print(truth.groupby("family").agg(tests=("experiment_id", "size"),
                                      median_final_pct=("true_final_effect", lambda s: 100 * s.abs().median()),
                                      median_drift_pct=("drift", lambda s: 100 * s.abs().median())).round(2))
    plot_examples(fake, truth)


def plot_examples(fake, truth):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"A": "A: ABM novelty", "B": "B: other shapes", "C": "C: no drift", "D": "D: ABM primacy"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, fam in zip(axes, "ABCD"):
        fid = truth[truth.family == fam].experiment_id.iloc[0]
        s = fake[fake.experiment_id == fid]
        tt = s.time_since_start
        ax.plot(tt, 100 * (s.mean_t / s.mean_c - 1), color="#2a78d6", lw=1, label="observed (with noise)")
        row = truth[truth.experiment_id == fid].iloc[0]
        ax.axhline(100 * row.true_final_effect, color="#eb6834", ls="--", lw=1.5, label="true final effect")
        ax.axhline(0, color="#52514e", lw=0.6)
        ax.set_title(names[fam]); ax.set_xlabel("Days")
    axes[0].set_ylabel("Relative effect (%)"); axes[0].legend(fontsize=8)
    fig.suptitle("One fake test from each family (the answer is known)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_fake_examples.png", dpi=130)


if __name__ == "__main__":
    main()
