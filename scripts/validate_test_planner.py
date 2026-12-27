"""
Stage 7: can the synthetic population plan a test BEFORE launch? Checked on real ASOS tests.

For each ASOS experiment, we pretend it has not started yet. We use ONLY:
  - other experiments (their shopper populations, their effect sizes)    -> leave one experiment out
  - what a company knows before launch: the planned schedule (days), planned users, baseline buy rate
Then we compare the predictions with what really happened.

Three questions (all scored on real data):
  Q1 users:   how many users will we have by each day? (share of the final number)
  Q2 noise:   how noisy will the effect be on each day? (sets the smallest detectable effect)
  Q3 moves:   if we read the result early (10%, 25%, 50%, 75% of the test), how far can it still
              move by the end? Scored with an 80% range on the observed move.

Three methods, each a complete pipeline:
  Standard calculator    users arrive evenly (linear), buy rate constant, effect never changes
                         (what most power calculators assume)
  Past tests, no model   copy the median curve of past tests in relative time (t / T);
                         move range = noise range x a factor learned on past tests
  Synthetic population   re-run every past population (ABM) on the new schedule; move range from
                         noise + novelty/primacy fading (prior sizes learned on other tests)

Rules fixed before running on real data: see PREREGISTRATION_PRELAUNCH.json.

Run:  python scripts/validate_test_planner.py          (after backtest_abm_on_asos.py; about 5 minutes on 2 cores)
"""

import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.prelaunch import predict_schedule, member_curves, relative_se, mixture_halfwidth

OUT = Path("outputs")
LOOKS = [0.10, 0.25, 0.50, 0.75]
LEVEL = 0.80
Z80 = 1.2816
PARAMS = ["rate_shape", "rate_mean", "churn_a", "churn_b", "buy_prob", "inflow"]


def look_index(n, frac):
    """Index of the time point where we 'read' the result: first frac of points, at least 2 points."""
    return max(2, math.ceil(frac * n)) - 1


def load():
    clean = pd.read_parquet(OUT / "clean.parquet")
    keep = pd.read_csv(OUT / "series_summary.csv")
    keep = keep[keep.metric_id == 1]
    m1 = clean[(clean.metric_id == 1) & clean.experiment_id.isin(set(keep.experiment_id))]
    ctrl = (m1.groupby(["experiment_id", "time_since_start"])[["count_c", "mean_c"]].first().reset_index())
    controls = {e: (g.time_since_start.to_numpy(float), g.count_c.to_numpy(float), g.mean_c.to_numpy(float))
                for e, g in ctrl.groupby("experiment_id")}
    series = []
    for _, k in keep.iterrows():
        s = m1[(m1.experiment_id == k.experiment_id) & (m1.variant_id == k.variant_id)].sort_values("time_since_start")
        series.append(dict(experiment_id=k.experiment_id, variant_id=int(k.variant_id),
                           t=s.time_since_start.to_numpy(float), y=s.rel_effect.to_numpy(float),
                           se=s.rel_se.to_numpy(float),
                           planned_users=float(s.count_c.iloc[-1] + s.count_t.iloc[-1]),
                           baseline_rate=float(s.mean_c.iloc[-1])))
    shoppers = pd.read_csv(OUT / "shopper_params.csv").set_index("experiment_id")[PARAMS]
    taus = (pd.read_csv(OUT / "asos_backtest_predictions.csv").query("method == 'ABM (frozen)'")
            .set_index(["experiment_id", "variant_id"])[["tau_lift", "tau_boost"]])
    return controls, series, shoppers, taus


def simulate_library(args):
    """Re-run every OTHER experiment's population on this experiment's schedule (the slow part)."""
    e, times, library = args
    return e, [member_curves(times, s) for s in library]


def past_curves(controls, e, times):
    """Past tests, no model: other experiments' share curves, placed on relative time t / T."""
    rel = times / times[-1]
    U, R = [], []
    for o, (t, c, m) in controls.items():
        if o != e:
            U.append(np.interp(rel, t / t[-1], c / c[-1]))
            R.append(np.interp(rel, t / t[-1], m / m[-1]))
    return np.array(U), np.array(R)


def main():
    controls, series, shoppers, taus = load()
    exps = sorted(controls)
    print(f"{len(series)} metric-1 series from {len(exps)} experiments; "
          f"library = {len(shoppers)} past populations (minus the one held out)")
    jobs = [(e, controls[e][0], [shoppers.loc[o].to_dict() for o in shoppers.index if o != e]) for e in exps]
    with Pool() as pool:
        members = dict(pool.map(simulate_library, jobs))

    # ---------- Q1: users and buy rate over time, per experiment ----------
    exp_rows, past = [], {}
    for e in exps:
        t, c, m = controls[e]
        true_u, true_r = c / c[-1], m / m[-1]
        U, R = past_curves(controls, e, t)
        past[e] = (np.median(U, 0), np.median(R, 0), U, R)
        P = predict_schedule(t, None, 1.0, 0.5, 0.0, 0.0, looks=[], members=members[e])
        preds = {"Standard calculator": (t / t[-1], np.ones_like(t), None),
                 "Past tests, no model": (np.median(U, 0), np.median(R, 0), (np.quantile(U, .1, 0), np.quantile(U, .9, 0))),
                 "Synthetic population": (P["users_mid"], P["rate_mid"], (P["users_lo"], P["users_hi"]))}
        for method, (u, r, band) in preds.items():
            exp_rows.append(dict(
                experiment_id=e, method=method, days=t[-1], points=len(t),
                users_err=100 * np.mean(np.abs(u - true_u)), rate_err=100 * np.mean(np.abs(r - true_r)),
                users_band_cover=np.nan if band is None else np.mean((true_u >= band[0]) & (true_u <= band[1]))))
    E = pd.DataFrame(exp_rows)

    # ---------- Q2 + Q3: noise and moves, per series ----------
    raw = []
    for s in series:
        e = s["experiment_id"]
        t, n = s["t"], len(s["t"])
        assert np.allclose(t, controls[e][0]), "series and control must share the schedule"
        N, p = s["planned_users"], s["baseline_rate"]
        tl, tb = taus.loc[(e, s["variant_id"])]
        ks = [look_index(n, f) for f in LOOKS]
        P = predict_schedule(t, None, N, p, tl, tb, looks=ks, members=members[e])
        se_pred = {"Standard calculator": relative_se(t / t[-1], np.ones_like(t), N, p),
                   "Past tests, no model": relative_se(past[e][0], past[e][1], N, p),
                   "Synthetic population": P["se"]}
        for f, k in zip(LOOKS, ks):
            move = s["y"][-1] - s["y"][k]
            for method, se in se_pred.items():
                noise_sd = math.sqrt(max(se[k] ** 2 - se[-1] ** 2, 1e-16))
                raw.append(dict(experiment_id=e, variant_id=s["variant_id"], look=f, method=method,
                                se_err=100 * abs(math.log(se[k] / s["se"][k])),
                                move=move, noise_sd=noise_sd,
                                halfwidth=(Z80 * noise_sd if method == "Standard calculator" else
                                           P["move"][k] if method == "Synthetic population" else np.nan)))
    S = pd.DataFrame(raw)

    # Past tests, no model: factor learned on OTHER experiments, separately for each look
    past_rows = S.method == "Past tests, no model"
    ratio = (S.move.abs() / S.noise_sd)
    for i in S.index[past_rows]:
        other = past_rows & (S.look == S.at[i, "look"]) & (S.experiment_id != S.at[i, "experiment_id"])
        S.at[i, "halfwidth"] = np.quantile(ratio[other], LEVEL) * S.at[i, "noise_sd"]

    S["covered"] = S.move.abs() <= S.halfwidth
    S["width_pct"] = 100 * 2 * S.halfwidth
    S["interval_score_pct"] = S.width_pct + 100 * (2 / (1 - LEVEL)) * np.maximum(S.move.abs() - S.halfwidth, 0)
    E.to_csv(OUT / "planner_check_by_experiment.csv", index=False)
    S.to_csv(OUT / "planner_check_by_series.csv", index=False)
    report(E, S)
    plot(controls, series, members, past, taus, S)


def paired(df, col, a, b, units, label):
    """a minus b for each unit (experiment, or experiment + variant); bootstrap whole experiments.
    Negative = a is better (smaller)."""
    x = df[df.method == a].set_index(units)[col]
    y = df[df.method == b].set_index(units)[col]
    d = (x - y.loc[x.index]).rename("d").reset_index()
    groups = [g.d.to_numpy() for _, g in d.groupby("experiment_id")]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    wins = int((d.d < 0).sum())
    print(f"  {label}: {a} minus {b} = {d.d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); "
          f"better in {wins}/{len(d)} (p={binomtest(wins, len(d)).pvalue:.4f})")


def report(E, S):
    order = ["Standard calculator", "Past tests, no model", "Synthetic population"]
    print(f"\n=== Q1: users and buy rate over time ({E.experiment_id.nunique()} experiments, "
          "mean error in % of the final value) ===")
    q1 = E.groupby("method").agg(users_err_mean=("users_err", "mean"), users_err_median=("users_err", "median"),
                                 rate_err_mean=("rate_err", "mean"), rate_err_median=("rate_err", "median"),
                                 users_band_cover=("users_band_cover", "mean")).loc[order]
    print(q1.round(3).to_string())
    for col in ["users_err", "rate_err"]:
        for b in order[:2]:
            paired(E, col, "Synthetic population", b, ["experiment_id"], col.replace("_err", " error"))

    print("\n=== Q2: noise of the effect at each look (error of predicted se, in %) ===")
    q2 = S.groupby(["look", "method"]).se_err.median().unstack()[order]
    print(q2.round(1).to_string())
    for b in order[:2]:
        paired(S[S.look == 0.25], "se_err", "Synthetic population", b, ["experiment_id", "variant_id"],
               "noise error at 25% look")

    print("\n=== Q3: how far the effect still moves after an early read (80% ranges) ===")
    q3 = S.groupby(["look", "method"]).agg(coverage=("covered", "mean"), width_pct=("width_pct", "mean"),
                                           interval_score=("interval_score_pct", "mean")).unstack("method")
    print(q3.round(3).to_string())
    for b in order[:2]:
        for f in LOOKS:
            paired(S[S.look == f], "interval_score_pct", "Synthetic population", b,
                   ["experiment_id", "variant_id"], f"interval score at {int(100 * f)}% look")
    q1.to_csv(OUT / "planner_users_and_buy_rate.csv")
    q2.to_csv(OUT / "planner_effect_noise.csv")
    q3.stack("method", future_stack=True).to_csv(OUT / "planner_early_read_ranges.csv")


def plot(controls, series, members, past, taus, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Standard calculator": "#9aa0a6", "Past tests, no model": "#e6a23c", "Synthetic population": "#2a78d6"}
    # example: the longest experiment (shape differences are clearest)
    e = max(controls, key=lambda x: controls[x][0][-1])
    t, c, m = controls[e]
    P = predict_schedule(t, None, 1.0, 0.5, 0.0, 0.0, looks=[], members=members[e])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    ax = axes[0]
    ax.fill_between(t, 100 * P["users_lo"], 100 * P["users_hi"], color=colors["Synthetic population"], alpha=.15,
                    lw=0, label="synthetic population, 80% band")
    ax.plot(t, 100 * t / t[-1], color=colors["Standard calculator"], lw=2, ls="--", label="standard: linear")
    ax.plot(t, 100 * past[e][0], color=colors["Past tests, no model"], lw=2, label="past tests, no model")
    ax.plot(t, 100 * P["users_mid"], color=colors["Synthetic population"], lw=2, label="synthetic population")
    ax.plot(t, 100 * c / c[-1], color="black", lw=1.2, label="what really happened")
    ax.set(title=f"Q1. Users so far, test {e[:6]} ({t[-1]:.0f} days)", xlabel="day", ylabel="% of final users")
    ax.legend(fontsize=8, frameon=False)

    q = S.groupby(["look", "method"]).agg(cov=("covered", "mean"), score=("interval_score_pct", "mean")).reset_index()
    for ax, col, title, ylabel in [(axes[1], "cov", "Q3. Share of real moves inside the 80% range",
                                    "coverage (target 80%)"),
                                   (axes[2], "score", "Q3. Interval score (lower is better)", "% points")]:
        for method, g in q.groupby("method"):
            ax.plot(100 * g.look, (100 if col == "cov" else 1) * g[col], marker="o", lw=2,
                    color=colors[method], label=method)
        if col == "cov":
            ax.axhline(80, color="black", lw=.8, ls=":")
        ax.set(title=title, xlabel="read the result at this % of the test", ylabel=ylabel)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_prelaunch.png", dpi=130)
    print("\nSaved outputs/fig_prelaunch.png")


if __name__ == "__main__":
    main()
