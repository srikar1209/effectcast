"""
Stage 7 extra check (EXPLORATORY: added AFTER seeing the pre-registered Stage 7 results).

Pre-registered result: the synthetic population ties with "Past tests, no model" when past tests
look like the new test. The reason to use an ABM is a NEW situation. So here we make the
situation new on purpose: the new test's length is unlike all past tests.

  Split the 67 experiments at the median length. A SHORT test is planned using only LONG past tests,
  and a LONG test using only SHORT past tests.
  - Past tests, no model: stretches or squeezes the past curves to the new length (relative time)
  - Synthetic population: re-runs the past shoppers on the new schedule in real days

Same scoring as validate_test_planner.py (Q1 users and buy rate; Q3 moves after an early read).

Run:  python scripts/check_planner_new_lengths.py      (after validate_test_planner.py)
"""

import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from effectcast.prelaunch import predict_schedule, member_curves, relative_se
from validate_test_planner import load, look_index, paired, LOOKS, LEVEL, Z80

OUT = Path("outputs")


def simulate(args):
    e, times, library = args
    return e, [member_curves(times, s) for s in library]


def main():
    controls, series, shoppers, taus = load()
    exps = sorted(controls)
    days = {e: controls[e][0][-1] for e in exps}
    cut = np.median(list(days.values()))
    long_ = {e for e in exps if days[e] > cut}
    other = {e: sorted((set(exps) - long_) if e in long_ else long_) for e in exps}
    print(f"Split at {cut:.0f} days: {len(long_)} long, {len(exps) - len(long_)} short experiments")
    with Pool() as pool:
        members = dict(pool.map(simulate, [(e, controls[e][0], [shoppers.loc[o].to_dict() for o in other[e]])
                                           for e in exps]))

    rows, past = [], {}
    for e in exps:
        t, c, m = controls[e]
        rel = t / t[-1]
        U = np.array([np.interp(rel, controls[o][0] / controls[o][0][-1], controls[o][1] / controls[o][1][-1])
                      for o in other[e]])
        R = np.array([np.interp(rel, controls[o][0] / controls[o][0][-1], controls[o][2] / controls[o][2][-1])
                      for o in other[e]])
        past[e] = (np.median(U, 0), np.median(R, 0))
        P = predict_schedule(t, None, 1.0, 0.5, 0.0, 0.0, looks=[], members=members[e])
        for method, (u, r) in {"Standard calculator": (rel, np.ones_like(t)),
                               "Past tests, no model": past[e],
                               "Synthetic population": (P["users_mid"], P["rate_mid"])}.items():
            rows.append(dict(experiment_id=e, group="long" if e in long_ else "short", method=method,
                             users_err=100 * np.mean(np.abs(u - c / c[-1])),
                             rate_err=100 * np.mean(np.abs(r - m / m[-1]))))
    E = pd.DataFrame(rows)

    raw = []
    for s in series:
        e, t = s["experiment_id"], s["t"]
        N, p = s["planned_users"], s["baseline_rate"]
        tl, tb = taus.loc[(e, s["variant_id"])]
        ks = [look_index(len(t), f) for f in LOOKS]
        P = predict_schedule(t, None, N, p, tl, tb, looks=ks, members=members[e])
        ses = {"Standard calculator": relative_se(t / t[-1], np.ones_like(t), N, p),
               "Past tests, no model": relative_se(past[e][0], past[e][1], N, p),
               "Synthetic population": P["se"]}
        for f, k in zip(LOOKS, ks):
            for method, se in ses.items():
                sd = math.sqrt(max(se[k] ** 2 - se[-1] ** 2, 1e-16))
                raw.append(dict(experiment_id=e, variant_id=s["variant_id"], look=f, method=method,
                                move=s["y"][-1] - s["y"][k], noise_sd=sd,
                                halfwidth=Z80 * sd if method == "Standard calculator" else
                                P["move"][k] if method == "Synthetic population" else np.nan))
    S = pd.DataFrame(raw)
    pr = S.method == "Past tests, no model"
    ratio = S.move.abs() / S.noise_sd
    for i in S.index[pr]:
        o = pr & (S.look == S.at[i, "look"]) & S.experiment_id.isin(other[S.at[i, "experiment_id"]])
        S.at[i, "halfwidth"] = np.quantile(ratio[o], LEVEL) * S.at[i, "noise_sd"]
    S["covered"] = S.move.abs() <= S.halfwidth
    S["interval_score_pct"] = 100 * 2 * S.halfwidth + 100 * (2 / (1 - LEVEL)) * np.maximum(S.move.abs() - S.halfwidth, 0)

    order = ["Standard calculator", "Past tests, no model", "Synthetic population"]
    print("\n=== Q1 when the new test's length is unlike past tests (mean error, % of final) ===")
    print(E.groupby("method")[["users_err", "rate_err"]].mean().loc[order].round(2).to_string())
    print(E.groupby(["group", "method"])[["users_err", "rate_err"]].mean().round(2).to_string())
    for col in ["users_err", "rate_err"]:
        for b in order[:2]:
            paired(E, col, "Synthetic population", b, ["experiment_id"], col.replace("_err", " error"))
    print("\n=== Q3 (moves after an early read) ===")
    q3 = S.groupby(["look", "method"]).agg(coverage=("covered", "mean"),
                                           interval_score=("interval_score_pct", "mean")).unstack("method")
    print(q3.round(3).to_string())
    for b in order[:2]:
        paired(S[S.look == 0.25], "interval_score_pct", "Synthetic population", b,
               ["experiment_id", "variant_id"], "interval score at 25% look")
    E.to_csv(OUT / "planner_new_lengths_by_experiment.csv", index=False)
    E.groupby("method")[["users_err", "rate_err"]].mean().loc[order].to_csv(OUT / "planner_new_lengths_summary.csv")
    q3.stack("method", future_stack=True).to_csv(OUT / "planner_new_lengths_early_read_ranges.csv")


if __name__ == "__main__":
    main()
