"""
Stage 1: load the ASOS data, check it, clean it, and measure how much effects drift.

Run:  python explore_asos_data.py path/to/asos_digital_experiments_dataset.parquet

Outputs (in ./outputs):
  - srm_check.csv        one row per test-variant, with the SRM result
  - series_summary.csv   one row per test-variant-metric, with early and final effects
  - clean.parquet        cleaned data with effect columns added
  - fig_effect_paths.png effect over time, one panel per metric
  - fig_early_vs_final.png  early effect vs final effect
"""

import sys
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

# ---------- settings (decided before looking at results) ----------
SRM_P = 0.001          # p-value below this = sample ratio mismatch
EARLY_FRAC = 0.25      # "short test" = first 25% of time points
MIN_EARLY_POINTS = 4   # need at least this many early points to fit anything
KEYS = ["experiment_id", "variant_id", "metric_id"]  # one "series" = one test, one variant, one metric

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)


def load(path):
    """Read the file and sort each series by time."""
    df = pd.read_parquet(path)
    return df.sort_values(KEYS + ["time_since_start"]).reset_index(drop=True)


def check_cumulative(df):
    """
    If the data is cumulative, the number of users can only go up over time.
    We check this for every series. We also check if the control mean grows,
    which tells us each user's value keeps adding up (e.g. total spend so far).
    """
    g = df.groupby(KEYS)
    count_up = g["count_c"].apply(lambda s: (s.diff().dropna() >= 0).all())
    mean_up = g["mean_c"].apply(lambda s: s.iloc[-1] >= s.iloc[0])
    print(f"Series where control count never goes down: {count_up.mean():.1%}")
    print(f"Series where control mean ends higher than it starts: {mean_up.mean():.1%}")
    return count_up


def add_effects(df):
    """
    Treatment effect at each time point.
    - abs_effect: mean_t - mean_c
    - se: standard error of that difference = sqrt(var_t/n_t + var_c/n_c)
    - rel_effect: abs_effect / mean_c  (relative lift, so tests can be compared)
    """
    df = df.copy()
    df["abs_effect"] = df["mean_t"] - df["mean_c"]
    df["se"] = np.sqrt(df["variance_t"] / df["count_t"] + df["variance_c"] / df["count_c"])
    df["rel_effect"] = df["abs_effect"] / df["mean_c"]
    df["rel_se"] = df["se"] / df["mean_c"].abs()
    return df


def srm_check(df):
    """
    Sample Ratio Mismatch: did treatment and control get the split we expect?
    Counts are cumulative, so we use the last time point of each test-variant.
    We test against 50/50 with a chi-square test, but also save the ratio,
    because some tests may have been designed with a different split.
    """
    last = (df.sort_values("time_since_start")
              .groupby(["experiment_id", "variant_id"]).tail(1)
              .groupby(["experiment_id", "variant_id"])[["count_c", "count_t"]].max()
              .reset_index())
    pvals = []
    for _, r in last.iterrows():
        n_c, n_t = r["count_c"], r["count_t"]
        if n_c + n_t == 0:
            pvals.append(np.nan)
            continue
        expected = [(n_c + n_t) / 2] * 2
        pvals.append(stats.chisquare([n_c, n_t], expected).pvalue)
    last["ratio_t_over_c"] = last["count_t"] / last["count_c"]
    last["srm_p"] = pvals
    last["srm_flag"] = last["srm_p"] < SRM_P
    return last


def summarize_series(df):
    """
    For each series: find the early point (end of the first 25%) and the final point.
    Drift in noise units:
      For nested cumulative estimates, Var(early - final) is about Var(early) - Var(final),
      because the final estimate already contains the early users.
      z_drift = (final - early) / sqrt(se_early^2 - se_final^2)
    |z_drift| > 2 means the effect moved more than noise would explain.
    """
    rows = []
    for key, s in df.groupby(KEYS):
        s = s.dropna(subset=["abs_effect", "se"])
        s = s[s["se"] > 0]
        n = len(s)
        if n == 0:
            continue
        k = max(1, math.ceil(EARLY_FRAC * n))  # number of early points
        early, final = s.iloc[k - 1], s.iloc[-1]
        var_diff = early["se"] ** 2 - final["se"] ** 2
        z_drift = (final["abs_effect"] - early["abs_effect"]) / math.sqrt(var_diff) if var_diff > 0 else np.nan
        rows.append({
            "experiment_id": key[0], "variant_id": key[1], "metric_id": key[2],
            "n_points": n, "n_early": k, "days": final["time_since_start"],
            "early_rel": early["rel_effect"], "final_rel": final["rel_effect"],
            "early_z": early["abs_effect"] / early["se"], "final_z": final["abs_effect"] / final["se"],
            "z_drift": z_drift,
            "sign_flip": np.sign(early["abs_effect"]) != np.sign(final["abs_effect"]),
        })
    return pd.DataFrame(rows)


def plot_paths(df, summary):
    """Relative effect over time (time scaled 0 to 1), one panel per metric."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    keep = summary.set_index(KEYS).index
    for m, ax in zip([1, 2, 3, 4], axes.flat):
        sub = df[df["metric_id"] == m]
        for key, s in sub.groupby(KEYS):
            if key not in keep:
                continue
            t = s["time_since_start"] / s["time_since_start"].max()
            ax.plot(t, 100 * s["rel_effect"], color="#2a78d6", alpha=0.25, lw=1)
        ax.axvline(EARLY_FRAC, color="#52514e", ls="--", lw=1)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_ylim(-10, 10)
        ax.set_title(f"Metric {m}")
        ax.set_ylabel("Relative effect (%)")
    for ax in axes[1]:
        ax.set_xlabel("Share of test elapsed (dashed line = 25%)")
    fig.suptitle("Treatment effect over time, every clean test (y clipped to ±10%)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_effect_paths.png", dpi=130)


def plot_early_vs_final(summary):
    """If effects never drifted, all points would sit on the diagonal."""
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100"}
    for m, s in summary.groupby("metric_id"):
        ax.scatter(100 * s["early_rel"], 100 * s["final_rel"], s=18, color=colors[m], label=f"Metric {m}")
    lim = 6
    ax.plot([-lim, lim], [-lim, lim], color="#52514e", ls="--", lw=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Effect at 25% of the test (%)")
    ax.set_ylabel("Effect at the end of the test (%)")
    ax.set_title("Early vs final effect (diagonal = no drift)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_early_vs_final.png", dpi=130)


def main(path):
    df = load(path)
    print(f"Rows: {len(df):,} | tests: {df.experiment_id.nunique()} | "
          f"test-variants: {df.groupby(['experiment_id','variant_id']).ngroups} | series: {df.groupby(KEYS).ngroups}")

    print("\n--- 1. Cumulative check ---")
    check_cumulative(df)

    print("\n--- 2. SRM check ---")
    srm = srm_check(df)
    srm.to_csv(OUT / "srm_check.csv", index=False)
    print(f"Treatment/control ratio: median {srm.ratio_t_over_c.median():.3f}, "
          f"10th pct {srm.ratio_t_over_c.quantile(.1):.3f}, 90th pct {srm.ratio_t_over_c.quantile(.9):.3f}")
    print(f"Flagged (p < {SRM_P}): {srm.srm_flag.sum()} of {len(srm)} test-variants")

    print("\n--- 3. Clean ---")
    df = add_effects(df)
    before = df.groupby(KEYS).ngroups
    bad = srm.loc[srm.srm_flag, ["experiment_id", "variant_id"]]
    df = df.merge(bad.assign(drop=True), how="left", on=["experiment_id", "variant_id"])
    df = df[df["drop"].isna()].drop(columns="drop")
    df = df[(df.count_c > 0) & (df.count_t > 0) & df.se.notna() & (df.se > 0) & (df.mean_c != 0)]
    summary = summarize_series(df)
    summary = summary[summary.n_early >= MIN_EARLY_POINTS]
    print(f"Series: {before} before, {len(summary)} after cleaning (SRM, missing values, >= {MIN_EARLY_POINTS} early points)")
    print(f"Tests left: {summary.experiment_id.nunique()}")
    df.to_parquet(OUT / "clean.parquet")
    summary.to_csv(OUT / "series_summary.csv", index=False)

    print("\n--- 4. Go / no-go: do effects drift after the first 25%? ---")
    z = summary.z_drift.abs()
    print(f"Median |drift| in noise units: {z.median():.2f}")
    print(f"Series with |drift| > 2 (more than noise): {(z > 2).mean():.1%}")
    print(f"Series where the sign flips between 25% and the end: {summary.sign_flip.mean():.1%}")
    sig_final = summary.final_z.abs() > 1.96
    print(f"Series significant at the end: {sig_final.mean():.1%}")
    print(f"Median test length: {summary.days.median():.1f} days, median points: {summary.n_points.median():.0f}")

    plot_paths(df, summary)
    plot_early_vs_final(summary)
    print(f"\nSaved outputs to {OUT.resolve()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "asos_digital_experiments_dataset.parquet")
