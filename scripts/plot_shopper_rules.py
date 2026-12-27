"""
Stage 3 chart: one real control group, forecast from its first 25% by the new rules, the old rules,
and a simple power-law curve. (First drawn by a one-off command on Stage 3; now scripted.)

Run after check_shopper_rules.py:  python scripts/plot_shopper_rules.py
"""

import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_shopper_rules as d

OUT = Path("outputs")
COLORS = {"new rules": "#2a78d6", "old rules": "#eb6834"}


def main():
    res = pd.read_csv(OUT / "shopper_rule_check.csv")
    eid = res.sort_values("n_points").iloc[len(res) // 2].experiment_id      # a typical-length test
    clean = pd.read_parquet(OUT / "clean.parquet")
    g = (clean[(clean.metric_id == 1) & (clean.experiment_id == eid)]
         .groupby("time_since_start")[["count_c", "mean_c"]].first().reset_index())
    t, c, m = g.time_since_start.values, g.count_c.values, g.mean_c.values
    k = max(4, math.ceil(0.25 * len(t)))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(t, c / 1e3, "o", ms=3, color="#52514e", label="real data")
    ax[1].plot(t, 100 * m, "o", ms=3, color="#52514e", label="real data")
    for model in ["new rules", "old rules"]:
        z = d.fit(model, t[:k], c[:k], m[:k])
        e, _ = d.predict(model, z, t[:k])
        n = (e @ c[:k]) / (e @ e)
        e, cv = d.predict(model, z, t)
        ax[0].plot(t, n * e / 1e3, color=COLORS[model], lw=2, label=model)
        ax[1].plot(t, 100 * cv, color=COLORS[model], lw=2, label=model)
    for a, y in [(0, c / 1e3), (1, 100 * m)]:
        b, la = np.polyfit(np.log(t[:k]), np.log(y[:k]), 1)
        ax[a].plot(t, np.exp(la) * t ** b, color="#1baf7a", lw=2, ls="--", label="power law")
        ax[a].axvline(t[k - 1], color="#52514e", ls=":", lw=1)
        ax[a].set_xlabel("Days since test start (dotted line = end of first 25%)")
    ax[0].set_ylabel("Control users so far (thousands)")
    ax[1].set_ylabel("Share who bought at least once (%)")
    ax[0].set_title("Users entering the test")
    ax[1].set_title("Buy rate (metric 1)")
    ax[1].legend()
    fig.suptitle(f"Forecast from the first 25% only, control group of test {eid}")
    fig.tight_layout()
    fig.savefig(OUT / "fig_rule_check_example.png", dpi=130)
    print("saved", OUT / "fig_rule_check_example.png", "for test", eid)


if __name__ == "__main__":
    main()
