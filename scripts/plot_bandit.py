"""
Stage 10 chart: extra clicks by traffic size, and how often the right headline is kept (holdout).

Run:  python scripts/plot_bandit.py      (after evaluate_bandit.py)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("outputs")
STYLE = {"Bandit + embedding picker": ("#2a78d6", "-", "Bandit + picker"),
         "Bandit, cold start": ("#7fb0ea", "-", "Bandit, no picker"),
         "Test then ship": ("#eb6834", "-", "Test 30%, then ship"),
         "Picker only (no test)": ("#8a8984", "--", "Picker only, no test"),
         "Normal A/B test": ("#2c2c2a", ":", "Normal A/B test")}


def main():
    R = pd.read_csv(OUT / "bandit_results.csv").query("dataset == 'Holdout' and scenario == 'main'")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for m, (color, ls, label) in STYLE.items():
        r = R[R.method == m].sort_values("traffic")
        ax.plot(100 * r.traffic, 100 * r.extra_clicks, color=color, ls=ls, lw=2.2, marker="o", ms=6, label=label)
        ax.annotate(f"{label}  {100 * r.extra_clicks.iloc[-1]:+.1f}%" if m != "Normal A/B test" else label,
                    (100, 100 * r.extra_clicks.iloc[-1]), xytext=(9, {"Bandit, cold start": 5, "Test then ship": -6}.get(m, 0)),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set(xlim=(5, 142), ylim=(-1, 18), xlabel="visitors, as % of the real test (100% is about 14,000)",
           ylabel="extra clicks during the test (%)", title="More clicks than a normal A/B test (2,062 holdout tests)")
    ax.set_xticks([10, 25, 50, 100])
    f = R[R.traffic == 1.0].set_index("method").loc[list(STYLE)]
    y = range(len(f))
    bx.barh(y, 100 * f.kept_is_best, color=[STYLE[m][0] for m in f.index], height=0.62)
    for i, v in enumerate(f.kept_is_best):
        bx.text(100 * v + 1, i, f"{100 * v:.0f}%", va="center", fontsize=9)
    bx.set_yticks(y, [STYLE[m][2] for m in f.index])
    bx.invert_yaxis()
    bx.set(xlim=(0, 85), xlabel="% of tests", title="Truly best headline kept after the test")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_bandit.png", dpi=130)
    print("Saved outputs/fig_bandit.png")


if __name__ == "__main__":
    main()
