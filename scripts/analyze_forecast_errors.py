"""
Stage 6: when does the ABM win or lose against B2 on real ASOS tests?
Also draws the main Stage 5 result chart (methods with 95% intervals).

Run after backtest_abm_on_asos.py:  python scripts/analyze_forecast_errors.py
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("outputs")
METHODS = ["B0 nothing changes", "B2 cross-experiment regression", "ABM (frozen)"]
LABELS = {"B0 nothing changes": "B0: nothing changes", "B2 cross-experiment regression": "B2: learn from other tests",
          "ABM (frozen)": "ABM (frozen)"}
COLORS = {"B0 nothing changes": "#9b9a96", "B2 cross-experiment regression": "#eb6834", "ABM (frozen)": "#2a78d6"}


def error_breakdown(p):
    a = p[p.method == "ABM (frozen)"].set_index("series")
    b = p[p.method.str.startswith("B2")].set_index("series")
    summary = pd.read_csv(OUT / "series_summary.csv")
    days = summary[summary.metric_id == 1].groupby("experiment_id").days.max()
    d = pd.DataFrame({"experiment_id": a.experiment_id, "diff": a.abs_err_pct - b.abs_err_pct,
                      "drift": a.drift_z.abs(), "final_pct": 100 * a["final"].abs(), "fade": a.top_fade,
                      "type": np.where(np.sign(a.fit_boost) == np.sign(a.fit_lift), "novelty", "primacy")})
    d["days"] = d.experiment_id.map(days)
    out = []
    for col, bins, labels in [("drift", [0, 1, 2, 99], ["small (<1)", "medium (1-2)", "large (>2)"]),
                              ("days", [0, 30, 60, 999], ["<30 days", "30-60 days", ">60 days"]),
                              ("final_pct", [0, 0.1, 0.5, 99], ["tiny (<0.1%)", "small (0.1-0.5%)", "big (>0.5%)"]),
                              ("fade", [0, 1, 10, 99], ["<=1 day", "1-10 days", ">10 days"])]:
        g = d.groupby(pd.cut(d[col], bins, labels=labels), observed=True)["diff"]
        for lab, s in g:
            out.append(dict(split=col, group=lab, series=len(s), abm_minus_b2=s.mean(), share_abm_better=(s < 0).mean()))
    for lab, s in d.groupby("type")["diff"]:
        out.append(dict(split="type", group=lab, series=len(s), abm_minus_b2=s.mean(), share_abm_better=(s < 0).mean()))
    t = pd.DataFrame(out)
    t.to_csv(OUT / "forecast_error_analysis.csv", index=False)
    print("When does the ABM beat B2? (negative = ABM better)")
    print(t.round(3).to_string(index=False))


def chart(p):
    exps = p[p.method == "ABM (frozen)"].sort_values("series").experiment_id.values
    groups = [np.where(exps == e)[0] for e in np.unique(exps)]
    rng = np.random.default_rng(0)
    picks = [rng.integers(0, len(groups), len(groups)) for _ in range(3000)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (c, title) in zip(axes, [("abs_err_pct", "Average error (% points), lower is better"),
                                     ("interval_score_pct", "Range quality (interval score), lower is better")]):
        for yi, m in enumerate(METHODS):
            v = p[p.method == m].sort_values("series")[c].values
            boots = [np.concatenate([v[groups[j]] for j in pk]).mean() for pk in picks]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ax.plot([lo, hi], [yi, yi], color=COLORS[m], lw=2)
            ax.plot(v.mean(), yi, "o", color=COLORS[m], ms=9)
            ax.text(hi, yi + 0.18, f" {v.mean():.2f}", va="bottom", fontsize=9, color="#333")
        ax.set_yticks(range(3)); ax.set_yticklabels([LABELS[m] for m in METHODS])
        ax.set_title(title, fontsize=10); ax.grid(axis="x", color="#e6e5e1"); ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.set_ylim(-0.6, 2.7)
    n_series, n_exp = p.series.nunique(), len(np.unique(exps))
    fig.suptitle(f"Real ASOS backtest: {n_series} metric-1 series from {n_exp} tests "
                 "(dot = average, line = 95% interval)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_asos_backtest.png", dpi=130)


def main():
    p = pd.read_csv(OUT / "asos_backtest_predictions.csv")
    error_breakdown(p)
    chart(p)


if __name__ == "__main__":
    main()
