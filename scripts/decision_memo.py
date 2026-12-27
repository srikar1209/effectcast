"""
Write a one-page "ship or not" decision memo for a real ASOS test, as an analyst would on the day
of the early read, then show what actually happened by the end of the test.

Test: 2c8a04 variant 1 (metric 1, "bought at least once"), read at 25% of its 131 days.
Writes reports/decision_memo.md and images/decision_memo.png

Run after the pipeline:  python scripts/decision_memo.py
"""

import math
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from effectcast.forecast import forecast_test

OUT = ROOT / "outputs"
EXP, VAR = "2c8a04", 1
warnings.filterwarnings("ignore")


def pct(x):
    return f"{100 * x:+.2f}%"


def main():
    clean = pd.read_parquet(OUT / "clean.parquet")
    s = clean[(clean.experiment_id == EXP) & (clean.variant_id == VAR) & (clean.metric_id == 1)]
    s = s.sort_values("time_since_start").reset_index(drop=True)
    k = max(4, math.ceil(0.25 * len(s)))
    early = s.iloc[:k]
    day, end_day = early.time_since_start.iloc[-1], s.time_since_start.iloc[-1]
    users = float(s.count_c.iloc[-1] + s.count_t.iloc[-1])
    f = forecast_test(early, planned_days=float(end_day), planned_users=users)
    final = float(s.rel_effect.iloc[-1])
    final_lo, final_hi = final - 1.96 * s.rel_se.iloc[-1], final + 1.96 * s.rel_se.iloc[-1]
    inside = f.effect_at_end_lo <= final <= f.effect_at_end_hi
    bt = pd.read_csv(OUT / "asos_backtest_results.csv", index_col=0)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.fill_between(f.path_days, [100 * v for v in f.path_lo], [100 * v for v in f.path_hi],
                    color="#2a78d6", alpha=0.15, lw=0, label=f"forecast made on day {day:g} (80% range)")
    ax.plot(f.path_days, [100 * v for v in f.path_mid], color="#2a78d6", lw=2)
    ax.plot(early.time_since_start, 100 * early.rel_effect, "o", ms=4, color="#2c2c2a", label="data at the early read")
    ax.plot(s.time_since_start[k - 1:], 100 * s.rel_effect[k - 1:], color="#b4b2a9", lw=1.5, ls=":",
            label="what happened next (hidden at the time)")
    ax.axvline(day, color="#888", ls="--", lw=1)
    ax.axhline(0, color="#ccc", lw=0.8)
    ax.set_xlabel("Days since the test started")
    ax.set_ylabel("Relative effect (%)")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "images" / "decision_memo.png", dpi=130)

    memo = f"""# Decision memo: test {EXP} (variant {VAR})

**Question:** should we ship this change now, at day {day:g} of a planned {end_day:g}-day test?
**Metric:** share of users who bought at least once (ASOS metric 1). **Users at the end:** {users:,.0f}.

## Recommendation

**{f.advice}**

| | Value | 80% range |
| --- | --- | --- |
| Effect so far (day {day:g}) | {pct(f.effect_now)} | {pct(f.effect_now_lo)} to {pct(f.effect_now_hi)} |
| Expected at the planned end (day {end_day:g}) | {pct(f.effect_at_end)} | {pct(f.effect_at_end_lo)} to {pct(f.effect_at_end_hi)} |
| Returning shoppers, once novelty is gone | {pct(f.lasting_effect)} | {pct(f.lasting_lo)} to {pct(f.lasting_hi)} |

## Why

- The effect is clearly positive today, but early effects in this kind of test usually shrink.
  The model expects it to settle near {pct(f.effect_at_end)} by day {end_day:g}, still clearly above zero.
- The model reads the pattern as **{f.pattern}**. Much of the effect seems to come from shoppers' first
  visits. New customers will keep getting that part after launch, but for returning shoppers the
  effect is unclear ({pct(f.lasting_lo)} to {pct(f.lasting_hi)}).
- So: ship, and keep a small holdout group (for example 5% of users) for a few months to check that
  returning shoppers keep buying more.

## What actually happened (this is a backtest)

By day {end_day:g} the effect was **{pct(final)}** (95% CI {pct(final_lo)} to {pct(final_hi)}).
{"That is inside the forecast range made on day %g." % day if inside else "That is OUTSIDE the forecast range made on day %g." % day}
Reading the early number at face value ({pct(f.effect_now)}) would have overstated the result by
{100 * (f.effect_now - final):.2f} points.

![Forecast vs what happened](../images/decision_memo.png)

## How much to trust this

- Across 79 real test series, the model's 80% range for the end-of-test effect caught the truth
  {100 * bt.loc["ABM (frozen)", "80% coverage"]:.0f}% of the time, with average error
  {bt.loc["ABM (frozen)", "MAE (% pts)"]:.2f} points ({bt.loc["B0 nothing changes", "MAE (% pts)"]:.2f} for "nothing changes").
- Not every test is this clean: for test 79f97f the final effect landed just below the range.
- The returning-shopper number was only checked on made-up tests with known answers.
- Fine print: the model's learned priors include this test (the formal backtest left each test out).
"""
    (ROOT / "reports" / "decision_memo.md").write_text(memo)
    print(memo)


if __name__ == "__main__":
    main()
