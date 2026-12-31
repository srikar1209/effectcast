# Decision memo: test 2c8a04 (variant 1)

**Question:** should we ship this change now, at day 37 of a planned 131-day test?
**Metric:** share of users who bought at least once (ASOS metric 1). **Users at the end:** 129,630,377.

## Recommendation

**Likely a win by the planned end. After launch, keep a small holdout group to check that it lasts.**

| | Value | 80% range |
| --- | --- | --- |
| Effect so far (day 37) | +2.37% | +2.22% to +2.53% |
| Expected at the planned end (day 131) | +2.09% | +1.93% to +2.26% |

## Why

- The effect is clearly positive today, but early effects in this kind of test usually shrink.
  The model expects it to settle near +2.09% by day 131, still clearly above zero.
- The data looks like **novelty (early boost that fades)**, so part of the effect may still be excitement about something new.
- So: ship, and keep a small holdout group (for example 5% of users) for a few months to check that
  the effect lasts. The model can't tell us that part.

## What actually happened (this is a backtest)

By day 131 the effect was **+1.94%** (95% CI +1.81% to +2.08%).
That is inside the forecast range made on day 37.
Reading the early number at face value (+2.37%) would have overstated the result by
0.43 points.

![Forecast vs what happened](../images/decision_memo.png)

## How much to trust this

- Across 79 real test series, the model's 80% range for the end-of-test effect caught the truth
  80% of the time, with average error
  0.21 points (0.29 for "nothing changes").
- Not every test is this clean: for test 79f97f the final effect landed just below the range.
- Fine print: the model's learned priors include this test (the formal backtest left each test out).
