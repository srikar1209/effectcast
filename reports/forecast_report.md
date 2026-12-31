# Forecast report

Can an agent-based model (ABM), calibrated on the first 25% of an A/B test, forecast the effect at the end?

## Summary

Companies often decide on an A/B test after a short time, but treatment effects change while a test
runs. I ask whether an agent-based model (ABM) of shoppers, calibrated on the first 25% of a test,
can forecast the effect at the end of the test, with honest uncertainty. On 79 real series from 67
ASOS experiments, with all settings frozen before the backtest, the ABM reduced error by 26%
compared with assuming the effect does not change (p = 0.007), matched the best statistical
baseline (error 0.213 vs 0.214 percentage points), and gave well-calibrated 80% ranges. It also
tries to separate a short novelty boost from the lasting effect, but a later check (2026-12-31, below)
showed that this part can't be trusted. Its other main weakness is overconfidence when an effect changes in a way the model cannot represent.

<a href="../images/forecast_results.png"><img src="../images/forecast_results.png" width="600" alt="Forecast error of each method on real ASOS tests"></a>

## Problem

An A/B test splits users at random into a control group and a treatment group. A team usually reads
the result after one or two weeks. But effects drift: novelty fades, people get used to a change,
and frequent visitors join a test before light visitors do (heavy-user bias). A decision made on the
early result can be wrong later. Simple statistical rules already handle part of this: at Netflix,
2 weeks of data led to the same ship decision as 2 months about 95% of the time. So the question is
not only "can a simulation forecast the end of a test?" but "does it add anything over simple rules?"

## Data

The ASOS Digital Experiments Dataset has 78 real experiments from an online fashion retailer
(2019 to 2020), 4 metrics, and cumulative group-level counts, means and variances every 12 or 24
hours. I checked that the data is cumulative (control counts never fall; treatment counts fall
once, by under 0.5%, in 2 of 99 test-variants, a small source glitch that I kept and documented).
I removed 12 of 99 test-variants that failed a sample ratio mismatch test (p < 0.001) and kept series
with at least 4 points in their first 25%. This left 301 series from 67 tests (79 for metric 1, a
yes/no metric: "has this user bought at least once so far").

Drift is real. Between 25% of a test and its end, 15.3% of series moved by more than 2 noise units,
about 3 times what chance would give. Large early effects usually shrank.

No other public dataset has effect paths over time for many real A/B tests. Recent papers still use
ASOS. So I also built 400 semi-synthetic tests: real ASOS control groups and noise, plus a known
treatment effect from 4 families (ABM novelty, ABM primacy, constant effect, and other shapes such as
sudden jumps that the ABM cannot produce).

<a href="../images/early_vs_final.png"><img src="../images/early_vs_final.png" width="600" alt="Early effect vs final effect"></a>

## Methods

**Baselines.** B0 assumes nothing changes (final = last early value). B1 fits a decay curve to the
early points. B2 learns "final = alpha + beta x early" from the other experiments; it learned
beta of about 0.66, so it shrinks early effects by about a third.

**Shopper rules.** Each simulated shopper has their own visit rate (gamma distribution) and their own
chance of leaving after each visit (beta distribution), following "Buy Till You Die" models from
marketing. New possible shoppers keep arriving. Heavy users arriving first is not a separate rule: it
comes out of the different visit rates. I tested these rules against my first idea (everyone the
same, habit growing with each visit) on 67 real control groups. Forecasting the end from the first
25%, the new rules halved the error in the buy rate (12.6% vs 25.6%, better in 48 of 67 tests,
p < 0.001). Adding new-shopper arrivals improved the fit but hurt the forecast (overfitting), until
typical values were learned from other tests (empirical Bayes), which brought the error to 8.8%.

**Treatment rules.** Three numbers per test: a lasting lift in the chance to buy, a novelty boost,
and a fade time. Each shopper's excitement fades from their own first visit, as in research on user
learning.

**Calibration.** Real effects are tiny (median 0.18%). For tiny effects the ABM's effect path is a
straight-line mix of two shape curves (I checked: the error is under 0.2% of the effect). So for each
fade time on a grid, the Bayesian posterior of lift and boost has an exact formula, and fade times are
averaged by how well they explain the early data. The noise model respects cumulative data: two
points share the users of the earlier one. Prior sizes are learned from other tests. A conformal
layer scales ranges using errors on other tests.

**Fair evaluation.** Every method is scored the same way: leave one experiment out, 80% ranges,
average error, interval score (width plus a penalty for misses), sign accuracy, and paired bootstrap
tests that resample whole experiments. All settings were frozen and fingerprinted before the real
backtest ([`PREREGISTRATION.json`](../preregistration/PREREGISTRATION.json)).

<a href="../images/shopper_rules.png"><img src="../images/shopper_rules.png" width="600" alt="Shopper rules on one real control group"></a>

One example test. Here the new rules are much closer on the buy rate (right) but not on the number of users (left).

## Results

**Fake tests (400, answer known).** The ABM tied B2 on error (0.252 vs 0.254) with narrower ranges
(0.76 vs 0.90 percentage points) at the same 80% coverage. Its ranges scored better than B2's in 265
of 400 tests, although the average difference was not significant. It won in its own world
(novelty and no-drift families: better in 64% of tests) and lost elsewhere. On sudden jumps its
80% range caught the truth only 43% of the time.

**Real ASOS tests (79 series, frozen settings).**

| Method | Error (% pts) | 80% coverage | Interval score |
| --- | --- | --- | --- |
| B0 nothing changes | 0.290 | 79.7% | 1.63 |
| B2 learn from other tests | 0.214 | 79.7% | 1.10 |
| ABM | 0.213 | 79.7% | 0.99 |

The ABM beat B0 clearly (error -0.077, 95% CI -0.126 to -0.037) and tied B2 (-0.001, 95% CI
-0.024 to +0.020). The Bayesian ranges needed almost no correction (factor 1.32 vs 1.28).

**What the ABM found.** In 73% of series the early boost went in the same direction as the lasting
effect (novelty); in 27% the opposite (primacy). Most fits put the fade time at about half a day: the
change mostly affects a shopper's first visit. With group-level data this could also partly reflect
early noise or heavy users, so I treat it as a hypothesis.

**When the ABM wins.** It beat B2 in 57% of series with small drift but only 33% of the 18 series
with large drift. Large real drifts look more like sudden jumps than smooth fading, where a simple
shrinkage rule is safer.

**What-if questions (100 fake novelty tests).** Forecasting the lasting effect once novelty is gone,
the ABM's error was 0.13 vs 0.46 for B2 and 0.74 for B0 (better than B2 in 83% of tests). For the
effect if a test ran twice as long, it was 0.16 vs 0.20 for B2. These tests were made by the ABM,
so this is its best case.

**Sensitivity.** With a less strict SRM rule (keeping a planned 2:1 split and 4 tiny gaps, 84 series),
every conclusion held: ABM error 0.207, B2 0.213, B0 0.289.

## From research to a tool

The model now forecasts any new test. It carries what it learned from ASOS: typical shopper behavior,
prior sizes for lift and boost, and range widths. A user gives the data seen so far and the planned
end; the tool fits shopper behavior to the control group, calibrates the treatment, and returns the
expected effect at the planned end, the effect on returning shoppers once novelty is gone, and advice.
It runs as a Python package, a command line (`effectcast forecast`), and a Streamlit app, with tests
run on every push.

Two lessons from building it. First, the returning-shopper range needed its own width: reusing the
end-of-test width caught the truth only 50% of the time. Learned on fake tests and checked on 40 new
ones, it reached 82.5%. Second, on real ASOS tests the model explains most effects as first-visit
effects, so the returning-shopper effect is usually near zero. The next check shows that this is mostly
the model's starting belief, not evidence. So advice uses only the end-of-test forecast. See the [decision memo](decision_memo.md) for a real
example: at day 37 of 131 the tool forecast +2.09% (80% range +1.93% to +2.26%); the final effect was
+1.94%, while the early number read at face value was +2.37%.

## Can the lasting effect be trusted? No (added 2026-12-31)

The checks above compared the lasting effect with "nothing changes", which is a weak rival. I added a
simpler one: always guess zero (`scripts/check_lasting_effect.py`, new made-up tests, known answers).

| Average error (% points), 200 tests with ASOS-like sizes | Lasting effect | Effect at the end |
| --- | --- | --- |
| EffectCast | 0.24 | **0.12** |
| Always zero | 0.28 | |
| Half of the effect so far | **0.22** | |
| Nothing changes | 0.67 | 0.27 |

The tool's lasting effect stays near zero whatever the truth is, and its range never left out zero. For
true lasting effects of 1% or more, the range was never right (107 tests). The likely reason: early data can't
tell a slow fade from a lasting lift, so the model falls back on what it learned from ASOS, where
effects are tiny. The number is now marked experimental and is not used for advice.

The forecast for the end of the test held up. But it also gets too confident when lasting effects are
far bigger than in ASOS: with true lasting effects of 2% to 3%, the 80% range was right in only about
half of the tests. The tool now warns when an effect is bigger than in 95% of the ASOS tests.

## Discussion and limits

A calibrated ABM did not beat a good statistical rule at forecasting the end of a test. That matches
industry experience that simple early-value rules are hard to beat. The ABM's value is different:
honest ranges, a full path of the effect over time, and one shopper model that also plans tests before
launch. The main risk is a confident model of the wrong world: when effects jump
in ways the model cannot produce, it is overconfident.

Limits: "final" means the end of the test (median 44 days), not months later; data is group-level,
so individual behavior cannot be identified; only the yes/no metric is modeled; and the pull strength
for typical shopper values was chosen with a small amount of overlap between halves.

Next steps: user-level data, a "sudden change" block or model averaging with B2 to fix
overconfidence, and other metrics.

## Related work

Li and Xie (2020) also used a "Buy Till You Die" model (BG/NBD) on short experiments to predict later
treatment effects, with user-level data from Ant Financial. EffectCast works with group totals only, adds
a novelty boost and early heavy users, and is checked on public tests from ASOS.

## References

- Liu, Cardoso, Couturier and McCoy (2021). Datasets for Online Controlled Experiments. NeurIPS Datasets and Benchmarks.
- Fader, Hardie and Lee (2005). "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model. Marketing Science.
- Wang, Gupta, Lu, Mahmoudzadeh and Liu (2019). On Heavy-user Bias in A/B Testing. CIKM.
- Sadeghi et al. (2022). Novelty and Primacy: A Long-Term Estimator for Online Experiments. Technometrics.
- Athey, Chetty, Imbens and Kang (2019). The Surrogate Index. NBER.
- Zhang et al. (2023). Evaluating the Surrogate Index as a Decision-Making Tool Using 200 A/B Tests at Netflix.
- Rand and Rust (2011). Agent-based modeling in marketing: Guidelines for rigor. IJRM.
- Li and Xie (2020). Auxiliary Decision-making for Controlled Experiments based on Mid-term Treatment Effect Prediction. DATA 2020.
