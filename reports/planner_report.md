# Planner report

Before launch: a synthetic population built from past tests.

<a href="../images/planner_check.png"><img src="../images/planner_check.png" width="700" alt="Pre-launch planner check on real tests"></a>

**Which data to build it from.** Companies that simulate customers build "digital twins" from
surveys, interviews, or behavior data. The evidence favors behavior for predicting behavior: twins
built from 500+ survey answers per person correlated only weakly with the same people's new answers
(average r = 0.20, Peng et al. 2025), while twins built from a bank's own behavior and transaction
data raised conversions in randomized field tests, and shop-specific clickstream personas predicted
real A/B results much better than generic personas (SimGym, 2026). ASOS is behavior data, so the
synthetic population is built from it: the shopper populations fitted to 67 past control groups.

**Method.** For a new test, every past population is re-run on the planned schedule (in real days,
so short and long tests get different shapes). The planner predicts users so far and buy rate so far
(median across populations, 80% band), the noise of the effect, and an 80% range for how far the
result may still move by the end if read on a given day: plain noise plus novelty or primacy that
fades, mixed over populations, fade values, and typical effect sizes from other tests.

**Check on real tests.** Rules were frozen ([`PREREGISTRATION_PRELAUNCH.json`](../preregistration/PREREGISTRATION_PRELAUNCH.json)) after a smoke test on
4 fake tests only. Each ASOS test was planned using only the other 66, from what a company knows
before launch (schedule, planned users, baseline rate).

| | Standard calculator | Copy past tests | Synthetic population |
| --- | --- | --- | --- |
| Users so far, mean error (% of final) | 13.0 | 8.1 | 8.3 |
| Buy rate so far, mean error (% of final) | 15.8 | 7.6 | 7.5 |
| Effect noise at 25% of the test, median error | 7.6% | 8.0% | 8.3% |
| Early read (25%): 80% range catches the real move | 68% | 80% | 82% |
| Same, interval score (lower is better) | 1.58 | 1.56 | 1.56 |

The synthetic population beat the standard calculator on users (44 of 67 tests, 95% CI of the
difference -6.6 to -2.6 points) and buy rate (49 of 67, -11.0 to -5.8). It tied with copying past
tests. Noise predictions were equally good for all three (errors in users and rate partly cancel),
so the standard smallest-detectable-effect numbers are fine; the gain is in knowing when results are
safe to read. The standard noise-only view was too narrow at every look (68% to 75% instead of 80%).

**Exploratory check (added after the frozen results).** The reason to use a model is a new
situation. Splitting tests at the median length (44 days) and planning short tests only from long
ones (and the reverse), the copy approach's ranges fell to 75% at the 25% look (70% at 50%), while
the synthetic population stayed at 82% (81% at 50%), with similar curve errors.

**Limit.** The planner predicts the test's behavior, not whether a feature will win: that needs to
know what changed, and ASOS tests are anonymous.

## References

- Park et al. (2024). Generative Agent Simulations of 1,000 People. arXiv:2411.10109.
- Toubia et al. (2025). Twin-2K-500: A Data Set for Building Digital Twins of over 2,000 People. Marketing Science.
- Peng et al. (2025). Digital Twins as Funhouse Mirrors: Five Key Distortions. arXiv:2509.19088 (Science Advances, 2026).
- SimGym (2026). Traffic-Grounded Browser Agents for Offline A/B Testing in E-Commerce. arXiv:2602.01443.
