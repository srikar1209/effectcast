# Bandit report

Moving visitors to the better headline while the test runs.

<a href="../images/bandit.png"><img src="../images/bandit.png" width="700" alt="Extra clicks and final choice of each method"></a>

**Why.** An equal split shows worse headlines to most visitors until the end. A bandit learns while
it runs. The question here is whether the headline picker makes a useful starting belief.

**Model.** For headline k in a test, log-odds(click) = base + slope x picker score + luck. The base
is shared by all headlines in the test (tests differ a lot: sd 0.62); luck is what the picker cannot
know. All numbers are learned from past tests with out-of-fold picker scores, so the picker is not
trusted more than it deserves. True headlines differ by sd 0.26; the embedding picker explains about
26% of that variance (learned from 11,590 tests; 16% with 1,996 tests). Beliefs are updated with the
exact click likelihood and a bell-curve (Laplace) approximation; traffic follows Thompson sampling,
updated 50 times per test. A cold-start bandit is the same with slope 0.

**Simulation.** A different traffic split cannot be replayed on past visitors. For every real test I
drew 20 sets of true click rates from the beliefs supported by all its real clicks, using the cold
prior and not the picker, so the picker gets no help. Raw click rates would exaggerate differences:
on exploratory data the spread between headlines relative to noise was 3.8 in real tests, 3.6 in
simulated tests, and 4.8 if raw rates were used as truth. The score is expected clicks. One competitor
was tuned on exploratory data: "test then ship" does best when it tests on 30% of visitors. All rules
were frozen in [`PREREGISTRATION_BANDIT.json`](../preregistration/PREREGISTRATION_BANDIT.json) before the bandit ran on the other files.

**Results (holdout, 2,062 tests, full real traffic).**

| Method | Extra clicks vs equal split | Truly best headline kept |
| --- | --- | --- |
| Picker only, no test | +10.9% | 39.1% |
| Test 30%, then ship | +13.3% | 54.2% |
| Bandit, cold start | +13.9% | 70.8% |
| Bandit + text picker | +15.6% | 69.6% |
| Bandit + embedding picker | +16.1% | 70.1% |
| Equal split | 0 | 68.1% |
| Best possible | +29.6% | 100% |

Primary 1, against the equal split: +16.1 points (95% CI 15.6 to 16.7). Primary 2, against the cold
bandit: +2.2 points (2.0 to 2.4). On the confirmatory file, with everything learned from 1,996 tests:
+15.2 and +1.2 points (9,594 tests).

**Less traffic makes the head start more useful.** Its gain over the cold bandit was 5.6, 4.4, 3.3 and
2.2 points at 10%, 25%, 50% and 100% of the real traffic. At 10%, though, showing only the picker's
favorite earned more during the test (+10.9% vs +8.8%): Thompson sampling explores too much for such a
short test.

**Stress tests (holdout).**

| Scenario | Bandit + picker | Cold bandit | Test then ship |
| --- | --- | --- | --- |
| Main | +16.1% | +13.9% | +13.3% |
| All click rates fall to half | +14.3% | +11.4% | +11.7% |
| A weaker headline starts +30% and fades | +15.3% | +13.0% | +12.2% |
| Picker scores shuffled (useless picker) | +11.9% | +13.9% | +13.3% |
| Only 10 updates | +15.5% | +13.2% | +13.3% |
| Raw click rates as truth | +23.3% | +20.1% | +19.1% |

A useless picker costs 2.0 points against starting cold, about what a good one gains.

**Exploratory check (added after the locked results).** On the 179 holdout tests whose story the
picker never saw, the head start was worth +2.7 points (1.9 to 3.5), so it is not story recognition.

**Limits.** This is a simulation from real tests, not a live experiment. It assumes the ranking of
headlines does not flip over time. A bandit gives losing headlines few visitors, so it estimates the
size of an effect less precisely; use an equal split when that number matters. The ABM forecast in
this project also expects an equal split. A bandit is reinforcement learning in its simplest form:
one decision repeated, with no long chain of actions.

## Related work

The closest work is LOLA (Ye, Yoganarasimhan and Zheng 2025). It also starts a bandit from a model's guess
and tests on Upworthy headlines, with a fine-tuned LLM and a different bandit (upper confidence bound).
Here the guess comes from a small text model without an LLM, and the bandit is Thompson sampling. The
numbers can't be compared directly, because the tests, baselines and traffic differ.

## References

- Matias, Munger, Aubin Le Quere and Ebersole (2021). The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media. Scientific Data.
- Russo, Van Roy, Kazerouni, Osband and Wen (2018). A Tutorial on Thompson Sampling. Foundations and Trends in Machine Learning.
- Ye, Yoganarasimhan and Zheng (2025). LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments. Marketing Science.
