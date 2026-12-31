# EffectCast

Forecast how an A/B test will end, from its first 25% of data, with simulated shoppers. Built by [Srikar Setty](https://github.com/srikar1209), MS student in Data Analytics and Computational Social Science at UMass Amherst.

**Live demo:** [effectcast.streamlit.app](https://effectcast.streamlit.app/) (free hosting, so the first load can take a minute)

## Motivation

Teams often decide on an A/B test after a week or two. But the effect keeps changing while the test runs. People click on something because it is new, and then the excitement fades. Heavy users show up first, so the early days don't look like the rest. A result that looks great on day 7 can be much smaller on day 60.

I wanted to know if a simulation of shoppers could see this coming: look at the first 25% of a test, and forecast where the effect will end. The same shoppers can also help before the test starts, to plan how long it should run. Later I added two extra tools for headlines: one guesses the winner, and one sends more visitors to the better version.

## Overview

EffectCast has one main model, a population of **400 simulated shopper types** who visit, buy, and leave. It does two jobs:

| Main tools | Question | Checked on |
|---|---|---|
| **Forecast** | Where will the effect be when the test ends? | 67 real ASOS tests |
| **Plan** | How long should the test run, and when is it safe to read the result? | 67 real ASOS tests |

Two extra tools work on headlines:

| Extra tools | Question | Checked on |
|---|---|---|
| **Pick** | Which headline will win? (text model + embeddings, no LLM) | Upworthy tests |
| **Run** | Where should the next visitors go? (bandit, Thompson sampling) | simulation built from Upworthy tests |

Forecasts come as a **range, not a single number**. For every main result, I locked the rules in a file before running the final test (see [`preregistration/`](preregistration)). For a real example of a forecast turned into a decision, see the [decision memo](reports/decision_memo.md).

<a href="https://effectcast.streamlit.app/"><img src="images/app_preview.png" width="600" alt="The EffectCast app"></a>

## Methodology

1. **Data:** 78 real A/B tests from ASOS, with results saved every 12 or 24 hours, and 32,487 headline tests from Upworthy. 12 of the 99 ASOS test groups were removed because their traffic split was broken (sample ratio mismatch). Big early effects usually shrank by the end:

   <a href="images/early_vs_final.png"><img src="images/early_vs_final.png" width="380" alt="Effect at 25% of the test vs effect at the end"></a>

2. **Shoppers:** each simulated shopper has their own visit rate and their own chance of leaving, based on "Buy Till You Die" models from marketing. These rules halved the buy-rate forecast error of my first idea, where every shopper was the same.
3. **Calibration:** the model learns three numbers from the first 25% of a test: a lift, a novelty boost, and how fast the boost fades. The math is exact Bayesian, and typical values are learned from other tests.
4. **Planner:** before launch, the shoppers of past tests are run again on the new schedule. This shows how many users will come and how much an early result can still move.
5. **Headline picker (extra):** a logistic regression compares two headlines on simple features (length, numbers, questions, tone), the words they use, and their meaning (embeddings from a small open model).
6. **Bandit (extra):** updates its beliefs 50 times during a test and sends more visitors to the headlines that look better. It starts from the picker's guess, and real clicks correct it. This is the simplest kind of reinforcement learning.

## Results

### Forecast (79 results from 67 ASOS tests)

Each method sees only the first 25% of a test. See [`reports/forecast_report.md`](reports/forecast_report.md).

| | Average error (% points) | 80% range catches the truth |
|---|---|---|
| Nothing changes | 0.290 | 80% |
| Learn from other tests (best simple method) | 0.214 | 80% |
| **EffectCast** | **0.213 (26% less than "nothing changes")** | **80%** |

It ties the best simple method on average error, and its ranges are a bit better (interval score 0.99 vs 1.10, lower is better). It also gives the whole path of the effect over time, and the same shoppers plan new tests.

<a href="images/forecast_results.png"><img src="images/forecast_results.png" width="500" alt="Forecast error of each method"></a>

### Planner (67 ASOS tests, each planned from the others)

See [`reports/planner_report.md`](reports/planner_report.md).

| | Standard calculator | Copy past tests | EffectCast |
|---|---|---|---|
| Users over time, error | 13.0% | **8.1%** | 8.3% |
| Buy rate over time, error | 15.8% | 7.6% | **7.5%** |
| Early read: 80% range catches the real change | 68% | 80% | **82%** |

It clearly beats a standard calculator, but only ties with copying past tests.

### Extra: headline picker (tests with a clear winner)

See [`reports/headline_picker_report.md`](reports/headline_picker_report.md).

| Picked the right winner | Older headline wins (best simple rule) | Text model | Text model + embeddings |
|---|---|---|---|
| Locked test, 6,498 tests | 59.0% | 66.6% | **71.1%** |
| Final holdout, 1,403 tests | 57.9% | 73.5% | **77.0%** |

When it says 70%, it is right about 70% of the time. The holdout score is higher because the final model learned from more tests.

<a href="images/headline_picker.png"><img src="images/headline_picker.png" width="500" alt="Clear winners picked by each method"></a>

### Extra: bandit (simulation from 2,062 real tests)

See [`reports/bandit_report.md`](reports/bandit_report.md).

| | Extra clicks | Kept the truly best headline |
|---|---|---|
| Normal A/B test | 0% | 68% |
| Test on 30% of visitors, then ship | +13.3% | 54% |
| Bandit without the picker | +13.9% | **71%** |
| **Bandit + picker** | **+16.1%** | 70% |

<a href="images/bandit.png"><img src="images/bandit.png" width="600" alt="Bandit compared with a normal A/B test"></a>

## Limitations

- "Final" means the end of the test (median 44 days), not months later.
- It can't say how much of the effect will last after novelty is gone. The app shows an experimental number, but on 200 made-up tests it was barely better than always guessing zero (error 0.24 vs 0.28). Keep a small holdout group after launch instead.
- It learned from ASOS, where effects are tiny. The app warns when an effect is unusually big, because the range may then be too narrow. For another product, retrain it on your own past tests.
- The forecast is too confident when an effect jumps suddenly (its 80% range caught only 43% of such made-up tests).
- The headline picker only knows news headlines from one site, 2013 to 2015. It says who wins, not by how much. On all pairs, including near ties, it is right 64% of the time.
- The bandit result is a simulation from real tests, not a live experiment. Don't use a bandit when you need the exact size of an effect.
- The data is group-level, so the model learns about crowds, not single people.

Next step: test it on a company's own past A/B tests. The review notes, including a small known leak, are in [`reports/review_notes.md`](reports/review_notes.md).

## Repository Structure

```
effectcast/
  data/                  download links; raw data is ignored by git
  docs/                  APP_GUIDE.md: how to use the app and the command line
  images/                figures for the README and reports
  preregistration/       the rules, locked before each final test
  reports/               one report per part, data quality, decision memo, review notes
  results/               saved result tables
  effectcast/
    abm.py               the shoppers (agent-based model)
    fit_shoppers.py      fits shopper behavior to a control group
    calibrate.py         learns the effect from early data
    forecast.py          forecasts a running test
    prelaunch.py         plans a test before launch
    headlines.py         which headline will win (text model)
    headlines_embed.py   same, plus embeddings
    picker.py            loads the trained pickers and explains each answer
    bandit.py            where to send the next visitors
    baselines.py         simple methods to beat
    evaluate.py          fair scoring: each test is predicted from the others
    cli.py               the command line
  scripts/               one script per step; run_all.py runs everything
  tests/                 66 automated tests
  ui/                    the Streamlit app
  requirements.txt       everything (app, tests, rebuilding results)
  ui/requirements.txt    only what the app needs
```

## Quick Start (Local)

The trained models are in the repo, so you don't need any data to try it. From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[app]"
streamlit run ui/app.py
```

Or use the command line:

```bash
effectcast example my_test.csv                       # writes a made-up running test
effectcast forecast my_test.csv --planned-days 60
effectcast plan --days 28 --users 2000000 --baseline-rate 0.05 --target 0.02
effectcast compare "Old headline" "New headline"
```

See [docs/APP_GUIDE.md](docs/APP_GUIDE.md) for every tab, every command, and the file formats.

## Deployment (Streamlit Community Cloud)

The [live demo](https://effectcast.streamlit.app/) runs this way, for free.

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Create an app from this repo: branch `main`, main file `ui/app.py`.
3. Deploy. It installs only `ui/requirements.txt`. No keys or data are needed.

## Reproducing the Results

Download the data first (see [data/README.md](data/README.md)).

```bash
python -m pip install -r requirements.txt -e .
python scripts/run_all.py --fresh    # 33 steps, about 1 h 50 min on 2 cores
pytest -q                            # 66 tests (2 are skipped without the data)
```

`run_all.py` first checks that the locked files still match their registered fingerprints. New tables and figures go to `outputs/`. On 2026-12-27 files were renamed for readability; the original fingerprints are kept too (see the review notes).

## Related Work

Each part builds on known ideas. What I did is join them in one tool, check them on public data, and report the weak spots.

- **Forecast:** Li and Xie (2020) also used a customer-visit model on short experiments to predict later effects, with user-level data. EffectCast needs only group totals.
- **Pick and Run:** [LOLA](https://arxiv.org/abs/2406.02611) (Ye, Yoganarasimhan and Zheng 2025) is the closest work. It combines a fine-tuned LLM with a bandit on the same Upworthy archive. EffectCast does this without an LLM.

## References

- Liu, Cardoso, Couturier and McCoy (2021), [Datasets for Online Controlled Experiments](https://arxiv.org/abs/2111.10198). Data: [osf.io/64jsb](https://osf.io/64jsb/)
- Matias, Munger, Aubin Le Quere and Ebersole (2021), [The Upworthy Research Archive](https://www.nature.com/articles/s41597-021-00934-7). Data: [osf.io/jd64p](https://osf.io/jd64p/)
- Fader, Hardie and Lee (2005), the BG/NBD model of customer visits
- Li and Xie (2020), [mid-term treatment effect prediction with BG/NBD](https://www.scitepress.org/Papers/2020/97705/97705.pdf)
- Ye, Yoganarasimhan and Zheng (2025), [LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments](https://arxiv.org/abs/2406.02611)
- Wang et al. (2019), heavy-user bias in A/B testing
- Sadeghi et al. (2022), novelty and primacy effects
- Russo et al. (2018), a tutorial on Thompson sampling

Each report has its full reference list.

## License

The code is under the [MIT License](LICENSE). The ASOS and Upworthy datasets belong to their authors and have their own terms.
