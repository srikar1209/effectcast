# Headline picker report

Which headline will win, before the test starts, without an LLM.

<a href="../images/headline_picker.png"><img src="../images/headline_picker.png" width="600" alt="Clear winners picked by each method"></a>

## Text model

**Why.** The planner predicts how a test will behave, not whether a change wins: that needs to know
what changed. Headlines are a case where the change is known (the text), and a large public archive
of real tests exists.

**Data.** The Upworthy Research Archive (Matias et al. 2021): 32,487 headline A/B tests run in 2013
to 2015, split by the archive team into exploratory, confirmatory and holdout files with no shared
tests. Following the team's advice, I dropped tests from June 25, 2013 to January 10, 2014
(randomization problems), compared packages only within a test and with the same image, merged
repeated rows and dropped packages under 500 impressions.

**Task and model.** For two headlines in one test, will the newer one (B) get more clicks than the
older one (A)? A pairwise logistic regression scores the difference in features between B and A:
25 simple features (length, question mark, numbers, pronouns, tone with VADER, curiosity phrases)
and word and word-pair TF-IDF. No intercept, and every pair is also shown flipped, so only the text
matters. Settings (words on, C = 0.3, train on clear pairs) and one calibration scale (0.47) were
chosen with 5-fold cross-validation on the exploratory file only (tests kept together), then frozen
in [`PREREGISTRATION_WINNER.json`](../preregistration/PREREGISTRATION_WINNER.json) before any script read the other files.

**Primary result (confirmatory file, model learned from 1,996 tests).** On pairs with a clear
winner (|z| >= 1.96), each test counting once:

| Method | Confirmatory (6,498 tests) | Holdout (1,403 tests) |
| --- | --- | --- |
| Coin flip | 50.0% | 50.0% |
| Longer headline wins | 53.6% | 55.3% |
| Older headline wins | 59.0% | 57.9% |
| Text model (no LLM) | 66.6% | 73.5% |

The text model beat the older-headline rule by 7.6 points (95% CI 6.4 to 8.9; better in 2,621
tests, worse in 1,809, p < 0.001) and a coin flip by 16.6 points. On all pairs (noisy truth) it
reached 58.6%, with log loss 0.670 against 0.693 for a coin flip. Its confidence was honest: average
gap between stated confidence and hit rate 0.7 points. Accuracy held for headlines never seen in
training (66.2%) and across years (64.8%, 67.0%, 66.1% for 2013, 2014, 2015).

**Holdout (final model, learned from exploratory + confirmatory, 11,590 tests).** 73.5% (+15.6
points over the older-headline rule, 95% CI 12.9 to 18.3), 71.2% on unseen headlines, calibration
gap 0.8 points. The exploratory-only model scored 66.3% on the same holdout, so the gain comes from
more training data.

**Exploratory checks (added after the locked results).** A learning curve on the confirmatory file
(test on one half, add the other half step by step) rose from 66.4% (1,996 training tests) to
68.0%, 69.5% and 71.0% (6,793 tests). Upworthy tested most stories many times, so 95% of holdout
tests share an image or intro text with a training test; tests about stories never seen scored 75.7%
(126 tests), and on the confirmatory file seen and unseen stories scored 67.0% and 66.2%. So the
model is not winning by recognizing stories.

**What wins.** More words, a number, "this / here's", and "watch / see / video" helped; questions,
a positive tone and exclamation marks hurt.

**Limits.** One news site, 2013 to 2015; headlines only (same image); it predicts who wins, not by
how much. An LLM was not needed here: with thousands of past tests, a model trained on them is free,
fast, stable and explainable, and earlier work found prompted LLMs did worse than trained models on
this archive.

<a href="../images/headline_calibration.png"><img src="../images/headline_calibration.png" width="700" alt="Calibration of the text model"></a>

## Text model + embeddings

**Why.** Word counts treat "amazing" and "incredible" as unrelated. An embedding model turns a whole
headline into numbers so that similar meanings are close. I used BAAI/bge-small-en-v1.5 (384
numbers, open, runs on a CPU through ONNX) and added (embedding B minus embedding A) to the text
model, each difference scaled to standard deviation 1 and multiplied by a block weight.

**Settings.** Chosen by the same 5-fold cross-validation on the exploratory file only. The first grid
put the best value at its edge, so I widened it once (still exploratory data). Best: text model +
embeddings, C = 0.3, block weight 0.1 (70.1% in development vs 66.1% for the text model; embeddings
alone 69.3%). Frozen in [`PREREGISTRATION_EMBED.json`](../preregistration/PREREGISTRATION_EMBED.json) before any script scored the other files
with embeddings. The text model's results on those files were already known, so this is a clean test of
the new model, not of the design as a whole.

**Results.**

| | Text model | Text model + embeddings | Difference (95% CI) |
| --- | --- | --- | --- |
| Confirmatory, clear winners (6,498 tests) | 66.6% | 71.1% | +4.5 (3.7 to 5.4) |
| Holdout, clear winners (1,403 tests) | 73.5% | 77.0% | +3.5 (1.8 to 5.1) |
| Confirmatory, all pairs | 58.6% | 61.2% | |
| Confirmatory, log loss (coin flip 0.693) | 0.670 | 0.652 | |

Embeddings were better in 1,849 tests and worse in 1,210 (p < 0.001). Confidence stayed honest
(calibration gap 0.7 points on the confirmatory file, 0.9 on the holdout), and headlines never seen
in training scored 71.1% and 75.9%. Rebuilding the embeddings gave identical numbers.

**What this says about LLMs.** The gain came from a language model used as a feature maker, trained
on real outcomes, not from asking a chatbot. That matches published work on this archive, where
prompting LLMs did worst and models trained on past tests did best.

## References

- Matias, Munger, Aubin Le Quere and Ebersole (2021). The Upworthy Research Archive, a time series of 32,487 experiments in U.S. media. Scientific Data.
- Xiao et al. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE models). arXiv:2309.07597.
- Ye, Yoganarasimhan and Zheng (2025). LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments. Marketing Science.
- Hutto and Gilbert (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.
