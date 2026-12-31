# Review notes

What was locked and when, what was checked, and what changed afterwards.

The model settings were frozen on 2026-12-21 (see [`PREREGISTRATION.json`](../preregistration/PREREGISTRATION.json)) before the ABM was run
on real ASOS treatment data. `scripts/run_all.py` checks that the frozen model files
(`effectcast/abm.py`, `effectcast/calibrate.py`, `scripts/calibrate_abm.py`) still have the
registered fingerprints, and stops if they do not.

The pre-launch planner was frozen separately on 2026-12-24 ([`PREREGISTRATION_PRELAUNCH.json`](../preregistration/PREREGISTRATION_PRELAUNCH.json):
`effectcast/prelaunch.py`, `scripts/validate_test_planner.py`) after a smoke test on 4 fake tests only.
`scripts/run_all.py` checks both files. `scripts/check_planner_new_lengths.py` was added AFTER seeing the frozen
Stage 7 results and is labeled exploratory everywhere.

The headline picker was frozen on 2026-12-25 ([`PREREGISTRATION_WINNER.json`](../preregistration/PREREGISTRATION_WINNER.json): `effectcast/headlines.py`,
`scripts/develop_headline_picker.py`, `scripts/evaluate_headline_picker.py`, and the settings file the development
script writes). The confirmatory and holdout files were read by no script before that; the test
script was smoke-tested on splits of the exploratory file. One change was made before freezing,
after the smoke test only: calibration is checked on confidence in the pick (the model ignores which
headline is older). `scripts/check_headline_learning_curve.py` was added after the locked results and is
labeled exploratory.

Reproducibility note: on a fresh rebuild, the development script re-created the settings file with the
calibration scale different in the 11th decimal (0.47178903163 vs 0.47178903162, solver noise). All
Stage 8 results matched to 1e-14 and the shipped model file was byte-identical. `scripts/run_all.py` therefore
checks the committed frozen copy (`results/headline_picker_settings.json`) against the registered hash, and
the re-created file against that copy by value (tolerance 1e-8).

Embeddings (Stage 9) were frozen on 2026-12-25 ([`PREREGISTRATION_EMBED.json`](../preregistration/PREREGISTRATION_EMBED.json): `effectcast/headlines_embed.py`,
the three Stage 9 scripts and `results/embedding_picker_settings.json`). The development grid was widened once,
on exploratory data only, because the first best value sat at its edge. Embedding the confirmatory and
holdout headlines used only their text, never their clicks. A rerun gave identical embeddings (max
difference 0), settings, results and saved model. The embedding model is downloaded from Hugging Face,
so `scripts/run_all.py` needs network access to huggingface.co and *.hf.co for Stage 9.

The bandit (Stage 10) was frozen on 2026-12-26 ([`PREREGISTRATION_BANDIT.json`](../preregistration/PREREGISTRATION_BANDIT.json): `effectcast/bandit.py`,
the development and test scripts, and `results/bandit_settings.json`). It was developed on the
exploratory file with out-of-fold picker scores; the test script was smoke-tested on splits of that
file only. The fast belief formulas match a plain matrix version (unit test), and simulated tests have
the same spread between headlines as real ones (holdout: 3.78 vs 3.98 times noise). The results are a
simulation built from real tests, not a live experiment. The picker's accuracy on these files was
already known; the bandit had not been run on them. `scripts/check_bandit_unseen_stories.py` was added after the
locked results and is labeled exploratory.

**File names.** On 2026-12-27 all files were renamed for readability (they were named by build day).
In the locked files only file names and "Day N" labels (now "Stage N") changed; this was checked by
applying the same name list to the original files and comparing byte for byte. Each pre-registration
keeps the original names and fingerprints under `code_hashes_when_frozen`.

## What the full review checked

| Area | Check | Result |
| --- | --- | --- |
| Leakage | Forecasts use only the first 25% of the treatment data | Passed. Test `test_forecast_never_sees_the_future` changes all later data and the forecast stays identical. |
| Leakage | Methods that learn from other tests never learn from the test they predict | Passed. Test `test_learning_never_uses_the_test_being_predicted`. |
| Leakage | Shopper behavior used by the ABM comes from early control data only | Passed (by design: `shopper_params_early.csv`). |
| Consistency | Stage 1 and Stage 2 pick the same "early" point for every series | Passed. Test `test_exploration_and_baselines_agree_on_the_early_point`. |
| Consistency | Each real series lines up with the time grid of its shape curves | Added as a hard check in `backtest_abm_on_asos.py`. |
| Math | Noise matrix is always invertible | Passed. Test `test_noise_matrix_is_always_valid`. |
| Math | Calibration recovers a known effect with no noise | Passed. Test `test_recovers_known_effect_without_noise`. |
| Math | Straight-line shortcut vs full ABM | Max error 0.15% of the effect at realistic sizes (checked on Stage 4). |
| Data | Counts are cumulative | Control: always. Treatment: drops once, by under 0.5%, in 2 of 99 test-variants (a source-data glitch). Kept; see [data_quality_report.md](data_quality_report.md). |
| Reproducibility | Every reported number comes from a saved script | Fixed: three numbers were first made by one-off commands; now in `summarize_calibration.py` and `analyze_forecast_errors.py`. |

## Changes made after pre-registration (none change a model setting)

1. Added `scripts/summarize_calibration.py`: the conformal layer on fake tests and the paired ABM vs B2 test,
   which were first computed in a one-off command on Stage 4.
2. Added `scripts/analyze_forecast_errors.py`: the error breakdown and the Stage 5 chart (were one-off commands).
3. Added `scripts/data_quality.py`: data quality report.
4. `scripts/backtest_abm_on_asos.py`: two safety checks (time grids must match) and three extra saved columns
   (prior sizes and variant id, for the demo app). Forecasts are unchanged.
5. Added `scripts/run_all.py`, new tests, the demo app, and documentation.
6. Added `scripts/plot_shopper_rules.py`: the Stage 3 example chart (was a one-off command).
7. Turned the research code into a tool for new tests (`effectcast/forecast.py`, `cli.py`,
   `fit_shoppers.py`, `example.py`, `priors.json`). It reuses the frozen model files unchanged.
   `fit_shoppers.py` re-implements the Stage 3 shopper fit inside the package; a test checks that it
   gives exactly the same numbers as the validated Stage 3 code.
8. The tool's range for the returning-shopper effect got its own width (2.18 vs 1.32 for the
   end-of-test forecast), learned on the 100 fake novelty tests, because reusing the end-of-test width
   caught the truth only 50% of the time. Then checked on 40 NEW made-up tests: 82.5% coverage.
9. Advice is based on the end-of-test forecast (validated on real data), not on the returning-shopper
   number. Reason: on real ASOS tests the model explains most effects as first-visit effects, so the
   returning-shopper effect is near zero and unclear; but after a launch NEW customers keep getting the
   first-visit part. Basing advice on the returning-shopper number alone would be too negative.

10. 2026-12-31: added `scripts/check_lasting_effect.py`. The returning-shopper ("lasting") effect is barely
    better than always guessing zero, so it is now experimental and not used for advice. The app, command
    line, memo and README were changed to say so. The frozen files and the ASOS backtest are unchanged.

## Corrections to earlier statements

- The README and forecast report said the model "splits the novelty boost from the lasting effect" and that
  this was its unique value. That was too strong. The first check used a weak rival; see note 10.

- Stage 1 said counts "never go down in 100% of series". That was checked for control counts only.
  Treatment counts drop once in 2 test-variants (by 0.2% and 0.4%).

## Known small leak (documented, not fixed)

- Stage 3: the pull strength toward typical values (0.003) was chosen on one half of tests and used on
  the other, but "typical values" for one half include the other half's full control data.
  The effect is very small and it only touches the shopper model, not treatment data.
