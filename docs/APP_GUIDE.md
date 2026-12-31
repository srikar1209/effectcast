# App guide

How to use the app and the command line. Try it online: [live demo](https://effectcast.streamlit.app/). Or start it from the repo root:

```bash
python -m pip install -e ".[app]"
streamlit run ui/app.py
```

## Tabs

| Tab | What you give | What you get |
|---|---|---|
| **Forecast your test** | a CSV of a running test (or the example) | the expected effect at the end with an 80% range, and advice |
| **Plan before launch** | test length, planned users, buy rate, smallest effect you care about | users over time, the smallest effect you can detect, the earliest safe day to read the result |
| **Real ASOS backtest** | nothing | the saved results on real tests |
| **Pick a headline** (extra) | two headlines | the chance that the new one gets more clicks, and why |
| **Smart traffic** (extra) | headlines with their views and clicks so far | how to split the next visitors |

"Also use meaning (embeddings)" is more accurate. It downloads a 70 MB model the first time.

## Command line

```bash
effectcast compare "Old headline" "New headline"                 # add --embeddings for the better model
effectcast allocate counts.csv                                   # split the next visitors
effectcast plan --days 28 --users 2000000 --baseline-rate 0.05 --target 0.02
effectcast example my_test.csv                                   # writes a made-up running test
effectcast forecast my_test.csv --planned-days 60
```

`compare`, `allocate`, `plan` and `forecast` also take `--json`. For `--embeddings`, install `".[embeddings]"`.

## File formats

**`allocate`:** one row per headline. Use 0 before launch.

```
headline,impressions,clicks
Why We Need More Women In Science,1000,9
9 Women Scientists You Should Know,1000,16
```

**`forecast`:** one row per time point, counted from the start of the test, for a yes/no metric such as "bought at least once".

| Column | Meaning |
|---|---|
| `time_since_start` | days since the test started |
| `count_c`, `count_t` | users so far in control and treatment |
| `mean_c`, `mean_t` | share of them who converted so far |
| `variance_c`, `variance_t` | optional |

## Good to know

- Use `forecast` only for a test with a fixed split. A bandit changes the split while it runs.
- The typical values come from ASOS, an online fashion store. For another product, rebuild them from your own past tests with `scripts/build_priors.py`.
- A warning appears when an effect is bigger than in 95% of the ASOS tests. The range may then be too narrow.
- The "effect once novelty is gone" is experimental. Don't use it to decide.
- Test the picker's favorite for real before you trust it.
