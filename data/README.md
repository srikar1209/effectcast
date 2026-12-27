# Data

The raw data is not in this repo (it is large and belongs to its authors). The tool and the app work without it.
You only need it to rebuild the results.

| File here | Download | Used for |
|---|---|---|
| `asos.parquet` | `asos_digital_experiments_dataset.parquet` from [osf.io/64jsb](https://osf.io/64jsb/) | forecast, planner |
| `upworthy/exploratory.csv` | `upworthy-archive-exploratory-packages-03.12.2020.csv` from [osf.io/jd64p](https://osf.io/jd64p/) | building the headline picker and bandit |
| `upworthy/confirmatory.csv` | `upworthy-archive-confirmatory-packages-03.12.2020.csv`, same place | locked test |
| `upworthy/holdout.csv` | `upworthy-archive-holdout-packages-03.12.2020.csv`, same place | final check |

The Upworthy files are in the `upworthy-archive-datasets` folder on OSF. They are optional: without them, the
headline and bandit steps are skipped.
