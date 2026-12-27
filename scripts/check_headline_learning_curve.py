"""
Stage 8 extra check (EXPLORATORY: added AFTER seeing the locked results).

The holdout accuracy (73.5%) was higher than the confirmatory accuracy (66.6%). The final model
learned from about 5x more tests. Is "more past tests -> better picks" real?

  - Split the confirmatory tests in two halves (by test). Test on half 2 only.
  - Train on: exploratory only, then exploratory + 25%, 50%, 100% of half 1.
  - Same settings and calibration scale as the frozen model.
Also checks leakage: tests about stories (image or intro text) never seen in training.

Run:  python scripts/check_headline_learning_curve.py     (about 2 minutes)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.headlines import load_packages, build_pairs, HeadlineModel, score, clear_weights

DATA, OUT = Path("data/upworthy"), Path("outputs")


def fit(pairs, choice):
    w = clear_weights(pairs)
    return HeadlineModel(use_words=choice["use_words"], C=choice["C"], scale=choice["scale"]).fit(
        pairs[w > 0], sample_weight=w[w > 0])


def seen_story(raw_test, raw_train):
    imgs, ledes = set(raw_train.eyecatcher_id.dropna()), set(raw_train.lede.dropna().str.strip())
    g = raw_test.groupby("clickability_test_id")
    return (g.eyecatcher_id.agg(lambda s: bool(set(s.dropna()) & imgs)) |
            g.lede.agg(lambda s: bool(set(s.dropna().str.strip()) & ledes)))


def main():
    choice = json.load(open(OUT / "headline_picker_settings.json"))
    exp = build_pairs(load_packages(DATA / "exploratory.csv"))
    conf = build_pairs(load_packages(DATA / "confirmatory.csv"))
    tests = np.array(sorted(conf.test_id.unique()))
    rng = np.random.default_rng(0)
    rng.shuffle(tests)
    half1, half2 = tests[: len(tests) // 2], tests[len(tests) // 2:]
    test = conf[conf.test_id.isin(half2)].copy()
    test["weight"] = 1 / test.groupby("test_id").test_id.transform("size")
    rows = []
    for frac in [0, 0.25, 0.5, 1.0]:
        extra = conf[conf.test_id.isin(half1[: int(frac * len(half1))])]
        train = pd.concat([exp, extra], ignore_index=True)
        train["weight"] = 1 / train.groupby("test_id").test_id.transform("size")
        s = score(test, fit(train, choice).prob_b_wins(test))
        rows.append(dict(train_tests=int(train.test_id.nunique()), **s))
        print(f"  trained on {rows[-1]['train_tests']:5d} tests -> clear-pair accuracy {s['clear_acc']:.3f}, "
              f"log loss {s['log_loss']:.4f}")
    L = pd.DataFrame(rows)
    L.to_csv(OUT / "headline_learning_curve.csv", index=False)

    # leakage check on the holdout with the shipped model
    raw = {f: pd.read_csv(DATA / f"{f}.csv", low_memory=False) for f in ["exploratory", "confirmatory", "holdout"]}
    seen = seen_story(raw["holdout"], pd.concat([raw["exploratory"], raw["confirmatory"]]))
    hold = build_pairs(load_packages(DATA / "holdout.csv"))
    p = HeadlineModel.from_json(Path(__file__).resolve().parents[1] / "effectcast" / "headline_model.json").prob_b_wins(hold)
    out = []
    for flag in [True, False]:
        m = hold.test_id.map(seen).to_numpy() == flag
        sub = hold[m].copy()
        sub["weight"] = 1 / sub.groupby("test_id").test_id.transform("size")
        s = score(sub, p[m])
        out.append(dict(story_seen_in_training=flag, **s))
        print(f"  holdout tests whose story was {'SEEN' if flag else 'NOT seen'} in training: "
              f"clear-pair accuracy {s['clear_acc']:.3f} ({s['n_tests_clear']} tests)")
    pd.DataFrame(out).to_csv(OUT / "headline_unseen_stories.csv", index=False)


if __name__ == "__main__":
    main()
