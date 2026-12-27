"""
Stage 8 (development): predict which headline wins, using ONLY the exploratory file.

The confirmatory and holdout files are not touched here. This script picks the model settings
with 5-fold cross-validation, where whole tests stay together in one fold.

Compared:
  Coin flip                 50%
  Longer headline wins      a simple rule people believe
  Older headline wins       A = the package written first; a non-text habit in this data
  Text model (features)     pairwise logistic regression on simple features
  Text model (+ words)      same, plus which words and word pairs appear

Run:  python scripts/develop_headline_picker.py        (about 2 minutes)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.headlines import load_packages, build_pairs, HeadlineModel, score, clear_weights, fit_scale

DATA = Path("data/upworthy")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)


def rules(pairs):
    la, lb = pairs.headline_a.str.len(), pairs.headline_b.str.len()
    return {"Coin flip": np.full(len(pairs), 0.5),
            "Longer headline wins": np.where(lb > la, 0.75, np.where(lb < la, 0.25, 0.5)),
            "Older headline wins": np.full(len(pairs), 0.25)}


def cv(pairs, make, train_on="all", folds=5, raw=False):
    p = np.full(len(pairs), np.nan)
    for tr, te in GroupKFold(folds).split(pairs, groups=pairs.test_id):
        t = pairs.iloc[tr]
        if train_on == "clear":
            w = clear_weights(t)
            keep = w > 0
            m = make().fit(t[keep], sample_weight=w[keep])
        else:
            m = make().fit(t, sample_weight=t.weight)
        p[te] = m.raw_score(pairs.iloc[te]) if raw else m.prob_b_wins(pairs.iloc[te])
    return p


def main():
    pairs = build_pairs(load_packages(DATA / "exploratory.csv"))
    s = score(pairs, np.full(len(pairs), 0.5))
    print(f"Exploratory: {s['n_pairs']} pairs from {s['n_tests']} tests; "
          f"{s['n_clear']} pairs with a clear winner in {s['n_tests_clear']} tests")
    rows = []
    for name, p in rules(pairs).items():
        rows.append(dict(model=name, train_on="-", C=np.nan, **score(pairs, p)))
    for use_words in [False, True]:
        for C in ([0.01, 0.1, 1.0] if not use_words else [0.1, 0.3, 1.0, 3.0]):
            for train_on in ["all", "clear"]:
                p = cv(pairs, lambda: HeadlineModel(use_words=use_words, C=C), train_on)
                name = "Text model (+ words)" if use_words else "Text model (features)"
                rows.append(dict(model=name, train_on=train_on, C=C, **score(pairs, p)))
                print(f"  {name:24s} train={train_on:5s} C={C:<5} clear_acc={rows[-1]['clear_acc']:.3f} "
                      f"all_acc={rows[-1]['all_acc']:.3f} log_loss={rows[-1]['log_loss']:.4f}")
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "headline_picker_cross_validation.csv", index=False)
    print("\n" + R[["model", "train_on", "C", "clear_acc", "all_acc", "log_loss"]].round(4).to_string(index=False))

    # choose: best clear-pair accuracy among text models; ties broken by log loss
    text = R[R.model.str.startswith("Text")].sort_values(["clear_acc", "log_loss"], ascending=[False, True])
    best = text.iloc[0]
    choice = dict(use_words=bool(best.model.endswith("words)")), C=float(best.C), train_on=best.train_on)
    # calibration: one scale factor, learned on the held-out-fold scores of the chosen settings
    raw = cv(pairs, lambda: HeadlineModel(use_words=choice["use_words"], C=choice["C"]), choice["train_on"], raw=True)
    choice["scale"] = fit_scale(raw, pairs)
    before = score(pairs, 1 / (1 + np.exp(-raw)))["log_loss"]
    after = score(pairs, 1 / (1 + np.exp(-choice["scale"] * raw)))["log_loss"]
    print(f"Calibration scale {choice['scale']:.3f}: log loss {before:.4f} -> {after:.4f} (coin flip 0.6931)")
    json.dump(choice, open(OUT / "headline_picker_settings.json", "w"), indent=2)
    print(f"\nChosen on exploratory data only: {choice}")

    # explain: fit chosen settings on all exploratory pairs, show strongest simple features
    m = HeadlineModel(use_words=choice["use_words"], C=choice["C"], scale=choice["scale"])
    w = clear_weights(pairs) if choice["train_on"] == "clear" else pairs.weight.to_numpy()
    keep = w > 0
    m.fit(pairs[keep], sample_weight=w[keep])
    print("\nStrongest simple features (+ helps the headline win):")
    print(m.top_features(12).round(3).to_string())


if __name__ == "__main__":
    main()
