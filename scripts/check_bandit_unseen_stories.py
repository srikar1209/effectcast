"""
Stage 10 extra check (EXPLORATORY: added AFTER seeing the locked results).

Upworthy tested the same story many times, so the picker saw most holdout stories (image or intro
text) in training. Does the bandit's head start still help on stories the picker never saw?

Run:  python scripts/check_bandit_unseen_stories.py      (after evaluate_bandit.py; a few seconds)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_headline_learning_curve import seen_story, DATA, OUT


def main():
    raw = {f: pd.read_csv(DATA / f"{f}.csv", low_memory=False) for f in ["exploratory", "confirmatory", "holdout"]}
    seen = seen_story(raw["holdout"], pd.concat([raw["exploratory"], raw["confirmatory"]]))
    W = pd.read_csv(OUT / "bandit_tests_by_method_holdout_tests.csv").pivot(index="test_id", columns="method", values="lift")
    rng, rows = np.random.default_rng(0), []
    for flag in [True, False]:
        w = W[W.index.map(seen).to_numpy() == flag]
        d = (w["Bandit + embedding picker"] - w["Bandit, cold start"]).to_numpy()
        lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)], [2.5, 97.5])
        rows.append(dict(story_seen_in_training=flag, tests=len(w), bandit_picker=w["Bandit + embedding picker"].mean(),
                         bandit_cold=w["Bandit, cold start"].mean(), diff=d.mean(), lo=lo, hi=hi))
        print(f"  story {'seen' if flag else 'NOT seen'} in training ({len(w)} tests): bandit + picker {100 * rows[-1]['bandit_picker']:.1f}%, "
              f"cold {100 * rows[-1]['bandit_cold']:.1f}%, head start worth {100 * d.mean():+.2f} points (95% CI {100 * lo:+.2f} to {100 * hi:+.2f})")
    pd.DataFrame(rows).to_csv(OUT / "bandit_unseen_stories.csv", index=False)


if __name__ == "__main__":
    main()
