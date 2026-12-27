"""Checks for the headline-winner model (effectcast/headlines.py). No Upworthy files needed."""

import numpy as np
import pandas as pd
import pytest

from effectcast.headlines import (handcrafted, build_pairs, score, clear_weights, HeadlineModel,
                                  load_model, compare, HANDCRAFTED_NAMES)


def packages():
    """Two tiny tests. Test t1: 3 headlines on one image; test t2: 2 images with 1 headline each."""
    return pd.DataFrame(dict(
        clickability_test_id=["t1", "t1", "t1", "t2", "t2"],
        eyecatcher_id=["i1", "i1", "i1", "i2", "i3"],
        headline=["Old one", "Why this matters?", "9 things you need to see", "X", "Y"],
        impressions=[10000, 10000, 10000, 5000, 5000],
        clicks=[100, 140, 100, 50, 60],
        created_at=pd.to_datetime(["2014-01-20", "2014-01-21", "2014-01-22", "2014-02-01", "2014-02-02"])))


def test_features_basic():
    f = handcrafted(["Why Would You Do This?", "7 Amazing Photos!"])
    assert list(f.columns) == HANDCRAFTED_NAMES
    assert f.loc[0, "question"] == 1 and f.loc[0, "you"] == 1 and f.loc[0, "wh_word"] == 1
    assert f.loc[1, "has_number"] == 1 and f.loc[1, "starts_number"] == 1 and f.loc[1, "exclaim"] == 1


def test_pairs_only_same_test_same_image_and_no_ties():
    pairs = build_pairs(packages())
    # t1: 3 headlines -> 3 pairs, minus the tie ("Old one" vs "9 things", both 100 clicks) = 2; t2: different images -> 0
    assert len(pairs) == 2 and set(pairs.test_id) == {"t1"}
    first = pairs.iloc[0]
    assert first.headline_a == "Old one" and first.headline_b == "Why this matters?" and first.b_wins == 1
    assert first.z > 1.96 and first.clear
    assert pairs.weight.sum() == pytest.approx(1.0)        # each test counts once


def test_score_and_clear_weights():
    pairs = build_pairs(packages())
    s = score(pairs, np.where(pairs.b_wins == 1, 0.9, 0.1))
    assert s["clear_acc"] == 1.0 and s["all_acc"] == 1.0
    assert score(pairs, np.full(len(pairs), 0.5))["log_loss"] == pytest.approx(np.log(2))
    w = clear_weights(pairs)
    assert w[pairs.clear.to_numpy()].sum() == pytest.approx(pairs[pairs.clear].test_id.nunique())


def test_model_is_symmetric_and_saves(tmp_path):
    rng = np.random.default_rng(0)
    words = ["you", "this", "why", "watch", "amazing", "people", "never", "here's", "what", "video"]
    rows = []
    for t in range(80):
        a = " ".join(rng.choice(words, 5))
        b = a + " 7 photos"                        # B always adds a number: make it win
        rows.append(dict(test_id=f"t{t}", headline_a=a, headline_b=b, b_wins=1, clear=True, weight=1.0))
        rows.append(dict(test_id=f"t{t}", headline_a=b + " x", headline_b=a + " x", b_wins=0, clear=True, weight=1.0))
    pairs = pd.DataFrame(rows)
    m = HeadlineModel(use_words=True, C=1.0, min_df=1).fit(pairs)
    p = m.prob_b_wins(pairs)
    flipped = pairs.rename(columns={"headline_a": "headline_b", "headline_b": "headline_a"})
    assert np.allclose(p, 1 - m.prob_b_wins(flipped))      # swapping A and B flips the chance
    assert np.mean((p > 0.5) == (pairs.b_wins == 1)) > 0.9
    m.to_json(tmp_path / "m.json")
    assert np.allclose(p, HeadlineModel.from_json(tmp_path / "m.json").prob_b_wins(pairs))


def test_shipped_model_and_compare():
    m = load_model()
    assert m.meta["tests"] > 10000 and 0.5 < m.meta["holdout_clear_accuracy"] < 1
    p, push = compare("Why We Need More Women In Science",
                      "9 Women Scientists Who Changed The World And You've Never Heard Of Them", m)
    assert 0 < p < 1
    p2, _ = compare("9 Women Scientists Who Changed The World And You've Never Heard Of Them",
                    "Why We Need More Women In Science", m)
    assert p2 == pytest.approx(1 - p)
    assert compare("Same headline", "Same headline", m)[0] == pytest.approx(0.5)


def test_cli_compare(capsys):
    from effectcast.cli import main
    assert main(["compare", "Old headline here", "You Won't Believe This New Headline"]) == 0
    assert "Chance B gets more clicks" in capsys.readouterr().out
    assert main(["compare", " ", "x"]) == 2
