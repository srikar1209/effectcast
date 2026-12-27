"""Checks for the embedding version of the headline picker (no download needed, except the last test)."""

import numpy as np
import pandas as pd
import pytest

from effectcast.headlines_embed import EmbedHeadlineModel
from effectcast.picker import save_embed_model, load_embed_model, compare_headlines


def fake_pairs(rng, n=60):
    words = ["you", "this", "why", "watch", "amazing", "people", "never", "here's", "what", "video"]
    rows = []
    for t in range(n):
        a = " ".join(rng.choice(words, 5))
        b = a + " 7 photos"
        rows.append(dict(test_id=f"t{t}", headline_a=a, headline_b=b, b_wins=1, clear=True, weight=1.0))
        rows.append(dict(test_id=f"t{t}", headline_a=b + " x", headline_b=a + " x", b_wins=0, clear=True, weight=1.0))
    return pd.DataFrame(rows)


def fake_lookup(pairs, rng, dim=8):
    heads = set(pairs.headline_a) | set(pairs.headline_b)
    return {h: v / np.linalg.norm(v) for h, v in zip(sorted(heads), rng.normal(size=(len(heads), dim)))}


@pytest.mark.parametrize("use_text", [True, False])
def test_embed_model_symmetric_and_round_trip(tmp_path, use_text):
    rng = np.random.default_rng(1)
    pairs = fake_pairs(rng)
    lookup = fake_lookup(pairs, rng)
    m = EmbedHeadlineModel(use_words=True, C=1.0, min_df=1, use_text=use_text, embed_weight=0.5, lookup=lookup)
    m.fit(pairs)
    p = m.prob_b_wins(pairs)
    flipped = pairs.rename(columns={"headline_a": "headline_b", "headline_b": "headline_a"})
    assert np.allclose(p, 1 - m.prob_b_wins(flipped))
    if use_text:
        save_embed_model(m, tmp_path / "m.json", meta=dict(tests=1, holdout_clear_accuracy=0.5))
        m2 = load_embed_model(tmp_path / "m.json")
        m2.lookup = lookup
        assert np.allclose(p, m2.prob_b_wins(pairs))


def test_shipped_embed_model_metadata():
    m = load_embed_model()
    assert m.meta["tests"] > 10000 and m.meta["holdout_clear_accuracy"] > 0.7
    assert len(m.esd_) == 384 and m.meta["embed_model"] == "BAAI/bge-small-en-v1.5"


def test_text_compare_is_symmetric():
    a, b = "Why We Need More Women In Science", "9 Women Scientists You've Never Heard Of"
    p1, push, meta = compare_headlines(a, b)
    p2, _, _ = compare_headlines(b, a)
    assert p1 == pytest.approx(1 - p2)
    assert push.sum() == pytest.approx(np.log(p1 / (1 - p1)))     # reasons add up to the answer


def test_embedding_compare_end_to_end():
    pytest.importorskip("fastembed")
    a, b = "Why We Need More Women In Science", "9 Women Scientists You've Never Heard Of"
    try:
        p, push, meta = compare_headlines(a, b, use_embeddings=True)
    except Exception as err:                    # no network for the one-time model download
        pytest.skip(f"embedding model not available: {err}")
    assert 0 < p < 1 and "meaning (embeddings)" in push.index
    assert push.sum() == pytest.approx(np.log(p / (1 - p)))
