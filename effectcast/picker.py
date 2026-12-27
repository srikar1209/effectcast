"""
Save and load the headline picker models for the tool.

Two shipped models (both trained on the Upworthy exploratory + confirmatory files):
  headline_model.json        text model (Stage 8): instant, no download
  headline_model_embed.json  text model + embeddings (Stage 9): more accurate; downloads the
                             embedding model (BAAI/bge-small-en-v1.5, about 70 MB) the first time
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .headlines import HeadlineModel, handcrafted, HANDCRAFTED_NAMES, load_model as load_text_model

EMBED_PATH = Path(__file__).with_name("headline_model_embed.json")


def save_embed_model(model, path=EMBED_PATH, meta=None):
    """Store the text part with the usual JSON format, plus the embedding settings in meta."""
    meta = dict(meta or {})
    meta.update(embed_weight=model.embed_weight, use_text=model.use_text, esd=model.esd_.tolist(),
                n_text_features=int(len(model.coef_) - len(model.esd_)))
    model.to_json(path, meta=meta)


def load_embed_model(path=EMBED_PATH):
    from .headlines_embed import EmbedHeadlineModel
    base = HeadlineModel.from_json(path)
    m = EmbedHeadlineModel(use_words=base.use_words, C=base.C, min_df=base.min_df, scale=base.scale,
                           use_text=base.meta["use_text"], embed_weight=base.meta["embed_weight"], lookup={})
    m.mu_, m.sd_, m.coef_, m.meta = base.mu_, base.sd_, base.coef_, base.meta
    m.esd_ = np.array(base.meta["esd"])
    if base.use_words:
        m.vec_ = base.vec_
    return m


def compare_headlines(headline_a, headline_b, use_embeddings=False):
    """
    Chance that headline B gets more clicks than headline A, plus what pushed the answer.
    Reasons: simple features one by one, then "word choice" and "meaning (embeddings)" as totals.
    """
    model = load_embed_model() if use_embeddings else load_text_model()
    pair = pd.DataFrame(dict(headline_a=[headline_a], headline_b=[headline_b]))
    p = float(model.prob_b_wins(pair)[0])
    k = len(HANDCRAFTED_NAMES)
    Fa, Fb = handcrafted([headline_a]).iloc[0], handcrafted([headline_b]).iloc[0]
    push = pd.Series(model.scale * model.coef_[:k] * (Fb - Fa).to_numpy() / model.sd_, HANDCRAFTED_NAMES)
    total = math.log(p / (1 - p))
    if use_embeddings:
        e = model._emb([headline_b])[0] - model._emb([headline_a])[0]
        push["meaning (embeddings)"] = float(model.scale * model.coef_[-len(model.esd_):] @
                                             (model.embed_weight * e / model.esd_))
    push["word choice"] = total - float(push.sum())
    push = push[push.abs() > 1e-9].sort_values(key=abs, ascending=False)
    return p, push, model.meta
