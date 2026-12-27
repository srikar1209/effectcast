"""
Stage 9, step 2 (development): do "meaning numbers" (embeddings) help pick winning headlines?
Uses ONLY the exploratory file, with the same 5 folds (tests kept together) as Stage 8.

Compared (all trained on clear pairs, like the frozen Stage 8 model):
  Text model (Stage 8, frozen)      simple features + word counts, C = 0.3
  Embeddings only                 just the 384 meaning numbers
  Text model + embeddings         both together; grid over C and the embedding block weight

Run:  python scripts/develop_embedding_picker.py        (after embed_headlines.py; about 3 minutes)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.headlines import load_packages, build_pairs, HeadlineModel, score, clear_weights, fit_scale
from effectcast.headlines_embed import EmbedHeadlineModel, load_embeddings

DATA, OUT = Path("data/upworthy"), Path("outputs")


def cv(pairs, make, raw=False):
    p = np.full(len(pairs), np.nan)
    for tr, te in GroupKFold(5).split(pairs, groups=pairs.test_id):
        t = pairs.iloc[tr]
        w = clear_weights(t)
        m = make().fit(t[w > 0], sample_weight=w[w > 0])
        p[te] = m.raw_score(pairs.iloc[te]) if raw else m.prob_b_wins(pairs.iloc[te])
    return p


def main():
    pairs = build_pairs(load_packages(DATA / "exploratory.csv"))
    lookup = load_embeddings()
    frozen = json.load(open(OUT / "headline_picker_settings.json"))
    configs = [("Text model (Stage 8, frozen)", dict(kind="text", C=frozen["C"]))]
    configs += [("Embeddings only", dict(kind="emb", C=C)) for C in [0.001, 0.003, 0.01, 0.03, 0.1]]
    configs += [("Text model + embeddings", dict(kind="both", C=C, embed_weight=ew))
                for C in [0.1, 0.3, 1.0] for ew in [0.01, 0.03, 0.1, 0.3]]

    def maker(cfg):
        if cfg["kind"] == "text":
            return lambda: HeadlineModel(use_words=True, C=cfg["C"])
        return lambda: EmbedHeadlineModel(use_words=True, C=cfg["C"], use_text=cfg["kind"] == "both",
                                          embed_weight=cfg.get("embed_weight", 1.0), lookup=lookup)

    rows = []
    for name, cfg in configs:
        s = score(pairs, cv(pairs, maker(cfg)))
        rows.append(dict(model=name, C=cfg["C"], embed_weight=cfg.get("embed_weight", np.nan), **s))
        print(f"  {name:28s} C={cfg['C']:<5} w={cfg.get('embed_weight', '-'):<4} "
              f"clear_acc={s['clear_acc']:.3f} all_acc={s['all_acc']:.3f} log_loss={s['log_loss']:.4f}")
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "embedding_picker_cross_validation.csv", index=False)

    # choose among the NEW models only (embeddings only, text + embeddings): best clear-pair accuracy,
    # ties broken by log loss; then one calibration scale from the held-out-fold scores
    new = R[R.model != "Text model (Stage 8, frozen)"].sort_values(["clear_acc", "log_loss"], ascending=[False, True])
    best = new.iloc[0]
    cfg = dict(kind="emb" if best.model == "Embeddings only" else "both", C=float(best.C),
               embed_weight=1.0 if np.isnan(best.embed_weight) else float(best.embed_weight))
    raw = cv(pairs, maker(cfg), raw=True)
    cfg["scale"] = fit_scale(raw, pairs)
    cfg["embed_model"] = "BAAI/bge-small-en-v1.5"
    json.dump(cfg, open(OUT / "embedding_picker_settings.json", "w"), indent=2)
    after = score(pairs, 1 / (1 + np.exp(-cfg["scale"] * raw)))
    print(f"\nChosen on exploratory data only: {cfg}")
    print(f"Calibrated: clear_acc {after['clear_acc']:.3f}, log loss {after['log_loss']:.4f} (coin flip 0.6931)")


if __name__ == "__main__":
    main()
