"""
Stage 9, step 4: save the text + embeddings model for the tool.

Same settings and training as the holdout model in evaluate_embedding_picker.py (exploratory + confirmatory,
calibration scale re-learned by 5-fold CV). Checks that it reproduces the holdout result.

Run:  python scripts/save_embedding_picker.py        (about 3 minutes)
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from effectcast.headlines import load_packages, build_pairs, score
from effectcast.headlines_embed import load_embeddings
from effectcast.picker import save_embed_model, load_embed_model, EMBED_PATH
from evaluate_embedding_picker import train, learn_scale

DATA, OUT = Path("data/upworthy"), Path("outputs")


def main():
    cfg = json.load(open(OUT / "embedding_picker_settings.json"))
    lookup = load_embeddings()
    both = pd.concat([build_pairs(load_packages(DATA / "exploratory.csv")),
                      build_pairs(load_packages(DATA / "confirmatory.csv"))], ignore_index=True)
    hold = build_pairs(load_packages(DATA / "holdout.csv"))
    scale = learn_scale("emb", cfg, lookup, both)
    m = train("emb", cfg, lookup, both, scale)
    s = score(hold, m.prob_b_wins(hold))
    expected = pd.read_csv(OUT / "embedding_picker_results.csv").query(
        "dataset == 'Holdout' and method == 'Text model + embeddings'").clear_acc.iloc[0]
    assert abs(s["clear_acc"] - expected) < 1e-9, (s["clear_acc"], expected)
    save_embed_model(m, meta=dict(
        trained_on="Upworthy exploratory + confirmatory files", tests=int(both.test_id.nunique()),
        pairs=int(len(both)), embed_model=cfg["embed_model"],
        built_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        holdout_clear_accuracy=round(float(s["clear_acc"]), 4),
        holdout_tests_with_clear_winner=int(s["n_tests_clear"])))
    # the saved copy must give the same answers (it re-embeds nothing: uses the same vectors)
    m2 = load_embed_model()
    m2.lookup = lookup
    assert abs(score(hold, m2.prob_b_wins(hold))["clear_acc"] - s["clear_acc"]) < 1e-9
    print(f"Saved {EMBED_PATH.name}: holdout clear-pair accuracy {s['clear_acc']:.4f} (matches the locked test)")


if __name__ == "__main__":
    main()
