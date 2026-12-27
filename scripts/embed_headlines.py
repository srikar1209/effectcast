"""
Stage 9, step 1: turn every headline into "meaning numbers" (an embedding), once, and save them.

Model: BAAI/bge-small-en-v1.5 (384 numbers per headline, small and widely used), run with fastembed
(ONNX, no GPU). Only the headline TEXT is used here, never the clicks, so embedding the
confirmatory and holdout headlines now does not reveal any results.

Run:  python scripts/embed_headlines.py      (about 25 minutes on 2 cores; skipped if done)
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.headlines import load_packages, build_pairs
from effectcast.headlines_embed import EMBED_MODEL, EMBED_FILE, embed

DATA = Path("data/upworthy")


def main():
    if EMBED_FILE.exists():
        print(f"{EMBED_FILE} already exists; delete it to rebuild.")
        return
    heads = set()
    for f in ["exploratory", "confirmatory", "holdout"]:
        p = build_pairs(load_packages(DATA / f"{f}.csv"))
        heads |= set(p.headline_a) | set(p.headline_b)
    heads = sorted(heads)
    print(f"Embedding {len(heads)} headlines with {EMBED_MODEL} ...")
    t = time.time()
    E = embed(heads)
    EMBED_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(EMBED_FILE, headlines=np.array(heads, dtype=object), vectors=E.astype(np.float32))
    print(f"Saved {E.shape} to {EMBED_FILE} in {(time.time() - t) / 60:.1f} min")


if __name__ == "__main__":
    main()
