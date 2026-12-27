"""
Headline picker, version 2: the same pairwise model, plus "meaning numbers" (embeddings).

Word counts (TF-IDF) see "amazing" and "incredible" as unrelated words. An embedding model turns a
whole headline into 384 numbers so that headlines with similar meaning get similar numbers.
Here we add (embedding of B - embedding of A) as extra features to the frozen text model.

Embedding model: BAAI/bge-small-en-v1.5 through fastembed (ONNX, CPU). It is downloaded from
Hugging Face the first time it is used.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from .headlines import HeadlineModel

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_FILE = Path("outputs") / "headline_embeddings.npz"


def embed(headlines, batch_size=256):
    """Unit-length embeddings, one row per headline."""
    from fastembed import TextEmbedding
    model = TextEmbedding(EMBED_MODEL)
    E = np.array(list(model.embed(list(headlines), batch_size=batch_size)), dtype=np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def load_embeddings(path=EMBED_FILE):
    z = np.load(path, allow_pickle=True)
    return {h: v for h, v in zip(z["headlines"], z["vectors"])}


@dataclass
class EmbedHeadlineModel(HeadlineModel):
    """
    use_text:     include the frozen text model's features (simple features + word counts)
    embed_weight: how strongly the embedding block counts (each of its 384 differences is first
                  scaled to standard deviation 1 on the training pairs, then multiplied by this)
    """
    use_text: bool = True
    embed_weight: float = 1.0
    lookup: dict = None

    def _emb(self, headlines):
        missing = [h for h in dict.fromkeys(headlines) if h not in self.lookup]
        if missing:                                   # new headlines (tool use): embed them now
            for h, v in zip(missing, embed(missing)):
                self.lookup[h] = v
        return np.array([self.lookup[h] for h in headlines])

    def _diff(self, pairs, fit=False):
        D = self._emb(list(pairs.headline_b)) - self._emb(list(pairs.headline_a))
        if fit:
            self.esd_ = D.std(0) + 1e-9
        E = sparse.csr_matrix(self.embed_weight * D / self.esd_)
        if not self.use_text:
            if fit:                                   # keep the parent's attributes consistent
                self.mu_, self.sd_ = np.zeros(0), np.ones(0)
            return E
        return sparse.hstack([super()._diff(pairs, fit=fit), E]).tocsr()
