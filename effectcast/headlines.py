"""
Predict which headline wins an A/B test BEFORE launch, without any LLM.

Data: the Upworthy Research Archive (32,487 real headline A/B tests, 2013 to 2015).
Each test showed different "packages" (headline + image) to random visitors and counted clicks.

The task (one row = one PAIR of headlines from the same test):
  - same test (so the same visitors were randomized) and the same image (so only the headline differs)
  - A = the package created first (the "current" headline), B = a later one (the "new" headline)
  - question: will B get a higher click rate than A?

The model (a pairwise logistic regression, like ranking players in chess):
  1. turn each headline into numbers (length, question?, "you"?, numbers, sentiment, words used, ...)
  2. take the difference B - A
  3. P(B wins) = sigmoid( weights . (features_B - features_A) )
  No intercept, and every pair is also shown flipped, so the model only uses the TEXT, never the order.
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

PROBLEM_START, PROBLEM_END = "2013-06-25", "2014-01-11"   # archive team: randomization problems in this period
MIN_IMPRESSIONS = 500                                     # drop tiny packages (median is about 3,100)
CLEAR_Z = 1.96                                            # a pair has a CLEAR winner if |z| >= 1.96

# ---------------------------------------------------------------- data


def load_packages(path):
    """Read one archive file and clean it. Returns one row per (test, headline, image)."""
    d = pd.read_csv(path, low_memory=False)
    d["created_at"] = pd.to_datetime(d.created_at, format="ISO8601")
    d = d.dropna(subset=["headline", "eyecatcher_id", "clickability_test_id"])
    d = d[(d.created_at < PROBLEM_START) | (d.created_at >= PROBLEM_END)]
    d["headline"] = d.headline.astype(str).str.strip()
    # the same headline + image listed twice in one test = the same stimulus: add them up
    d = (d.groupby(["clickability_test_id", "eyecatcher_id", "headline"], as_index=False)
         .agg(impressions=("impressions", "sum"), clicks=("clicks", "sum"), created_at=("created_at", "min")))
    return d[d.impressions >= MIN_IMPRESSIONS].reset_index(drop=True)


def build_pairs(packages):
    """
    All pairs of DIFFERENT headlines that share a test and an image.
    d = log-odds of B's click rate minus log-odds of A's (positive = B better), with its noise se.
    """
    rows = []
    for (test, _img), g in packages.groupby(["clickability_test_id", "eyecatcher_id"]):
        g = g.sort_values("created_at").to_dict("records")
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                rows.append((test, g[i], g[j]))
    out = pd.DataFrame([dict(
        test_id=t, headline_a=a["headline"], headline_b=b["headline"],
        n_a=a["impressions"], c_a=a["clicks"], n_b=b["impressions"], c_b=b["clicks"]) for t, a, b in rows])
    if out.empty:
        return out
    # +0.5 keeps zero-click packages finite
    la = np.log((out.c_a + 0.5) / (out.n_a - out.c_a + 0.5))
    lb = np.log((out.c_b + 0.5) / (out.n_b - out.c_b + 0.5))
    out["d"] = lb - la
    out["se"] = np.sqrt(1 / (out.c_a + 0.5) + 1 / (out.n_a - out.c_a + 0.5) +
                        1 / (out.c_b + 0.5) + 1 / (out.n_b - out.c_b + 0.5))
    out["z"] = out.d / out.se
    ctr_a, ctr_b = out.c_a / out.n_a, out.c_b / out.n_b
    out = out[ctr_a != ctr_b].copy()                       # exact ties have no winner
    out["b_wins"] = (out.c_b / out.n_b > out.c_a / out.n_a).astype(int)
    out["clear"] = out.z.abs() >= CLEAR_Z
    out["weight"] = 1 / out.groupby("test_id").test_id.transform("size")   # every test counts once
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- features

_WORDS = re.compile(r"[A-Za-z']+")
GROUPS = {
    "you": r"\b(you|your|you're|yourself)\b",
    "i_me": r"\b(i|i'm|me|my|myself)\b",
    "we": r"\b(we|our|us)\b",
    "this_these": r"\b(this|these|that's|here's|here is)\b",
    "wh_word": r"\b(what|why|how|who|when|which)\b",
    "negation": r"\b(not|no|never|can't|don't|won't|isn't|didn't|nothing)\b",
    "superlative": r"\b(best|worst|most|least|ever|greatest|perfect|amazing|incredible)\b",
    "watch_see": r"\b(watch|see|look|video|photos?|pictures?)\b",
    "curiosity": r"(you won't believe|what happens next|will make you|the reason|this is what|here's why|find out)",
    "cta": r"\b(share|read|click|pass)\b",
}


def _sentiment():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


def handcrafted(headlines):
    """Simple, explainable numbers for each headline."""
    sia = _sentiment()
    rows = []
    for h in headlines:
        low = h.lower()
        words = _WORDS.findall(h)
        caps = [w for w in words if len(w) > 1 and w.isupper()]
        s = sia.polarity_scores(h)
        r = dict(
            n_chars=len(h), n_words=len(words),
            avg_word_len=np.mean([len(w) for w in words]) if words else 0.0,
            question=int("?" in h), exclaim=int("!" in h), quote=int('"' in h or "\u201c" in h or "'" in h[:1]),
            colon=int(":" in h), ellipsis=int("..." in h or "\u2026" in h),
            has_number=int(bool(re.search(r"\d", h))), starts_number=int(bool(re.match(r"\s*\d", h))),
            all_caps_words=len(caps), sentences=len(re.findall(r"[.!?]+(\s|$)", h)),
            sent_pos=s["pos"], sent_neg=s["neg"], sent_compound=s["compound"],
        )
        for k, pat in GROUPS.items():
            r[k] = len(re.findall(pat, low))
        rows.append(r)
    return pd.DataFrame(rows)


HANDCRAFTED_NAMES = list(handcrafted(["A test?"]).columns)


# ---------------------------------------------------------------- model


@dataclass
class HeadlineModel:
    """Pairwise logistic regression on (features of B - features of A)."""
    use_words: bool = True
    C: float = 1.0
    min_df: int = 5
    scale: float = 1.0   # calibration: probabilities = sigmoid(scale * score); learned on held-out folds

    def _diff(self, pairs, fit=False):
        ha, hb = list(pairs.headline_a), list(pairs.headline_b)
        uniq = list(dict.fromkeys(ha + hb))                  # each distinct headline scored once
        F = handcrafted(uniq).to_numpy(float)
        pos = {h: i for i, h in enumerate(uniq)}
        Fa, Fb = F[[pos[h] for h in ha]], F[[pos[h] for h in hb]]
        if fit:
            both = np.vstack([Fa, Fb])
            self.mu_, self.sd_ = both.mean(0), both.std(0) + 1e-9
        X = sparse.csr_matrix((Fb - Fa) / self.sd_)
        if self.use_words:
            from sklearn.feature_extraction.text import TfidfVectorizer
            if fit:
                self.vec_ = TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df, sublinear_tf=True,
                                            lowercase=True, token_pattern=r"(?u)\b[\w']+\b")
                self.vec_.fit(ha + hb)
            X = sparse.hstack([X, self.vec_.transform(hb) - self.vec_.transform(ha)]).tocsr()
        return X

    def fit(self, pairs, sample_weight=None):
        from sklearn.linear_model import LogisticRegression
        X = self._diff(pairs, fit=True)
        y = pairs.b_wins.to_numpy()
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        # show every pair both ways round -> the model cannot learn "B usually wins", only text
        Xs, ys, ws = sparse.vstack([X, -X]), np.concatenate([y, 1 - y]), np.concatenate([w, w])
        self.lr_ = LogisticRegression(C=self.C, fit_intercept=False, max_iter=5000)
        self.lr_.fit(Xs, ys, sample_weight=ws * len(ws) / ws.sum())
        self.coef_ = self.lr_.coef_[0]
        return self

    def raw_score(self, pairs):
        return self._diff(pairs) @ self.coef_

    def prob_b_wins(self, pairs):
        return 1 / (1 + np.exp(-self.scale * self.raw_score(pairs)))

    # ---- save / load as plain JSON (no pickle, works across scikit-learn versions)
    def to_json(self, path, meta=None):
        import json
        d = dict(use_words=self.use_words, C=self.C, min_df=self.min_df, scale=self.scale,
                 mu=self.mu_.tolist(), sd=self.sd_.tolist(), coef=self.coef_.tolist(),
                 features=HANDCRAFTED_NAMES, meta=meta or {})
        if self.use_words:
            d["vocab"] = {k: int(v) for k, v in self.vec_.vocabulary_.items()}
            d["idf"] = self.vec_.idf_.tolist()
        with open(path, "w") as f:
            json.dump(d, f)

    @classmethod
    def from_json(cls, path):
        import json
        d = json.load(open(path))
        m = cls(use_words=d["use_words"], C=d["C"], min_df=d["min_df"], scale=d["scale"])
        m.mu_, m.sd_, m.coef_ = np.array(d["mu"]), np.array(d["sd"]), np.array(d["coef"])
        m.meta = d.get("meta", {})
        if m.use_words:
            from sklearn.feature_extraction.text import TfidfVectorizer
            m.vec_ = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True,
                                     token_pattern=r"(?u)\b[\w']+\b", vocabulary=d["vocab"])
            m.vec_.idf_ = np.array(d["idf"])
        return m

    def top_features(self, k=12):
        """Biggest handcrafted weights (per 1 standard deviation), for explaining the model."""
        coef = self.coef_[:len(HANDCRAFTED_NAMES)]
        s = pd.Series(coef, HANDCRAFTED_NAMES)
        return s.reindex(s.abs().sort_values(ascending=False).index)[:k]


def fit_scale(raw, pairs):
    """One number that makes probabilities honest: minimize log loss of sigmoid(scale * raw)."""
    from scipy.optimize import minimize_scalar
    y, w = pairs.b_wins.to_numpy(), pairs.weight.to_numpy()

    def loss(a):
        p = np.clip(1 / (1 + np.exp(-a * raw)), 1e-9, 1 - 1e-9)
        return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(minimize_scalar(loss, bounds=(0.01, 5), method="bounded").x)


def load_model(path=None):
    """The shipped model (trained on the exploratory + confirmatory files)."""
    from pathlib import Path
    return HeadlineModel.from_json(path or Path(__file__).with_name("headline_model.json"))


def compare(headline_a, headline_b, model=None):
    """
    Tool: chance that headline B gets more clicks than headline A (same image, same audience).
    Returns the probability and the simple features that pushed it most.
    """
    model = model or load_model()
    pair = pd.DataFrame(dict(headline_a=[headline_a], headline_b=[headline_b]))
    p = float(model.prob_b_wins(pair)[0])
    Fa, Fb = handcrafted([headline_a]).iloc[0], handcrafted([headline_b]).iloc[0]
    k = len(HANDCRAFTED_NAMES)
    push = pd.Series(model.scale * model.coef_[:k] * (Fb - Fa).to_numpy() / model.sd_, HANDCRAFTED_NAMES)
    push = push[push.abs() > 1e-9].sort_values(key=abs, ascending=False)
    return p, push


# ---------------------------------------------------------------- scoring


def score(pairs, p):
    """
    clear_acc:  accuracy on pairs with a clear winner (|z| >= 1.96), each test counts once
    all_acc:    accuracy on all pairs (noisy truth), each test counts once
    log_loss:   how good the probabilities are, on all pairs (lower is better)
    """
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y, w, c = pairs.b_wins.to_numpy(), pairs.weight.to_numpy(), pairs.clear.to_numpy()
    right = ((p > 0.5) == (y == 1)).astype(float)
    right[p == 0.5] = 0.5
    wc = clear_weights(pairs)
    return dict(
        clear_acc=float(np.sum(right * wc) / np.sum(wc)) if wc.sum() else np.nan,
        all_acc=float(np.sum(right * w) / np.sum(w)),
        log_loss=float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w)),
        n_pairs=int(len(y)), n_clear=int(c.sum()), n_tests=int(pairs.test_id.nunique()),
        n_tests_clear=int(pairs[pairs.clear].test_id.nunique()))


def clear_weights(pairs):
    """Weights so each test with a clear pair counts once among clear pairs."""
    c = pairs.clear.to_numpy()
    k = pairs.groupby("test_id").clear.transform("sum").to_numpy()
    return np.where(c, 1 / np.maximum(k, 1), 0.0)
