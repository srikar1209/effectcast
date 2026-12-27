"""
Stage 9, step 3 (locked test): does adding embeddings beat the frozen Stage 8 text model on new tests?

Rules frozen in PREREGISTRATION_EMBED.json before this script first ran.

Confirmatory file: both models trained on the exploratory file only.
  PRIMARY: clear-pair accuracy (|z| >= 1.96, each test counts once), embedding model minus
  Stage 8 text model, paired by test; bootstrap over tests and sign test.
Holdout file: both trained on exploratory + confirmatory (each with its own calibration scale,
  re-learned by 5-fold CV the same way). Scored once.
Secondary: all-pair accuracy, log loss, calibration gap, headlines unseen in training.

Run:  python scripts/evaluate_embedding_picker.py        (about 5 minutes)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.headlines import load_packages, build_pairs, HeadlineModel, score, clear_weights, fit_scale
from effectcast.headlines_embed import EmbedHeadlineModel, load_embeddings

DATA, OUT = Path("data/upworthy"), Path("outputs")
TEXT, EMB = "Text model (Stage 8)", "Text model + embeddings"


def make(kind, cfg, lookup, scale):
    if kind == "text":
        return HeadlineModel(use_words=True, C=cfg["C"], scale=scale)
    return EmbedHeadlineModel(use_words=True, C=cfg["C"], use_text=cfg["kind"] == "both",
                              embed_weight=cfg["embed_weight"], lookup=lookup, scale=scale)


def train(kind, cfg, lookup, pairs, scale):
    w = clear_weights(pairs)
    return make(kind, cfg, lookup, scale).fit(pairs[w > 0], sample_weight=w[w > 0])


def learn_scale(kind, cfg, lookup, pairs):
    raw = np.full(len(pairs), np.nan)
    for tr, te in GroupKFold(5).split(pairs, groups=pairs.test_id):
        raw[te] = train(kind, cfg, lookup, pairs.iloc[tr], 1.0).raw_score(pairs.iloc[te])
    return fit_scale(raw, pairs)


def per_test(pairs, p):
    c = pairs.clear.to_numpy()
    right = ((p > 0.5) == (pairs.b_wins.to_numpy() == 1)).astype(float)
    return pd.Series(right[c]).groupby(pairs.test_id.to_numpy()[c]).mean()


def paired(pairs, pa, pb, label):
    d = (per_test(pairs, pa) - per_test(pairs, pb)).to_numpy()
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)], [2.5, 97.5])
    better, worse = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(better, better + worse).pvalue
    print(f"  {label}: {100 * d.mean():+.2f} points (95% CI {100 * lo:+.2f} to {100 * hi:+.2f}); "
          f"better in {better} tests, worse in {worse} (p={p:.2g})")
    return dict(comparison=label, diff=d.mean(), lo=lo, hi=hi, better=better, worse=worse, p=p)


def calib_gap(pairs, p, bins=np.array([0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0001])):
    w, y = pairs.weight.to_numpy(), pairs.b_wins.to_numpy()
    conf, right = np.maximum(p, 1 - p), ((p > 0.5) == (y == 1)).astype(float)
    k = np.clip(np.digitize(conf, bins) - 1, 0, len(bins) - 2)
    gaps = [(abs(np.average(conf[k == b], weights=w[k == b]) - np.average(right[k == b], weights=w[k == b])),
             (k == b).sum()) for b in range(len(bins) - 1) if w[k == b].sum() > 0]
    return sum(g * n for g, n in gaps) / sum(n for _, n in gaps)


def evaluate(name, pairs, P, seen):
    print(f"\n=== {name}: {pairs[pairs.clear].test_id.nunique()} tests with a clear winner ===")
    unseen = ~(pairs.headline_a.str.lower().isin(seen) | pairs.headline_b.str.lower().isin(seen))
    sub = pairs[unseen].copy()
    sub["weight"] = 1 / sub.groupby("test_id").test_id.transform("size")
    rows = []
    for k, p in P.items():
        s, su = score(pairs, p), score(sub, p[unseen.to_numpy()])
        rows.append(dict(dataset=name, method=k, clear_acc=s["clear_acc"], all_acc=s["all_acc"],
                         log_loss=s["log_loss"], calibration_gap=calib_gap(pairs, p),
                         unseen_clear_acc=su["clear_acc"], n_tests_clear=s["n_tests_clear"]))
    R = pd.DataFrame(rows)
    print(R.drop(columns="dataset").round(4).to_string(index=False))
    K = [paired(pairs, P[EMB], P[TEXT], f"PRIMARY {EMB} minus {TEXT}"),
         paired(pairs, P[EMB], np.full(len(pairs), 0.25), f"secondary {EMB} minus Older headline wins")]
    return R, pd.DataFrame(K).assign(dataset=name)


def main():
    text_cfg = json.load(open(OUT / "headline_picker_settings.json"))
    cfg = json.load(open(OUT / "embedding_picker_settings.json"))
    print(f"Frozen Stage 8 settings: {text_cfg}\nFrozen Stage 9 settings: {cfg}")
    lookup = load_embeddings()
    exp = build_pairs(load_packages(DATA / "exploratory.csv"))
    conf = build_pairs(load_packages(DATA / "confirmatory.csv"))
    hold = build_pairs(load_packages(DATA / "holdout.csv"))

    # confirmatory: trained on exploratory only
    mt = train("text", text_cfg, lookup, exp, text_cfg["scale"])
    me = train("emb", cfg, lookup, exp, cfg["scale"])
    seen = set(pd.concat([exp.headline_a, exp.headline_b]).str.lower())
    R1, K1 = evaluate("Confirmatory", conf, {TEXT: mt.prob_b_wins(conf), EMB: me.prob_b_wins(conf)}, seen)

    # holdout: trained on exploratory + confirmatory
    both = pd.concat([exp, conf], ignore_index=True)
    st, se = learn_scale("text", text_cfg, lookup, both), learn_scale("emb", cfg, lookup, both)
    mt2, me2 = train("text", text_cfg, lookup, both, st), train("emb", cfg, lookup, both, se)
    print(f"\nHoldout models: calibration scales text {st:.3f}, text + embeddings {se:.3f}")
    seen2 = set(pd.concat([both.headline_a, both.headline_b]).str.lower())
    R2, K2 = evaluate("Holdout", hold, {TEXT: mt2.prob_b_wins(hold), EMB: me2.prob_b_wins(hold)}, seen2)

    pd.concat([R1, R2]).to_csv(OUT / "embedding_picker_results.csv", index=False)
    pd.concat([K1, K2]).to_csv(OUT / "embedding_picker_comparisons.csv", index=False)


if __name__ == "__main__":
    main()
