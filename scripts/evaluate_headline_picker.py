"""
Stage 8 (locked test): does the no-LLM text model pick winning headlines in NEW tests?

Rules were frozen in PREREGISTRATION_WINNER.json before this script first ran.

Step 1  Confirmatory file (22,743 tests, never used before): model trained on exploratory only.
        PRIMARY: accuracy on pairs with a clear winner (|z| >= 1.96), each test counts once,
        text model vs "Older headline wins" (best simple rule) and vs coin flip.
        Secondary: all pairs, log loss, calibration, headlines never seen in training, by year.
Step 2  Final model = same settings trained on exploratory + confirmatory (scale re-learned the
        same way: 5-fold, tests kept together). Holdout file (4,871 tests) is scored ONCE.
Step 3  Save the final model for the tool: effectcast/headline_model.json

Run:  python scripts/evaluate_headline_picker.py       (about 5 minutes)
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.headlines import (load_packages, build_pairs, HeadlineModel, score, clear_weights, fit_scale)

DATA = Path("data/upworthy")
OUT = Path("outputs")
MODEL_PATH = Path(__file__).resolve().parents[1] / "effectcast" / "headline_model.json"
TEXT = "Text model (no LLM)"


def train(pairs, choice, scale):
    m = HeadlineModel(use_words=choice["use_words"], C=choice["C"], scale=scale)
    w = clear_weights(pairs) if choice["train_on"] == "clear" else pairs.weight.to_numpy()
    keep = w > 0
    return m.fit(pairs[keep], sample_weight=w[keep])


def learn_scale(pairs, choice):
    raw = np.full(len(pairs), np.nan)
    for tr, te in GroupKFold(5).split(pairs, groups=pairs.test_id):
        raw[te] = train(pairs.iloc[tr], choice, 1.0).raw_score(pairs.iloc[te])
    return fit_scale(raw, pairs)


def predictions(pairs, model):
    la, lb = pairs.headline_a.str.len(), pairs.headline_b.str.len()
    return {"Coin flip": np.full(len(pairs), 0.5),
            "Longer headline wins": np.where(lb > la, 0.75, np.where(lb < la, 0.25, 0.5)),
            "Older headline wins": np.full(len(pairs), 0.25),
            TEXT: model.prob_b_wins(pairs)}


def per_test_clear_acc(pairs, p):
    c = pairs.clear.to_numpy()
    right = np.where(p == 0.5, 0.5, ((p > 0.5) == (pairs.b_wins.to_numpy() == 1)).astype(float))
    return pd.Series(right[c]).groupby(pairs.test_id.to_numpy()[c]).mean()


def paired(pairs, P, a, b, label):
    """a minus b in clear-pair accuracy; each test counts once; bootstrap over tests."""
    x, y = per_test_clear_acc(pairs, P[a]), per_test_clear_acc(pairs, P[b])
    d = (x - y).to_numpy()
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    better, worse = int((d > 0).sum()), int((d < 0).sum())
    pv = binomtest(better, better + worse).pvalue if better + worse else np.nan
    print(f"  {label}: {a} minus {b} = {100 * d.mean():+.1f} points (95% CI {100 * lo:+.1f} to {100 * hi:+.1f}); "
          f"better in {better} tests, worse in {worse} (p={pv:.2g})")
    return dict(comparison=label, a=a, b=b, diff=d.mean(), lo=lo, hi=hi, better=better, worse=worse, p=pv)


def calibration(pairs, p, bins=np.array([0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0001])):
    """
    The model ignores which headline is older, so we check its confidence in its PICK:
    confidence = max(p, 1 - p); right = did the picked headline get more clicks? (all pairs)
    """
    w, y = pairs.weight.to_numpy(), pairs.b_wins.to_numpy()
    conf = np.maximum(p, 1 - p)
    right = ((p > 0.5) == (y == 1)).astype(float)
    k = np.clip(np.digitize(conf, bins) - 1, 0, len(bins) - 2)
    rows = []
    for b in range(len(bins) - 1):
        m = k == b
        if w[m].sum() > 0:
            rows.append(dict(bin=f"{100 * bins[b]:.0f}-{min(100, 100 * bins[b + 1]):.0f}%", n_pairs=int(m.sum()),
                             predicted=np.average(conf[m], weights=w[m]), observed=np.average(right[m], weights=w[m])))
    C = pd.DataFrame(rows)
    ece = np.sum(np.abs(C.predicted - C.observed) * C.n_pairs) / C.n_pairs.sum()
    return C, ece


def evaluate(name, pairs, model, seen_headlines):
    print(f"\n=== {name}: {pairs.test_id.nunique()} tests, {len(pairs)} pairs, "
          f"{int(pairs.clear.sum())} clear pairs in {pairs[pairs.clear].test_id.nunique()} tests ===")
    P = predictions(pairs, model)
    rows = [dict(dataset=name, subset="all", method=k, **score(pairs, v)) for k, v in P.items()]
    # headlines the model never saw in training (neither headline in the pair)
    unseen = ~(pairs.headline_a.str.lower().isin(seen_headlines) | pairs.headline_b.str.lower().isin(seen_headlines))
    sub = pairs[unseen].copy()
    sub["weight"] = 1 / sub.groupby("test_id").test_id.transform("size")
    for k, v in P.items():
        rows.append(dict(dataset=name, subset="unseen headlines", method=k, **score(sub, v[unseen.to_numpy()])))
    R = pd.DataFrame(rows)
    print(R[["subset", "method", "clear_acc", "all_acc", "log_loss", "n_clear", "n_tests_clear"]]
          .round(4).to_string(index=False))
    comps = [paired(pairs, P, TEXT, "Older headline wins", "PRIMARY"),
             paired(pairs, P, TEXT, "Coin flip", "PRIMARY"),
             paired(pairs, P, TEXT, "Longer headline wins", "secondary")]
    C, ece = calibration(pairs, P[TEXT])
    print(f"  Calibration (all pairs): average gap between predicted and observed = {100 * ece:.1f} points")
    print(C.round(3).to_string(index=False))
    return R, pd.DataFrame(comps).assign(dataset=name), C.assign(dataset=name), P


def by_year(pairs, P, created):
    yr = pairs.test_id.map(created)
    rows = []
    for y in sorted(yr.unique()):
        m = (yr == y).to_numpy()
        sub = pairs[m]
        for k in ["Older headline wins", TEXT]:
            rows.append(dict(year=y, method=k, **score(sub, P[k][m])))
    return pd.DataFrame(rows)


def main():
    choice = json.load(open(OUT / "headline_picker_settings.json"))
    print(f"Frozen settings (chosen on exploratory only): {choice}")
    exp_pk = load_packages(DATA / "exploratory.csv")
    conf_pk = load_packages(DATA / "confirmatory.csv")
    hold_pk = load_packages(DATA / "holdout.csv")
    exp, conf, hold = build_pairs(exp_pk), build_pairs(conf_pk), build_pairs(hold_pk)

    # ---- Step 1: confirmatory, model trained on exploratory only
    m1 = train(exp, choice, choice["scale"])
    seen1 = set(pd.concat([exp.headline_a, exp.headline_b]).str.lower())
    R1, K1, C1, P1 = evaluate("Confirmatory", conf, m1, seen1)
    created = pd.concat([conf_pk, hold_pk]).groupby("clickability_test_id").created_at.min().dt.year
    Y1 = by_year(conf, P1, created)
    print("\nBy year (confirmatory, clear-pair accuracy):")
    print(Y1.pivot(index="year", columns="method", values="clear_acc").round(3).to_string())

    # ---- Step 2: final model on exploratory + confirmatory, holdout scored once
    both = pd.concat([exp, conf], ignore_index=True)
    scale2 = learn_scale(both, choice)
    m2 = train(both, choice, scale2)
    seen2 = set(pd.concat([both.headline_a, both.headline_b]).str.lower())
    print(f"\nFinal model: trained on {both.test_id.nunique()} tests, calibration scale {scale2:.3f}")
    R2, K2, C2, P2 = evaluate("Holdout", hold, m2, seen2)
    # for reference: the exploratory-only model on the holdout too
    ref = score(hold, m1.prob_b_wins(hold))
    print(f"  (Exploratory-only model on holdout: clear-pair accuracy {ref['clear_acc']:.3f})")

    pd.concat([R1, R2]).to_csv(OUT / "headline_picker_results.csv", index=False)
    pd.concat([K1, K2]).to_csv(OUT / "headline_picker_comparisons.csv", index=False)
    pd.concat([C1, C2]).to_csv(OUT / "headline_picker_calibration.csv", index=False)
    Y1.to_csv(OUT / "headline_picker_by_year.csv", index=False)

    final = R2[(R2.subset == "all") & (R2.method == TEXT)].iloc[0]
    m2.to_json(MODEL_PATH, meta=dict(
        trained_on="Upworthy exploratory + confirmatory files", tests=int(both.test_id.nunique()),
        pairs=int(len(both)), built_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        holdout_clear_accuracy=round(float(final.clear_acc), 4),
        holdout_tests_with_clear_winner=int(final.n_tests_clear)))
    print(f"\nSaved the final model to {MODEL_PATH.name}")
    plot(R1, R2, K1, K2, C1, C2)


def plot(R1, R2, K1, K2, C1, C2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["Coin flip", "Longer headline wins", "Older headline wins", TEXT]
    colors = ["#c8ccd2", "#c8ccd2", "#e6a23c", "#2a78d6"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axes[0]
    for i, (R, name) in enumerate([(R1, "Confirmatory"), (R2, "Holdout")]):
        r = R[R.subset == "all"].set_index("method").loc[order]
        x = np.arange(len(order)) + (i - 0.5) * 0.38
        ax.bar(x, 100 * r.clear_acc, width=0.36, color=colors, alpha=1 if i == 0 else 0.6,
               edgecolor="white", linewidth=1.5)
        for xx, v in zip(x, r.clear_acc):
            ax.text(xx, 100 * v + 0.6, f"{100 * v:.1f}", ha="center", fontsize=8)
    ax.axhline(50, color="black", lw=0.8, ls=":")
    ax.set_xticks(range(len(order)), ["Coin flip", "Longer\nwins", "Older\nwins", "Text model\n(no LLM)"])
    ax.set(ylim=(40, 75), ylabel="% of clear winners picked correctly",
           title="Picking the winning headline before launch\n(left bar: confirmatory, right bar: holdout)")
    ax = axes[1]
    for C, name, ls in [(C1, "Confirmatory", "-"), (C2, "Holdout", "--")]:
        ax.plot(100 * C.predicted, 100 * C.observed, marker="o", ls=ls, color="#2a78d6", label=name)
    ax.plot([0, 100], [0, 100], color="black", lw=0.8, ls=":", label="perfect")
    ax.set(xlabel="model's confidence in its pick (%)", ylabel="pick really got more clicks (%)",
           title="Are the chances honest? (all pairs)", xlim=(48, 90), ylim=(40, 90))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_winner.png", dpi=130)
    print("Saved outputs/fig_winner.png")


if __name__ == "__main__":
    main()
