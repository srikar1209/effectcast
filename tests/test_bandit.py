"""Checks for the bandit (effectcast/bandit.py). No Upworthy files needed."""

import numpy as np
import pandas as pd
import pytest

from effectcast.bandit import (Prior, posterior, draw, chance_best, run_policy, learn_prior, build_groups,
                               picker_scores, allocate, load_prior)

PRIOR = Prior(base_mean=-4.6, base_sd=0.6, arm_sd=0.25)


def test_posterior_matches_slow_exact_algebra():
    """The fast formulas must equal a plain matrix version, for the center and the spread."""
    n, c = np.array([[3000.0, 2500, 4000]]), np.array([[30.0, 45, 38]])
    start = np.array([[0.1, -0.05, -0.05]])
    theta, D = posterior(n, c, start, PRIOR, steps=30)
    K = 3
    S0 = PRIOR.arm_sd ** 2 * np.eye(K) + PRIOR.base_sd ** 2 * np.ones((K, K))
    P0, x = np.linalg.inv(S0), (PRIOR.base_mean + start[0]).copy()
    for _ in range(50):
        p = 1 / (1 + np.exp(-x))
        H = np.diag(n[0] * p * (1 - p)) + P0
        x = x + np.linalg.solve(H, c[0] - n[0] * p - P0 @ (x - PRIOR.base_mean - start[0]))
    assert np.allclose(theta[0], x, atol=1e-8)
    s = draw(theta, D, PRIOR, np.random.default_rng(0), 200_000)[:, 0, :]
    assert np.allclose(s.mean(0), x, atol=0.002)
    assert np.allclose(np.cov(s.T), np.linalg.inv(H), atol=0.0005)


def test_more_data_moves_belief_from_start_to_truth():
    start = np.array([[0.4, -0.4]])                          # the picker is wrong: it likes headline 0
    rate = np.array([0.010, 0.015])
    lead = []
    for size in [0, 1000, 10_000, 100_000]:
        n = np.full((1, 2), float(size))
        theta, D = posterior(n, n * rate, start, PRIOR, steps=25)
        lead.append(chance_best(theta, D, PRIOR, np.random.default_rng(0), 20_000)[0, 1])
    assert lead[0] < 0.2 and lead[-1] > 0.99 and np.all(np.diff(lead) > 0)


def test_policies_use_all_visitors_and_rank_correctly():
    R = 3000
    rng = np.random.default_rng(1)
    base = rng.normal(-4.6, 0.6, (R, 1))
    rate = 1 / (1 + np.exp(-(base + rng.normal(0, 0.25, (R, 4)))))
    visitors = np.full(R, 14_000)
    out = {}
    for name, kw in dict(equal=dict(kind="equal"), ship=dict(kind="ship", ship_after=0.3),
                         bandit=dict(kind="thompson", prior=PRIOR), oracle=dict(kind="oracle")).items():
        r = run_policy(rate=rate, visitors=visitors, rng=np.random.default_rng(2), **kw)
        assert np.all(r["n"].sum(1) == 14_000) and np.all(r["c"] <= r["n"])
        out[name] = r["clicks"].mean()
    assert out["equal"] < out["bandit"] < out["oracle"] and out["equal"] < out["ship"] < out["oracle"]
    assert out["equal"] == pytest.approx((rate.mean(1) * 14_000).mean(), rel=0.01)
    assert out["oracle"] == pytest.approx((rate.max(1) * 14_000).mean(), rel=1e-9)


def test_no_difference_means_nothing_to_gain():
    rate = np.full((500, 4), 0.012)
    v = np.full(500, 10_000)
    a = run_policy("equal", rate, v, np.random.default_rng(0))["clicks"]
    b = run_policy("thompson", rate, v, np.random.default_rng(0), prior=PRIOR)["clicks"]
    assert np.allclose(a, b)                                 # expected clicks are identical


def test_learn_prior_recovers_known_numbers():
    rng = np.random.default_rng(3)
    rows = []
    for t in range(3000):
        base, u = rng.normal(-4.5, 0.5), rng.normal(0, 0.5, 4)
        p = 1 / (1 + np.exp(-(base + 0.3 * u + rng.normal(0, 0.2, 4))))
        n = np.full(4, 3500)
        rows.append(pd.DataFrame(dict(test_id=t, impressions=n, clicks=rng.binomial(n, p), u=u)))
    g = pd.concat(rows, ignore_index=True)
    warm, cold = learn_prior(g, g.u), learn_prior(g)
    assert warm.slope == pytest.approx(0.3, abs=0.03) and warm.arm_sd == pytest.approx(0.2, abs=0.02)
    assert warm.base_mean == pytest.approx(-4.5, abs=0.05) and warm.base_sd == pytest.approx(0.5, abs=0.04)
    assert cold.slope == 0 and cold.arm_sd == pytest.approx(np.sqrt(0.2 ** 2 + 0.15 ** 2), abs=0.02)


def test_groups_and_picker_scores():
    pk = pd.DataFrame(dict(
        clickability_test_id=["t1", "t1", "t1", "t1", "t2"], eyecatcher_id=["i1", "i1", "i2", "i2", "i3"],
        headline=["A one", "B two", "C three", "D four", "E"], impressions=[900, 900, 2000, 2000, 5000],
        clicks=[9, 9, 20, 30, 50], created_at=pd.to_datetime(["2014-02-01"] * 5)))
    g = build_groups(pk)
    assert list(g.headline) == ["C three", "D four"]         # biggest image group; t2 has one headline

    class Fake:                                              # a picker that likes longer headlines
        scale = 1.0
        def raw_score(self, pairs):
            return (pairs.headline_b.str.len() - pairs.headline_a.str.len()).to_numpy(float)
    assert np.allclose(picker_scores(g, Fake()), [0.5, -0.5])


HEADS = ["Why We Need More Women In Science", "9 Women Scientists Who Changed The World", "Women In Science"]


def test_shipped_prior_and_allocate():
    cold, text, emb = load_prior("cold"), load_prior("text"), load_prior("embeddings")
    assert cold.slope == 0 and text.slope > 0 and emb.slope > 0
    assert emb.arm_sd < text.arm_sd < cold.arm_sd            # a better picker leaves less unexplained
    before = allocate(HEADS, [0, 0, 0], [0, 0, 0], "cold")
    assert np.allclose(before.next_share, 1 / 3, atol=0.02)  # no data, no picker: equal split
    after = allocate(HEADS, [5000, 5000, 5000], [40, 95, 45], "text")
    assert after.next_share.sum() == pytest.approx(1) and after.next_share[1] > 0.95
    assert np.all((after.rate_lo < after.expected_rate) & (after.expected_rate < after.rate_hi))
    warm = allocate(HEADS, [0, 0, 0], [0, 0, 0], "text")
    assert warm.next_share.idxmax() == warm.picker_score.idxmax()


@pytest.mark.parametrize("args", [(["a"], [1], [0]), (["a", "a"], [1, 1], [0, 0]), (["a", ""], [1, 1], [0, 0]),
                                  (["a", "b"], [1, 1], [2, 0]), (["a", "b"], [1, None], [0, 0]),
                                  (["a", "b"], [1, 1], [-1, 0])])
def test_allocate_rejects_bad_input(args):
    with pytest.raises(ValueError):
        allocate(*args, "cold")


def test_cli_allocate(tmp_path, capsys):
    from effectcast.cli import main
    f = tmp_path / "counts.csv"
    pd.DataFrame(dict(headline=HEADS, impressions=[1000, 1000, 1000], clicks=[9, 16, 14])).to_csv(f, index=False)
    assert main(["allocate", str(f)]) == 0
    assert "Send the next visitors" in capsys.readouterr().out
    pd.DataFrame(dict(headline=HEADS, views=[1, 1, 1])).to_csv(f, index=False)
    assert main(["allocate", str(f)]) == 2
    assert "missing columns" in capsys.readouterr().err
    assert main(["allocate", str(tmp_path / "nope.csv")]) == 2
