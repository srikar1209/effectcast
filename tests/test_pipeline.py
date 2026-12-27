"""
Tests for the calibration, scoring, baselines and data rules.
The most important one: a forecast must NEVER change when only future data changes.
Run:  pytest -q
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from effectcast.calibrate import cumulative_cov, fit_forecast, shape_curves, FADES
from effectcast.data import Task, build_tasks
from effectcast.baselines import NothingChanges, CrossExperimentRegression
from effectcast.evaluate import _score, run_backtest

T = np.arange(0.5, 40.5, 0.5)
SHOP = dict(rate_shape=0.8, rate_mean=0.3, churn_a=1.0, churn_b=15.0, buy_prob=0.08, inflow=0.01)
GL, GB = shape_curves(T, SHOP)
K = 20


def _se():
    n = np.linspace(2e4, 4e5, len(T))
    return 0.6 / np.sqrt(n)                         # noise shrinks as users join


# ---------------- calibration ----------------
def test_noise_matrix_is_always_valid():
    """Even with equal or rising noise values, the matrix must be invertible (Cholesky works)."""
    for se in [np.full(10, 0.01), np.array([0.02, 0.01, 0.03, 0.01, 0.01]), _se()[:K]]:
        np.linalg.cholesky(cumulative_cov(se))


def test_recovers_known_effect_without_noise():
    """Data made by the model itself with no noise: the forecast must hit the true final effect."""
    lift, boost, b = 0.004, 0.012, 4                        # fade = FADES[4] = 5 days
    y = lift * GL + boost * GB[b]
    se = _se() * 1e-3                                       # almost no noise
    fc = fit_forecast(y, se, GL, GB, K, 0.01, 0.01)
    assert abs(fc.mean - y[-1]) < 0.02 * abs(y[-1])
    assert fc.quantile(0.1) <= y[-1] <= fc.quantile(0.9)


@pytest.mark.parametrize("observed_final", [False, True])
def test_forecast_never_sees_the_future(observed_final):
    """Change everything after the early window: the forecast must stay exactly the same."""
    rng = np.random.default_rng(0)
    se = _se()
    y = 0.003 * GL + rng.normal(0, se)
    y2 = y.copy()
    y2[K:] += rng.normal(0, 0.05, len(y) - K)               # wild changes in the future only
    kw = dict(final_se=se[K - 1] * 0.5) if observed_final else {}
    a = fit_forecast(y, se, GL, GB, K, 0.01, 0.01, **kw)
    b = fit_forecast(y2, se, GL, GB, K, 0.01, 0.01, **kw)
    assert a.mean == b.mean and a.quantile(0.1) == b.quantile(0.1)


def test_fade_weights_are_probabilities():
    fc = fit_forecast(0.003 * GL, _se(), GL, GB, K, 0.01, 0.01)
    assert len(fc.weights) == len(FADES)
    assert np.isclose(fc.weights.sum(), 1) and np.all(fc.weights >= 0)


# ---------------- scoring ----------------
def _task(eid, early, final, se=0.01):
    t = np.arange(1.0, 5.0)
    return Task(experiment_id=eid, variant_id=1, metric_id=1, t=t, rel=np.full(4, early),
                rel_se=np.full(4, se), n=np.array([1e4, 2e4, 3e4, 4e4]), t_final=20.0,
                n_final=1.6e5, final_rel=final, final_rel_se=se / 2)


def test_interval_score_by_hand():
    t = _task("x", 0.01, 0.03)
    row = _score("m", t, pred=0.01, lo=0.0, hi=0.02)       # truth is 0.01 above the range
    assert not row["covered"]
    assert math.isclose(row["interval_score_pct"], 100 * (0.02 + (2 / 0.2) * 0.01))
    assert math.isclose(row["abs_err_pct"], 2.0)


def test_drift_noise_uses_only_planned_size():
    """Var(final - early) = Var(early) - Var(final), with Var(final) from the planned sample size."""
    t = _task("x", 0.01, 0.01, se=0.02)
    expected = math.sqrt(0.02 ** 2 - (0.02 ** 2) * (4e4 / 1.6e5))
    assert math.isclose(t.drift_se, expected)


# ---------------- baselines and leave-one-experiment-out ----------------
def test_nothing_changes_returns_early_value():
    assert NothingChanges().predict(_task("x", 0.007, 0.0)) == 0.007


def test_regression_learns_known_shrinkage():
    tasks = [_task(f"e{i}", e, 0.66 * e) for i, e in enumerate(np.linspace(-0.02, 0.02, 30))]
    m = CrossExperimentRegression().fit(tasks)
    alpha, beta = m.coef[1]
    assert abs(beta - 0.66) < 1e-9 and abs(alpha) < 1e-12


def test_learning_never_uses_the_test_being_predicted():
    """Change one experiment's final answer: its own forecast must not move."""
    rng = np.random.default_rng(1)
    tasks = [_task(f"e{i}", e, 0.66 * e + rng.normal(0, 0.002)) for i, e in enumerate(rng.normal(0, 0.01, 25))]
    before = run_backtest(CrossExperimentRegression, tasks).set_index("experiment_id").pred
    tasks[3].final_rel += 0.5                                # a huge change to e3's answer
    after = run_backtest(CrossExperimentRegression, tasks).set_index("experiment_id").pred
    assert math.isclose(before["e3"], after["e3"])
    assert not math.isclose(before["e4"], after["e4"])       # other tests DO learn from e3


# ---------------- real data rules (need Stage 1 outputs) ----------------
OUT = ROOT / "outputs"


@pytest.mark.skipif(not (OUT / "clean.parquet").exists(), reason="run the pipeline first")
def test_exploration_and_baselines_agree_on_the_early_point():
    clean = pd.read_parquet(OUT / "clean.parquet")
    summary = pd.read_csv(OUT / "series_summary.csv")
    tasks = build_tasks(clean, summary)
    n_early = summary.set_index(["experiment_id", "variant_id", "metric_id"]).n_early
    for t in tasks:
        assert len(t.t) == n_early[(t.experiment_id, t.variant_id, t.metric_id)]
    assert len(tasks) == len(summary)


# Known glitch in the ASOS data itself: the treatment count drops ONCE, by under 0.5%,
# in these two test-variants. Everything else must be truly cumulative.
KNOWN_COUNT_GLITCHES = {("4db6c7", 2), ("b3280a", 1)}


@pytest.mark.skipif(not (OUT / "clean.parquet").exists(), reason="run the pipeline first")
def test_cumulative_counts_never_go_down_except_known_glitch():
    clean = pd.read_parquet(OUT / "clean.parquet").sort_values("time_since_start")
    for (e, v, m), s in clean.groupby(["experiment_id", "variant_id", "metric_id"]):
        assert (np.diff(s.count_c.to_numpy()) >= 0).all()
        d = np.diff(s.count_t.to_numpy())
        if (e, v) in KNOWN_COUNT_GLITCHES:
            assert (d < 0).sum() <= 1 and -d.min() < 0.005 * s.count_t.max()
        else:
            assert (d >= 0).all()
