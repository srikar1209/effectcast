"""Checks for the pre-launch planner (effectcast/prelaunch.py). No ASOS data needed."""

import math

import numpy as np
import pytest

from effectcast.fit_shoppers import to_z
from effectcast.forecast import load_priors
from effectcast.prelaunch import (mixture_halfwidth, relative_se, predict_schedule, member_curves,
                                  plan_test, Z_POWER)

SHOPPER = dict(rate_shape=0.6, rate_mean=0.2, churn_a=1.0, churn_b=6.0, buy_prob=0.15, inflow=0.02)


def small_priors(n=3):
    """Priors with a tiny library, so tests run fast."""
    pr = dict(load_priors())
    rng = np.random.default_rng(0)
    base = to_z(SHOPPER)
    pr["shopper_library_z"] = [list(base + rng.normal(0, 0.2, 6)) for _ in range(n)]
    return pr


def test_mixture_halfwidth_one_curve_is_the_normal_quantile():
    assert mixture_halfwidth([0.3]) == pytest.approx(1.2816 * 0.3, rel=1e-3)
    # a mixture of a narrow and a wide curve is in between
    q = mixture_halfwidth([0.1, 1.0])
    assert 1.2816 * 0.1 < q < 1.2816 * 1.0


def test_relative_se_formula():
    se = relative_se(np.array([1.0]), np.array([1.0]), planned_users=20000, baseline_rate=0.05)
    assert se[0] == pytest.approx(math.sqrt(2 * 0.05 * 0.95 / 10000) / 0.05)


def test_member_curves_end_at_one_and_users_grow():
    t = np.arange(0.5, 20.01, 0.5)
    m = member_curves(t, SHOPPER)
    assert m["users"][-1] == pytest.approx(1.0) and m["rate"][-1] == pytest.approx(1.0)
    assert np.all(np.diff(m["users"]) > 0)
    assert m["gB"].shape[1] == len(t)


def test_no_effect_priors_means_move_is_plain_noise():
    t = np.arange(0.5, 15.01, 0.5)
    P = predict_schedule(t, [SHOPPER], 50000, 0.1, 0.0, 0.0, looks=[5, 15])
    for k in [5, 15]:
        assert P["move"][k] == pytest.approx(P["noise_only"][k], rel=1e-6)
    # with typical effect sizes, the range can only get wider
    P2 = predict_schedule(t, [SHOPPER], 50000, 0.1, 0.002, 0.01, looks=[5])
    assert P2["move"][5] > P["move"][5]


def test_plan_shapes_and_logic():
    plan = plan_test(20, 200000, 0.05, target_effect=0.03, step_days=1.0, priors=small_priors())
    assert len(plan.days) == 20 and plan.days[-1] == 20
    assert plan.users_mid[-1] == pytest.approx(200000, rel=1e-6)
    assert np.all(np.diff(plan.users_mid) > 0)
    assert np.all(np.diff(plan.detectable) < 0)                # more users, less noise
    assert plan.smallest_detectable_at_end == pytest.approx(plan.detectable[-1])
    assert plan.may_still_move[-1] == pytest.approx(0.0, abs=1e-9)   # nothing left to move at the end
    assert "day" in plan.summary()


def test_plan_says_when_test_is_too_small():
    plan = plan_test(10, 5000, 0.02, target_effect=0.001, step_days=1.0, priors=small_priors(2))
    assert plan.days_to_detect_target is None
    assert plan.users_needed_for_target > 5000
    assert "Too small" in plan.advice


def test_plan_rejects_bad_input():
    with pytest.raises(ValueError):
        plan_test(10, 5000, 1.5, priors=small_priors(1))
    with pytest.raises(ValueError):
        plan_test(10, 5000, 0.05, target_effect=-0.01, priors=small_priors(1))


def test_shipped_priors_have_a_population_library():
    pr = load_priors()
    assert len(pr["shopper_library_z"]) >= 50
    assert all(len(z) == 6 for z in pr["shopper_library_z"])


def test_cli_plan_runs(capsys):
    from effectcast.cli import main
    assert main(["plan", "--days", "6", "--users", "100000", "--baseline-rate", "0.05", "--target", "0.05"]) == 0
    assert "Smallest effect you can detect" in capsys.readouterr().out
    assert main(["plan", "--days", "6", "--users", "100000", "--baseline-rate", "5"]) == 2
