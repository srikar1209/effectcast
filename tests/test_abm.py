"""
Sanity tests for the ABM. Each test checks something that MUST be true if the code is right.
Run:  pytest -q
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effectcast.abm import simulate_arm, simulate_test
from effectcast.shoppers import new_rules

T = np.arange(0.5, 40.5, 0.5)                    # 40 days, every 12 hours
SHOP = dict(rate_shape=0.8, rate_mean=0.3, churn_a=1.0, churn_b=15.0, buy_prob=0.08, inflow=0.01)


def test_control_matches_tested_shopper_rules():
    """With no treatment, the ABM must give exactly the shopper model we validated on ASOS."""
    ent, conv = simulate_arm(T, SHOP)
    ent2, conv2 = new_rules(T, SHOP["rate_shape"], SHOP["rate_mean"], SHOP["churn_a"],
                            SHOP["churn_b"], SHOP["buy_prob"], SHOP["inflow"])
    assert np.allclose(ent, ent2) and np.allclose(conv, conv2)


def test_no_treatment_means_no_effect():
    _, _, _, eff = simulate_test(T, SHOP, lift=0.0, boost=0.0, fade=7)
    assert np.allclose(eff, 0)


def test_positive_lift_gives_positive_effect():
    _, _, _, eff = simulate_test(T, SHOP, lift=0.05, boost=0.0, fade=7)
    assert np.all(eff > 0)


def test_novelty_makes_effect_fall():
    """Boost in the same direction as lift, fading fast: early effect must be bigger than final."""
    _, _, _, eff = simulate_test(T, SHOP, lift=0.03, boost=0.10, fade=3)
    assert eff[5] > eff[-1] > 0


def test_primacy_makes_effect_rise():
    """Boost against the lift (people dislike change at first): effect must grow over time."""
    _, _, _, eff = simulate_test(T, SHOP, lift=0.05, boost=-0.10, fade=3)
    assert eff[5] < eff[-1]


def test_slow_fade_equals_permanent_boost():
    """If excitement never fades, boost acts exactly like extra lift."""
    _, _, _, a = simulate_test(T, SHOP, lift=0.03, boost=0.04, fade=1e9)
    _, _, _, b = simulate_test(T, SHOP, lift=0.07, boost=0.0, fade=7)
    assert np.allclose(a, b, rtol=1e-6)


def test_shares_stay_valid():
    ent, conv_c, conv_t, _ = simulate_test(T, SHOP, lift=0.5, boost=2.0, fade=5)
    assert np.all(np.diff(ent) >= -1e-12)                       # entered never goes down
    assert np.all((conv_c >= 0) & (conv_c <= 1) & (conv_t >= 0) & (conv_t <= 1))
