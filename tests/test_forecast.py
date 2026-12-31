"""
Tests for the forecasting tool (any new test), the command line, and the packaged shopper fit.
Run:  pytest -q
"""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from effectcast.example import example_test
from effectcast.fit_shoppers import loss as pkg_loss, STARTS
from effectcast.forecast import forecast_test, check_input


@pytest.fixture(scope="module")
def result():
    return forecast_test(example_test(), planned_days=60)


def test_forecast_returns_ordered_ranges(result):
    assert result.effect_at_end_lo <= result.effect_at_end <= result.effect_at_end_hi
    assert result.lasting_lo <= result.lasting_effect <= result.lasting_hi
    assert len(result.path_days) == len(result.path_mid) > 5
    assert result.path_days[-1] == 60


def test_example_truth_inside_ranges(result):
    full = example_test(full=True)
    obs_end = full.mean_t.iloc[-1] / full.mean_c.iloc[-1] - 1
    assert result.effect_at_end_lo <= obs_end <= result.effect_at_end_hi
    assert result.lasting_lo <= full.attrs["true_lasting_effect"] <= result.lasting_hi


def test_projected_users_are_sensible(result):
    full = example_test(full=True)
    real = full.count_c.iloc[-1] + full.count_t.iloc[-1]
    assert 0.5 * real < result.planned_users < 2 * real


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(columns="mean_t"), "Missing columns"),
    (lambda d: d.head(3), "at least 4"),
    (lambda d: d.assign(mean_c=d.mean_c * 50), "between 0 and 1"),
    (lambda d: d.assign(count_t=0), "positive"),
])
def test_bad_input_gives_clear_error(change, message):
    with pytest.raises(ValueError, match=message):
        check_input(change(example_test()))


def test_planned_end_must_be_in_the_future():
    with pytest.raises(ValueError, match="must be after"):
        forecast_test(example_test(), planned_days=10)


def test_missing_variance_is_filled():
    df = example_test().drop(columns=["variance_c", "variance_t"])
    out = check_input(df)
    assert np.allclose(out.variance_c, out.mean_c * (1 - out.mean_c))


def test_package_shopper_fit_matches_original_script():
    """The packaged loss must give exactly the same numbers as the validated Stage 3 code."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_shopper_rules import loss as script_loss
    t = np.arange(0.5, 20, 0.5)
    df = example_test(days_seen=20)
    count, mean = df.count_c.to_numpy(), df.mean_c.to_numpy()
    tt = df.time_since_start.to_numpy()
    rng = np.random.default_rng(0)
    for z in [np.array(STARTS[0]), np.array(STARTS[1]), rng.normal(0, 2, 6)]:
        assert pkg_loss(z, tt, count, mean) == script_loss(z, "new rules + arrivals", tt, count, mean)


def test_command_line(tmp_path):
    csv = tmp_path / "ex.csv"
    run = lambda *a: subprocess.run([sys.executable, "-m", "effectcast.cli", *a], cwd=ROOT,
                                    capture_output=True, text=True)
    assert run("example", str(csv)).returncode == 0
    r = run("forecast", str(csv), "--planned-days", "60", "--json")
    assert r.returncode == 0
    out = json.loads(r.stdout)
    assert {"effect_at_end", "lasting_effect", "advice"} <= set(out)
    bad = run("forecast", str(csv), "--planned-days", "5")
    assert bad.returncode == 2 and "must be after" in bad.stderr


def test_big_effects_give_a_warning():
    big, small = example_test(), example_test()
    small["mean_t"] = small.mean_c * 1.004
    small = small.drop(columns=["variance_t"])
    with pytest.warns(UserWarning, match="bigger than in 95%"):
        forecast_test(big, planned_days=60)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forecast_test(small, planned_days=60)


def test_lasting_effect_is_marked_experimental(result):
    assert "Experimental, do not use to decide" in result.summary()
    assert "lasting" not in result.advice and "returning" not in result.advice
