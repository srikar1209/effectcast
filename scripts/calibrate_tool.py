"""
Calibrate and then independently check the forecasting tool (effectcast.forecast_test).

Step A (calibrate): the tool's LASTING-effect range needs its own width. We learn it from the
100 fake novelty tests of family A (true lasting effect known from what_if_demo.py), running the
tool exactly as a user would (first 25% of data, ASOS priors). Saved into effectcast/priors.json.

Step B (independent check): 40 NEW made-up tests, drawn at random from realistic sizes
(lift -0.6% to +0.6%, boost 0.2% to 1.5%, fade 1 to 20 days), with a different random seed.
We report errors and 80% coverage for the end effect and the lasting effect, against the
"nothing changes" rule. Saved to outputs/tool_validation.csv.

Run after what_if_demo.py and build_priors.py:  python scripts/calibrate_tool.py
"""

import json
import math
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from effectcast.forecast import forecast_test, PRIORS_PATH, Z80
import effectcast.example as ex

OUT = Path("outputs")
warnings.filterwarnings("ignore")


def lasting_z(args):
    """Run the tool on one fake test; return |truth - forecast| in units of the tool's raw sd."""
    fid, df, truth = args
    k = max(4, math.ceil(0.25 * len(df)))
    f = forecast_test(df.iloc[:k], planned_days=float(df.time_since_start.iloc[-1]),
                      planned_users=float(df.count_c.iloc[-1] + df.count_t.iloc[-1]))
    pr = json.loads(PRIORS_PATH.read_text())
    sd_raw = (f.lasting_hi - f.lasting_lo) / (2 * pr.get("lasting_range_scale_80", pr["range_scale_80"]))
    return abs(truth - f.lasting_effect) / sd_raw


def check_one(seed):
    rng = np.random.default_rng(1000 + seed)
    ex.TRUE.update(lift=float(rng.uniform(-0.006, 0.006)), boost=float(rng.uniform(0.002, 0.015)),
                   fade=float(math.exp(rng.uniform(math.log(1), math.log(20)))))
    ex.TRUE["boost"] *= np.sign(ex.TRUE["lift"])          # novelty: boost goes the same way as lift
    full = ex.example_test(full=True, seed=seed, planned_days=60)
    df = full[full.time_since_start <= 15]
    f = forecast_test(df, planned_days=60)
    obs_end = full.mean_t.iloc[-1] / full.mean_c.iloc[-1] - 1
    tl = full.attrs["true_lasting_effect"]
    return dict(seed=seed, **{k: v for k, v in ex.TRUE.items()},
                end_err_tool=100 * abs(f.effect_at_end - obs_end), end_err_b0=100 * abs(f.effect_now - obs_end),
                end_covered=f.effect_at_end_lo <= obs_end <= f.effect_at_end_hi,
                lasting_err_tool=100 * abs(f.lasting_effect - tl), lasting_err_b0=100 * abs(f.effect_now - tl),
                lasting_covered=f.lasting_lo <= tl <= f.lasting_hi,
                sign_lasting_ok=np.sign(f.lasting_effect) == np.sign(tl))


def main():
    # ---- A. calibrate the lasting-range width on family A fakes ----
    fake = pd.read_parquet(OUT / "fake_tests.parquet")
    truth = pd.read_csv(OUT / "what_if_results.csv").set_index("id").truth_lasting
    jobs = [(fid, fake[fake.experiment_id == fid].sort_values("time_since_start").reset_index(drop=True), truth[fid])
            for fid in truth.index]
    pr = json.loads(PRIORS_PATH.read_text())
    pr.pop("lasting_range_scale_80", None)                  # start from the end-forecast width
    PRIORS_PATH.write_text(json.dumps(pr, indent=2))
    with Pool() as pool:
        z = np.array(pool.map(lasting_z, jobs))
    pr["lasting_range_scale_80"] = float(np.quantile(z, 0.80))
    PRIORS_PATH.write_text(json.dumps(pr, indent=2))
    print(f"A. lasting-effect range scale learned on {len(z)} fake tests: {pr['lasting_range_scale_80']:.2f} "
          f"(end-forecast scale is {pr['range_scale_80']:.2f})")

    # ---- B. independent check on 40 new random tests ----
    with Pool() as pool:
        r = pd.DataFrame(pool.map(check_one, range(40)))
    r.to_csv(OUT / "tool_validation.csv", index=False)
    s = pd.DataFrame({
        "tool": [r.end_err_tool.mean(), r.end_covered.mean(), r.lasting_err_tool.mean(), r.lasting_covered.mean(),
                 r.sign_lasting_ok.mean()],
        "nothing changes": [r.end_err_b0.mean(), np.nan, r.lasting_err_b0.mean(), np.nan, np.nan]},
        index=["end effect error (% pts)", "end effect 80% coverage", "lasting effect error (% pts)",
               "lasting effect 80% coverage", "lasting effect sign right"])
    print("\nB. independent check, 40 new made-up tests (15 of 60 days seen):")
    print(s.round(3).to_string())
    s.to_csv(OUT / "tool_validation_summary.csv")
    print(f"\nTool better than 'nothing changes': end {(r.end_err_tool < r.end_err_b0).mean():.0%} of tests, "
          f"lasting {(r.lasting_err_tool < r.lasting_err_b0).mean():.0%} of tests")


if __name__ == "__main__":
    main()
