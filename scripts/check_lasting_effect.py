"""
Can the tool's "lasting effect" (once novelty is gone) be trusted? Added 2026-12-31.

calibrate_tool.py compared that number only with "nothing changes", a weak rival. Here we also compare it
with the simplest guess possible: "the lasting effect is always zero".

  Part A: 200 new made-up tests with ASOS-like sizes (lift -0.6% to +0.6%, boost 0.2% to 1.5%).
  Part B: 240 new made-up tests with bigger effects too (lift 0% to 3%, boost 0% to 5%).
The tool sees the first 11 of 44 days, as in the ASOS backtest.

Run:  python scripts/check_lasting_effect.py      (about 5 minutes on 2 cores; needs no data)
Writes outputs/lasting_effect_check.csv and outputs/lasting_effect_by_size.csv
"""

import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import effectcast.example as ex
from effectcast.forecast import forecast_test

OUT = Path("outputs")
DAYS, SEEN = 44, 11


def one(job):
    part, lift, boost, fade, seed, users = job
    warnings.filterwarnings("ignore")
    ex.TRUE.update(lift=lift, boost=boost, fade=fade)
    full = ex.example_test(days_seen=SEEN, planned_days=DAYS, users=users, seed=seed, full=True)
    f = forecast_test(full[full.time_since_start <= SEEN].reset_index(drop=True), DAYS, users)
    end, last = full.attrs["true_effect_at_end"], full.attrs["true_lasting_effect"]
    return dict(part=part, users=users, lift=lift, now=f.effect_now, end=f.effect_at_end, end_true=end,
                end_ok=f.effect_at_end_lo <= end <= f.effect_at_end_hi, lasting=f.lasting_effect, lasting_true=last,
                lasting_ok=f.lasting_lo <= last <= f.lasting_hi, says_nonzero=f.lasting_lo > 0 or f.lasting_hi < 0)


def main():
    OUT.mkdir(exist_ok=True)
    rng, jobs = np.random.default_rng(11), []
    for users in (6_000_000, 60_000_000):
        for i in range(100):
            lift = rng.uniform(-0.006, 0.006)
            jobs.append(("A", lift, np.sign(lift) * rng.uniform(0.002, 0.015),
                         float(np.exp(rng.uniform(0, np.log(20)))), i, users))
    rng = np.random.default_rng(7)
    for i in range(240):
        jobs.append(("B", rng.choice([0, .002, .004, .006, .01, .02, .03]), rng.choice([0, .005, .01, .015, .03, .05]),
                     float(np.exp(rng.uniform(0, 3))), i, 6_000_000))
    with Pool() as pool:
        d = pd.DataFrame(pool.map(one, jobs, chunksize=5))

    err = lambda a, b: 100 * (a - b).abs().mean()
    a, b = d[d.part == "A"], d[d.part == "B"]
    table = pd.DataFrame([
        ("lasting effect", "tool", err(a.lasting, a.lasting_true)),
        ("lasting effect", "always zero", err(0 * a.lasting, a.lasting_true)),
        ("lasting effect", "half of the effect so far", err(a.now / 2, a.lasting_true)),
        ("lasting effect", "nothing changes", err(a.now, a.lasting_true)),
        ("effect at the end", "tool", err(a.end, a.end_true)),
        ("effect at the end", "nothing changes", err(a.now, a.end_true)),
    ], columns=["target", "method", "average error (% points)"])
    size = b.groupby("lift").agg(tests=("lift", "size"), lasting_range_right=("lasting_ok", "mean"),
                                 end_range_right=("end_ok", "mean")).reset_index()
    table.to_csv(OUT / "lasting_effect_check.csv", index=False)
    size.to_csv(OUT / "lasting_effect_by_size.csv", index=False)
    print(table.round(3).to_string(index=False), "\n")
    print(f"Tests where the lasting range leaves out zero: {a.says_nonzero.mean():.0%}\n")
    print(size.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
