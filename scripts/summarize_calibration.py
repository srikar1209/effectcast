"""
Stage 4 summary: add the conformal safety layer to the ABM's ranges on the fake tests,
and test whether the ABM really differs from B2 (paired, same tests).

(This was first run as a one-off command on Stage 4; it is now a script so the pipeline
rebuilds every reported number. It changes no model setting.)

Run after calibrate_abm.py:  python scripts/summarize_calibration.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

OUT = Path("outputs")
Z80 = 1.2816


def main():
    p = pd.read_csv(OUT / "fake_test_predictions.csv")
    a = p[p.method == "ABM (Bayesian)"].reset_index(drop=True)
    sd = (a.width_pct / 2) / Z80                                 # sd implied by the 80% range
    z = (100 * (a["final"] - a["pred"])).abs() / sd
    q = np.array([np.quantile(np.delete(z.values, i), 0.8) for i in range(len(z))])   # leave one out
    a["covered_conf"] = z.values <= q
    a["width_conf"] = 2 * q * sd
    a["is_conf"] = a.width_conf + (2 / 0.2) * np.maximum(100 * (a["final"] - a["pred"]).abs() - q * sd, 0)
    a.to_csv(OUT / "fake_test_conformal_ranges.csv", index=False)

    b2 = p[p.method.str.startswith("B2")].set_index("experiment_id").loc[a.experiment_id].reset_index()
    b0 = p[p.method.str.startswith("B0")].set_index("experiment_id").loc[a.experiment_id].reset_index()
    rows = []
    for name, df, cov, wid, isc in [("B0 nothing changes", b0, "covered", "width_pct", "interval_score_pct"),
                                    ("B2 cross-experiment regression", b2, "covered", "width_pct", "interval_score_pct"),
                                    ("ABM (Bayesian + conformal)", a, "covered_conf", "width_conf", "is_conf")]:
        rows.append(dict(method=name, **{"MAE (% pts)": df.abs_err_pct.mean(), "80% coverage": df[cov].mean(),
                                         "range width (% pts)": df[wid].mean(), "interval score": df[isc].mean(),
                                         "sign accuracy": df.sign_ok.mean()}))
    table = pd.DataFrame(rows).set_index("method")
    print("=== 400 fake tests (true answer known) ===")
    print(table.round(3).to_string())
    table.to_csv(OUT / "fake_test_summary.csv")

    print("\nCoverage by family, ABM raw -> with conformal layer:")
    print(a.groupby("family").agg(raw=("covered", "mean"), conformal=("covered_conf", "mean")).round(2).to_string())

    rng = np.random.default_rng(0)
    for label, d in [("error", a.abs_err_pct.values - b2.abs_err_pct.values),
                     ("interval score", a.is_conf.values - b2.interval_score_pct.values)]:
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        w = int((d < 0).sum())
        print(f"ABM minus B2 {label}: {d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); "
              f"ABM better in {w}/{len(d)} (p={binomtest(w, len(d)).pvalue:.3f})")
    fam = a.family.values
    d = a.abs_err_pct.values - b2.abs_err_pct.values
    print("\nShare of tests where ABM beats B2, by family:",
          {f: round(float((d[fam == f] < 0).mean()), 2) for f in "ABCD"})


if __name__ == "__main__":
    main()
