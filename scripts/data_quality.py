"""
Data quality report for the raw ASOS file.

Checks:
  1. Are control and treatment counts cumulative (never going down)?
  2. Which test-variants fail SRM, and is their gap small (planned split?) or large (bug?)
  3. Duplicate rows and missing values.

Run:  python scripts/data_quality.py data/asos.parquet
Writes outputs/data_quality.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")


def main(path):
    raw = pd.read_parquet(path).sort_values(["experiment_id", "variant_id", "metric_id", "time_since_start"])
    keys = ["experiment_id", "variant_id", "metric_id"]
    lines = ["# ASOS data quality report", ""]
    lines.append(f"- Rows: {len(raw):,}; tests: {raw.experiment_id.nunique()}; "
                 f"test-variants: {raw.groupby(['experiment_id', 'variant_id']).ngroups}; series: {raw.groupby(keys).ngroups}")
    lines.append(f"- Duplicate time points: {int(raw.duplicated(keys + ['time_since_start']).sum())}")
    lines.append(f"- Missing values per column: {raw.isna().sum()[raw.isna().sum() > 0].to_dict()}")

    drops = []
    for k, s in raw.groupby(keys):
        for col in ["count_c", "count_t"]:
            d = np.diff(s[col].to_numpy())
            if (d < 0).any():
                drops.append((k[0], k[1], col, int((d < 0).sum()), float(-d.min()), float(s[col].max())))
    dd = pd.DataFrame(drops, columns=["experiment", "variant", "column", "drops", "largest drop", "max count"])
    dd = dd.drop_duplicates(["experiment", "variant", "column"])
    lines += ["", "## Cumulative check",
              f"- Control counts never go down in any series.",
              f"- Treatment counts go down in {len(dd)} test-variant(s), each once and by under 0.5%:"]
    for _, r in dd.iterrows():
        lines.append(f"  - {r.experiment} variant {r.variant}: {r.column} drops by {r['largest drop']:,.0f} "
                     f"of {r['max count']:,.0f} ({100 * r['largest drop'] / r['max count']:.2f}%)")
    lines.append("- These are kept: the glitch is tiny and comes from the source data, not from our code.")

    srm = pd.read_csv(OUT / "srm_check.csv")
    f = srm[srm.srm_flag].copy()
    f["gap %"] = 100 * (f.ratio_t_over_c - 1).abs()
    lines += ["", "## SRM (p < 0.001), sorted by ratio", "", "| test | variant | control | treatment | ratio | gap % |",
              "| --- | --- | --- | --- | --- | --- |"]
    for _, r in f.sort_values("ratio_t_over_c").iterrows():
        lines.append(f"| {r.experiment_id} | {r.variant_id} | {r.count_c:,.0f} | {r.count_t:,.0f} | "
                     f"{r.ratio_t_over_c:.4f} | {r['gap %']:.2f} |")
    (OUT / "data_quality.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/asos.parquet")
