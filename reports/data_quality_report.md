# ASOS data quality report

- Rows: 24,153; tests: 78; test-variants: 99; series: 396
- Duplicate time points: 0
- Missing values per column: {'variance_c': 778, 'variance_t': 779}

## Cumulative check
- Control counts never go down in any series.
- Treatment counts go down in 2 test-variant(s), each once and by under 0.5%:
  - 4db6c7 variant 2: count_t drops by 3,182 of 727,149 (0.44%)
  - b3280a variant 1: count_t drops by 5,516 of 3,074,761 (0.18%)
- These are kept: the glitch is tiny and comes from the source data, not from our code.

## SRM (p < 0.001), sorted by ratio

| test | variant | control | treatment | ratio | gap % |
| --- | --- | --- | --- | --- | --- |
| 54a85a | 0 | 3,320,536 | 102,316 | 0.0308 | 96.92 |
| c3d89d | 2 | 5,791,379 | 4,965,423 | 0.8574 | 14.26 |
| 329386 | 2 | 3,892,143 | 3,774,952 | 0.9699 | 3.01 |
| 64dc88 | 2 | 14,062,410 | 13,642,321 | 0.9701 | 2.99 |
| 329386 | 1 | 3,892,143 | 3,777,635 | 0.9706 | 2.94 |
| 64dc88 | 1 | 14,062,410 | 13,649,643 | 0.9706 | 2.94 |
| 26bd38 | 1 | 3,813,696 | 3,798,788 | 0.9961 | 0.39 |
| a68bf4 | 1 | 31,514,811 | 31,432,671 | 0.9974 | 0.26 |
| 834947 | 1 | 15,071,694 | 15,041,855 | 0.9980 | 0.20 |
| 530a76 | 1 | 56,484,793 | 56,448,212 | 0.9994 | 0.06 |
| eeefa3 | 3 | 708,824 | 1,415,810 | 1.9974 | 99.74 |
| 81761c | 2 | 1,876,887 | 14,690,234 | 7.8269 | 682.69 |
