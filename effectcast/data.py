"""
Turn the cleaned ASOS data into prediction tasks.

One task = one series (test, variant, metric).
The model may only see the EARLY part (first 25% of time points).
It must predict the FINAL relative effect (last time point).
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

KEYS = ["experiment_id", "variant_id", "metric_id"]
EARLY_FRAC = 0.25


@dataclass
class Task:
    experiment_id: str
    variant_id: int
    metric_id: int
    # what the model is allowed to see (early part only)
    t: np.ndarray          # time in days for each early point
    rel: np.ndarray        # relative effect at each early point
    rel_se: np.ndarray     # its standard error
    n: np.ndarray          # total users (control + treatment) at each early point
    # planning info a company knows before the test starts
    t_final: float         # planned end of test (days)
    n_final: float         # planned final number of users
    # the answer (hidden from the model, used only for scoring)
    final_rel: float
    final_rel_se: float

    @property
    def early_rel(self):
        return self.rel[-1]

    @property
    def early_se(self):
        return self.rel_se[-1]

    @property
    def drift_se(self):
        """
        Noise in (final - early) if the true effect never changed.
        The final estimate already contains the early users, so the shared
        noise cancels: Var(final - early) = Var(early) - Var(final).
        We use the PLANNED final sample size to project Var(final),
        so no hidden information is used.
        """
        se_final_projected = self.early_se * math.sqrt(self.n[-1] / self.n_final)
        return math.sqrt(max(self.early_se ** 2 - se_final_projected ** 2, 1e-12))


def build_tasks(clean: pd.DataFrame, keep: pd.DataFrame) -> list[Task]:
    """clean = cleaned rows from Stage 1. keep = series that passed the Stage 1 filters."""
    keep_idx = set(map(tuple, keep[KEYS].values))
    tasks = []
    for key, s in clean.groupby(KEYS):
        if key not in keep_idx:
            continue
        s = s.sort_values("time_since_start")
        k = max(1, math.ceil(EARLY_FRAC * len(s)))   # same early rule as Stage 1
        early, last = s.iloc[:k], s.iloc[-1]
        tasks.append(Task(
            experiment_id=key[0], variant_id=int(key[1]), metric_id=int(key[2]),
            t=early["time_since_start"].to_numpy(),
            rel=early["rel_effect"].to_numpy(),
            rel_se=early["rel_se"].to_numpy(),
            n=(early["count_c"] + early["count_t"]).to_numpy(),
            t_final=float(last["time_since_start"]),
            n_final=float(last["count_c"] + last["count_t"]),
            final_rel=float(last["rel_effect"]),
            final_rel_se=float(last["rel_se"]),
        ))
    return tasks
