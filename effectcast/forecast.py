"""
Forecast a NEW A/B test with the EffectCast ABM.

Give it the data you have so far (cumulative, one row per time point) and the planned end of the
test. It returns:
  - the effect you will most likely SEE at the planned end, with an 80% range
  - the effect on RETURNING shoppers once novelty is gone (lift only), with an 80% range.
    Note: after a launch, NEW customers keep arriving and still get the first-visit part of the
    effect, so this number is a caution signal, not the whole long-run value.
  - what the model thinks is going on (novelty or primacy, and how fast it fades)
  - simple ship advice

What the model brings from past tests (effectcast/priors.json, learned on 67 real ASOS tests):
typical shopper behavior, typical effect sizes, and how wide honest ranges should be.

Input columns (same as the ASOS dataset; metric must be yes/no, like "bought at least once"):
    time_since_start   days since the test started
    count_c, count_t   users so far in control / treatment (cumulative)
    mean_c, mean_t     share of those users with a "yes" so far (cumulative)
    variance_c, variance_t   optional; computed as p * (1 - p) if missing
"""

import json
import math
import warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import fit_forecast, shape_curves, FADES
from .fit_shoppers import fit_control
from .shoppers import new_rules

PRIORS_PATH = Path(__file__).with_name("priors.json")
Z80 = 1.2816
REQUIRED = ["time_since_start", "count_c", "mean_c", "count_t", "mean_t"]


# 95% of the ASOS tests the model learned from had a smaller effect (up or down) at this stage
BIG_EFFECT = 0.02


def load_priors(path=PRIORS_PATH):
    return json.loads(Path(path).read_text())


@dataclass
class TestForecast:
    days_seen: float
    planned_days: float
    planned_users: float
    users_projected: bool
    effect_now: float                 # relative effect in the data so far
    effect_now_lo: float
    effect_now_hi: float
    effect_at_end: float              # what you will most likely see at the planned end
    effect_at_end_lo: float
    effect_at_end_hi: float
    lasting_effect: float             # EXPERIMENTAL, stays near zero (see scripts/check_lasting_effect.py)
    lasting_lo: float
    lasting_hi: float
    pattern: str                      # "novelty", "primacy" or "no clear early boost"
    likely_fade_days: float
    advice: str
    path_days: list = field(default_factory=list)      # forecast of the true effect over time
    path_mid: list = field(default_factory=list)
    path_lo: list = field(default_factory=list)
    path_hi: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    def summary(self):
        pct = lambda x: f"{100 * x:+.2f}%"
        return "\n".join([
            f"Data seen: {self.days_seen:g} of {self.planned_days:g} planned days "
            f"({'projected' if self.users_projected else 'planned'} final users: {self.planned_users:,.0f})",
            f"Effect so far:            {pct(self.effect_now)}   (80% range {pct(self.effect_now_lo)} to {pct(self.effect_now_hi)})",
            f"Expected at planned end:  {pct(self.effect_at_end)}   (80% range {pct(self.effect_at_end_lo)} to {pct(self.effect_at_end_hi)})",
            f"Pattern: {self.pattern}; most likely fade: {self.likely_fade_days:g} days (rough guess)",
            f"Advice: {self.advice}",
            f"Experimental, do not use to decide: effect once novelty is gone {pct(self.lasting_effect)} (this number stays near zero)",
        ])


def check_input(df):
    """Clean and check the input. Raises ValueError with a plain message if something is wrong."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Needed: {REQUIRED}")
    df = df[REQUIRED + [c for c in ["variance_c", "variance_t"] if c in df.columns]].copy()
    df = df.dropna(subset=REQUIRED).sort_values("time_since_start").reset_index(drop=True)
    if len(df) < 4:
        raise ValueError("Need at least 4 time points.")
    if df.time_since_start.duplicated().any():
        raise ValueError("Each time point must appear once.")
    if (df[["count_c", "count_t"]] <= 0).any().any():
        raise ValueError("User counts must be positive.")
    if not df[["mean_c", "mean_t"]].stack().between(0, 1, inclusive="neither").all():
        raise ValueError("mean_c and mean_t must be shares between 0 and 1 (a yes/no metric).")
    if (np.diff(df.count_c) < 0).any() or (np.diff(df.count_t) < 0).any():
        warnings.warn("User counts go down at some point; the data should be cumulative.")
    for arm in "ct":
        p = df[f"mean_{arm}"]
        if f"variance_{arm}" not in df:
            df[f"variance_{arm}"] = p * (1 - p)
        elif not np.allclose(df[f"variance_{arm}"], p * (1 - p), rtol=0.05):
            warnings.warn(f"variance_{arm} is not p(1-p): is this really a yes/no metric?")
    return df


def forecast_test(data, planned_days, planned_users=None, priors=None):
    """Forecast one test. `data` is a DataFrame (or CSV path) with the data seen so far."""
    if not isinstance(data, pd.DataFrame):
        data = pd.read_csv(data)
    df = check_input(data)
    pr = priors or load_priors()
    t = df.time_since_start.to_numpy(float)
    if planned_days <= t[-1]:
        raise ValueError(f"planned_days ({planned_days}) must be after the last time point ({t[-1]}).")

    # 1. effect and its noise so far
    y = (df.mean_t / df.mean_c - 1).to_numpy()
    se = (np.sqrt(df.variance_t / df.count_t + df.variance_c / df.count_c) / df.mean_c).to_numpy()
    n = (df.count_c + df.count_t).to_numpy(float)

    if abs(y[-1]) > BIG_EFFECT:
        warnings.warn(f"The effect so far ({100 * y[-1]:+.2f}%) is bigger than in 95% of the ASOS tests this model "
                      "learned from. The forecast range may be too narrow. Retrain on your own past tests if you can.")

    # 2. shopper behavior from the control group, pulled toward typical behavior of past tests
    shopper, population = fit_control(t, df.count_c.to_numpy(float), df.mean_c.to_numpy(float),
                                      np.array(pr["shopper_typical_z"]), np.array(pr["shopper_spread_z"]),
                                      pr["shopper_pull_strength"])

    # 3. time grid up to the planned end, and the final number of users
    dt = float(np.median(np.diff(t)))
    future = np.arange(t[-1] + dt, planned_days + dt / 2, dt)
    future = future[future < planned_days - 1e-9]
    t_full = np.concatenate([t, future, [planned_days]])
    projected = planned_users is None
    if projected:
        entered, _ = new_rules(t_full, **shopper)
        arms = n[-1] / df.count_c.iloc[-1]                       # total users per control user
        planned_users = float(population * entered[-1] * arms)
    planned_users = max(float(planned_users), n[-1])

    # 4. calibrate the 3 treatment numbers on all data so far (frozen method, priors from past tests)
    gL, gB = shape_curves(t_full, shopper)
    k = len(t)
    tl, tb, scale = pr["tau_lift"], pr["tau_boost"], pr["range_scale_80"]

    def at(index, observed=False, novelty=True):
        gb_end = gB[:, index] if novelty else 0 * gB[:, index]
        kw = dict(final_se=se[k - 1] * math.sqrt(n[k - 1] / planned_users)) if observed else {}
        return fit_forecast(y, se, np.append(gL[:k], gL[index]), np.column_stack([gB[:, :k], gb_end]),
                            k, tl, tb, **kw)

    def rng(fc, width=scale):
        sd = (fc.quantile(0.9) - fc.quantile(0.1)) / (2 * Z80)
        return fc.mean, fc.mean - width * sd, fc.mean + width * sd

    end = at(len(t_full) - 1, observed=True)
    lasting = at(len(t_full) - 1, novelty=False)
    e_mid, e_lo, e_hi = rng(end)
    # the lasting effect has its own range width, learned on fake tests with known answers
    l_mid, l_lo, l_hi = rng(lasting, pr.get("lasting_range_scale_80", scale))

    # 5. forecast path of the true effect (for charts), every few points
    idx = np.unique(np.linspace(0, len(t_full) - 1, min(len(t_full), 60)).astype(int))
    path = [rng(at(i)) for i in idx]

    # 6. explain and advise
    same_sign = np.sign(end.boost) == np.sign(end.lift)
    if abs(end.boost) < 0.1 * max(abs(end.lift), 1e-9) or abs(end.boost) < 1e-4:
        pattern = "no clear early boost"
    else:
        pattern = "novelty (early boost that fades)" if same_sign else "primacy (early dip that recovers)"
    # Advice uses only the end-of-test forecast (checked on 67 real ASOS tests). The lasting effect is
    # NOT used: scripts/check_lasting_effect.py shows it is barely better than guessing zero.
    if e_lo > 0:
        advice = "Likely a win by the planned end. After launch, keep a small holdout group to check that it lasts."
    elif e_hi < 0:
        advice = "Likely a loss by the planned end. Don't ship as it is."
    else:
        advice = "Not clear by the planned end: the effect could be either sign. Treat it as no proven effect."

    return TestForecast(
        days_seen=float(t[-1]), planned_days=float(planned_days), planned_users=planned_users,
        users_projected=projected, effect_now=float(y[-1]),
        effect_now_lo=float(y[-1] - Z80 * se[-1]), effect_now_hi=float(y[-1] + Z80 * se[-1]),
        effect_at_end=e_mid, effect_at_end_lo=e_lo, effect_at_end_hi=e_hi,
        lasting_effect=l_mid, lasting_lo=l_lo, lasting_hi=l_hi,
        pattern=pattern, likely_fade_days=float(FADES[np.argmax(end.weights)]), advice=advice,
        path_days=[float(t_full[i]) for i in idx], path_mid=[p[0] for p in path],
        path_lo=[p[1] for p in path], path_hi=[p[2] for p in path])
