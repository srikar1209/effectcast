"""
Plan an A/B test BEFORE launch, with a synthetic population built from past tests.

No data from the new test is used. What we bring from history:
  - a LIBRARY of shopper populations: the shopper numbers fitted to each past test's control group
    (each one = 400 shopper types with their own visit rate and churn, plus new arrivals)
  - typical effect sizes from past tests (tau_lift, tau_boost) and the fade grid

What the company gives us (known before launch):
  - planned length of the test (days)
  - planned total number of users (both groups)
  - baseline rate: the share of users who buy during a test like this (from past data)

What we predict, for every day of the planned test:
  1. users so far           every past population is re-run on the NEW schedule; we take the middle
                            and an 80% band across populations
  2. buy rate so far        same idea ("bought at least once so far" rises over time)
  3. noise of the effect    from users and buy rate -> smallest effect you can detect (80% power)
  4. how far the effect may still move by the planned end, if you read the result on that day:
                            plain noise PLUS novelty or primacy that fades (from the ABM),
                            averaged over past populations, fade values, and typical effect sizes

Why re-run past populations instead of just copying past curves? Shoppers live in real days
(they visit every few days), so a 10-day test and a 60-day test have different shapes.
The ABM can re-run a past population on any schedule. A plain copy of past curves cannot.
"""

import math
from dataclasses import dataclass, asdict, field

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from .abm import simulate_arm
from .calibrate import shape_curves, FADES
from .fit_shoppers import to_params

Z_POWER = 1.96 + 0.8416      # 5% two-sided test with 80% power: effect must be 2.8 noise units


def member_curves(times, shopper, with_shapes=True):
    """Re-run one past population on a new schedule. Shares are of the value at the planned end."""
    entered, conv = simulate_arm(times, shopper)          # control group (no treatment)
    out = dict(users=entered / entered[-1], rate=conv / conv[-1])
    if with_shapes:
        out["gL"], out["gB"] = shape_curves(times, shopper)
    return out


def relative_se(users_share, rate_share, planned_users, baseline_rate):
    """
    Noise (standard error) of the relative effect, treatment vs control, half the users in each.
        se = sqrt( 2 * p * (1 - p) / users_per_group ) / p
    """
    n_group = np.maximum(np.asarray(users_share) * planned_users / 2, 1.0)
    p = np.clip(np.asarray(rate_share) * baseline_rate, 1e-6, 1 - 1e-6)
    return np.sqrt(2 * p * (1 - p) / n_group) / p


def mixture_halfwidth(sds, level=0.8):
    """
    Half-width q of the range [-q, +q] that holds `level` of a mixture of zero-centered bell curves
    with these spreads (equal weight each).
    """
    sds = np.maximum(np.asarray(sds, float), 1e-12)
    return brentq(lambda q: np.mean(2 * stats.norm.cdf(q / sds) - 1) - level, 0, 20 * sds.max())


def move_sds(member, se, look, tau_lift, tau_boost):
    """
    Spreads of (effect seen at the end - effect seen at `look`), one per fade value, for one population.
      true change:  lift * (gL_end - gL_look) + boost * (gB_end - gB_look)
      noise change: cumulative data share users, so Var = se_look^2 - se_end^2
    lift ~ Normal(0, tau_lift^2), boost ~ Normal(0, tau_boost^2) (typical sizes from past tests)
    """
    dL = member["gL"][-1] - member["gL"][look]
    dB = member["gB"][:, -1] - member["gB"][:, look]
    noise = max(se[look] ** 2 - se[-1] ** 2, 0.0)
    return np.sqrt(tau_lift ** 2 * dL ** 2 + tau_boost ** 2 * dB ** 2 + noise)


def predict_schedule(times, library, planned_users, baseline_rate, tau_lift, tau_boost,
                     looks=None, level=0.8, members=None):
    """
    Core prediction used by both the tool and the validation script.
    library: list of shopper dicts (past populations). Returns a dict of arrays over `times`.
    looks: indexes of time points to compute the move range for (default: all).
    """
    times = np.asarray(times, float)
    if members is None:
        members = [member_curves(times, s) for s in library]
    U = np.array([m["users"] for m in members])
    R = np.array([m["rate"] for m in members])
    SE = np.array([relative_se(m["users"], m["rate"], planned_users, baseline_rate) for m in members])
    looks = range(len(times)) if looks is None else looks
    move, noise_only = {}, {}
    for k in looks:
        sds = np.concatenate([move_sds(m, se, k, tau_lift, tau_boost) for m, se in zip(members, SE)])
        move[k] = mixture_halfwidth(sds, level)
        noise_only[k] = mixture_halfwidth(np.sqrt(np.maximum(SE[:, k] ** 2 - SE[:, -1] ** 2, 0)), level)
    return dict(
        users_mid=np.median(U, 0), users_lo=np.quantile(U, 0.1, 0), users_hi=np.quantile(U, 0.9, 0),
        rate_mid=np.median(R, 0), rate_lo=np.quantile(R, 0.1, 0), rate_hi=np.quantile(R, 0.9, 0),
        se=np.median(SE, 0), move=move, noise_only=noise_only, members=members)


@dataclass
class TestPlan:
    planned_days: float
    planned_users: float
    baseline_rate: float
    target_effect: float | None
    smallest_detectable_at_end: float     # relative effect you can detect at the planned end (80% power)
    days_to_detect_target: float | None   # first day the target effect becomes detectable
    earliest_safe_read_day: float | None  # first day the result can't move more than the target by the end
    users_needed_for_target: float | None
    advice: str
    days: list = field(default_factory=list)
    users_mid: list = field(default_factory=list)
    users_lo: list = field(default_factory=list)
    users_hi: list = field(default_factory=list)
    rate_mid: list = field(default_factory=list)
    detectable: list = field(default_factory=list)   # smallest detectable effect if you stop on that day
    may_still_move: list = field(default_factory=list)   # 80% range (+/-) of the move until the planned end
    noise_only_move: list = field(default_factory=list)  # same, if the effect never changed (standard view)

    def to_dict(self):
        return asdict(self)

    def summary(self):
        pct = lambda x: "n/a" if x is None else f"{100 * x:.2f}%"
        day = lambda x: "never in the planned test" if x is None else f"day {x:g}"
        lines = [
            f"Planned: {self.planned_days:g} days, {self.planned_users:,.0f} users, baseline rate {100 * self.baseline_rate:.2f}%",
            f"Users by day {self.days[len(self.days) // 4]:g}: about {self.users_mid[len(self.days) // 4]:,.0f} "
            f"(80% band {self.users_lo[len(self.days) // 4]:,.0f} to {self.users_hi[len(self.days) // 4]:,.0f})",
            f"Smallest effect you can detect at the planned end: {pct(self.smallest_detectable_at_end)} (relative)",
        ]
        if self.target_effect is not None:
            lines += [f"Target effect {pct(self.target_effect)} becomes detectable: {day(self.days_to_detect_target)}",
                      f"Earliest safe day to read the result: {day(self.earliest_safe_read_day)}"]
        lines.append(f"Advice: {self.advice}")
        return "\n".join(lines)


def plan_test(planned_days, planned_users, baseline_rate, target_effect=None, step_days=0.5,
              priors=None, library_size=None):
    """
    Plan a test before launch. target_effect = smallest RELATIVE effect you care about (0.01 = 1%).
    """
    from .forecast import load_priors
    if planned_days <= 1 or planned_users <= 100:
        raise ValueError("Need planned_days > 1 and planned_users > 100.")
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate must be a share between 0 and 1 (for example 0.05 for 5%).")
    if target_effect is not None and target_effect <= 0:
        raise ValueError("target_effect must be positive (for example 0.01 for a 1% change).")
    pr = priors or load_priors()
    library = [to_params(z) for z in pr["shopper_library_z"]][:library_size]
    times = np.arange(step_days, planned_days + step_days / 2, step_days)
    times[-1] = planned_days
    P = predict_schedule(times, library, planned_users, baseline_rate, pr["tau_lift"], pr["tau_boost"])

    detectable = Z_POWER * P["se"]
    move = np.array([P["move"][k] for k in range(len(times))])
    noise_only = np.array([P["noise_only"][k] for k in range(len(times))])
    at_end = float(detectable[-1])

    days_detect = safe_day = needed = None
    if target_effect is not None:
        ok = np.where(detectable <= target_effect)[0]
        days_detect = float(times[ok[0]]) if len(ok) else None
        # read on day t is "safe" if the result can't move by more than the target before the end
        # (checked from that day on, so a later bump doesn't count as safe)
        bad = np.where(move > target_effect)[0]
        first_safe = 0 if len(bad) == 0 else bad[-1] + 1
        safe_day = float(times[first_safe]) if first_safe < len(times) else None
        if at_end > target_effect:
            needed = float(planned_users * (at_end / target_effect) ** 2)

    if target_effect is None:
        advice = "Give a target effect to get a recommended test length."
    elif days_detect is None:
        advice = (f"Too small to detect a {100 * target_effect:.2f}% effect. "
                  f"Plan about {needed:,.0f} users, or a longer test.")
    else:
        read_day = max(days_detect, safe_day or planned_days)
        advice = (f"Run at least until day {read_day:g}. Before that, the result is either too noisy "
                  f"or may still move by more than {100 * target_effect:.2f}% (noise plus novelty fading).")

    return TestPlan(
        planned_days=float(planned_days), planned_users=float(planned_users), baseline_rate=float(baseline_rate),
        target_effect=target_effect, smallest_detectable_at_end=at_end, days_to_detect_target=days_detect,
        earliest_safe_read_day=safe_day, users_needed_for_target=needed, advice=advice,
        days=[float(x) for x in times],
        users_mid=[float(x) for x in P["users_mid"] * planned_users],
        users_lo=[float(x) for x in P["users_lo"] * planned_users],
        users_hi=[float(x) for x in P["users_hi"] * planned_users],
        rate_mid=[float(x) for x in P["rate_mid"] * baseline_rate],
        detectable=[float(x) for x in detectable], may_still_move=[float(x) for x in move],
        noise_only_move=[float(x) for x in noise_only])
