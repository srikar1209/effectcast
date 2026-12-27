"""
Shopper behavior rules, used to check which rules match real ASOS control groups.

We use metric 1, a yes/no metric: "has this user bought at least once so far?"
(its variance equals p * (1 - p) exactly, so it is binary).

Each model returns, for every time step:
    entered(t)    share of all possible shoppers who have visited at least once
                  (real data: count_c grows the same way)
    converted(t)  share of entered shoppers who have bought at least once
                  (real data: mean_c)

To keep the fit smooth and repeatable, we track PROBABILITIES for each shopper type
instead of random coin flips (an "expected value" agent model).
In each small time step dt, an alive shopper visits with chance 1 - exp(-rate * dt).
"""

import numpy as np
from scipy import stats

N_RATE_Q, N_CHURN_Q = 40, 10   # shopper types: 40 visit-rate levels x 10 churn levels


def _quantiles(n):
    """Evenly spaced points inside (0, 1), used to cut a distribution into n equal groups."""
    return (np.arange(n) + 0.5) / n


def new_rules(times, rate_shape, rate_mean, churn_a, churn_b, buy_prob, inflow=0.0):
    """
    NEW rules (BTYD / BG-NBD style):
      - each shopper has their own visit rate (gamma distribution: few heavy, many light)
      - after each visit, each shopper may leave forever, with their own chance (beta distribution)
      - each visit leads to a purchase with chance buy_prob
    Heavy users arriving first is NOT a rule: it comes out of the different visit rates.
      - inflow: brand-new possible shoppers join every day (ads, search, word of mouth),
        as a share of the starting group per day. 0 = a fixed group of shoppers.
    """
    rates = stats.gamma.ppf(_quantiles(N_RATE_Q), rate_shape, scale=rate_mean / rate_shape)
    churns = stats.beta.ppf(_quantiles(N_CHURN_Q), churn_a, churn_b)
    rate, churn = np.meshgrid(rates, churns)            # every combination = one shopper type
    rate, churn = rate.ravel(), churn.ravel()

    # probability of each state, per shopper type
    not_entered = np.ones_like(rate)    # alive, never visited
    entered_no = np.zeros_like(rate)    # alive, visited, not bought yet
    entered_yes = np.zeros_like(rate)   # alive, bought at least once
    gone_no = np.zeros_like(rate)       # left forever, never bought
    gone_yes = np.zeros_like(rate)      # left forever, had bought

    out_entered, out_conv = [], []
    t_prev = 0.0
    for t in times:
        dt = t - t_prev
        t_prev = t
        not_entered = not_entered + inflow * dt   # new possible shoppers join (same mix of types)
        v = 1 - np.exp(-rate * dt)      # chance of a visit in this step
        x = not_entered * v             # first-time visitors
        y = entered_no * v              # returning visitors who have not bought yet
        z = entered_yes * v             # returning visitors who already bought
        can_buy = x + y                 # visitors who could buy for the first time
        # after the visit: buy with chance buy_prob, then leave forever with chance churn
        not_entered = not_entered - x
        entered_no = entered_no - y + can_buy * (1 - buy_prob) * (1 - churn)
        entered_yes = entered_yes - z + (can_buy * buy_prob + z) * (1 - churn)
        gone_no = gone_no + can_buy * (1 - buy_prob) * churn
        gone_yes = gone_yes + (can_buy * buy_prob + z) * churn

        ent = (entered_no + entered_yes + gone_no + gone_yes).mean()   # everyone who visited at least once
        out_entered.append(ent)
        out_conv.append((entered_yes + gone_yes).mean() / max(ent, 1e-12))
    return np.array(out_entered), np.array(out_conv)


def old_rules(times, rate0, habit, churn, buy_prob, inflow=0.0, k_max=40):
    """
    OLD rules:
      - everyone has the same starting visit rate
      - habit GROWS: after each visit, the visit rate is multiplied by `habit` (capped)
      - everyone has the same chance of leaving after each visit
    We track the chance of being in each state (number of visits so far, bought yet?, alive?).
    """
    k = np.arange(k_max + 1)
    rate_k = np.minimum(rate0 * habit ** k, 50.0)
    alive_no = np.zeros(k_max + 1); alive_no[0] = 1.0   # alive, k visits, not bought
    alive_yes = np.zeros(k_max + 1)                      # alive, k visits, bought
    gone_no = gone_yes = 0.0
    out_entered, out_conv = [], []
    t_prev = 0.0
    for t in times:
        dt = t - t_prev
        t_prev = t
        alive_no[0] += inflow * dt     # new possible shoppers join
        v = 1 - np.exp(-rate_k * dt)
        vis_no, vis_yes = alive_no * v, alive_yes * v
        new_no, new_yes = alive_no - vis_no, alive_yes - vis_yes
        # visitors move to k+1 visits, may buy, then may leave
        stay = 1 - churn
        new_no[1:] += vis_no[:-1] * (1 - buy_prob) * stay
        new_yes[1:] += (vis_no[:-1] * buy_prob + vis_yes[:-1]) * stay
        new_no[-1] += vis_no[-1] * (1 - buy_prob) * stay      # cap at k_max
        new_yes[-1] += (vis_no[-1] * buy_prob + vis_yes[-1]) * stay
        gone_no += (vis_no * (1 - buy_prob)).sum() * churn
        gone_yes += (vis_no * buy_prob + vis_yes).sum() * churn
        alive_no, alive_yes = new_no, new_yes
        ent = alive_no[1:].sum() + alive_yes.sum() + gone_no + gone_yes
        out_entered.append(ent)
        out_conv.append((alive_yes.sum() + gone_yes) / max(ent, 1e-12))
    return np.array(out_entered), np.array(out_conv)
