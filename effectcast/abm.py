"""
The EffectCast agent-based model: shoppers in a control group and a treatment group.

SHOPPER RULES (tested on 67 real ASOS control groups, see check_shopper_rules.py):
  - each shopper has their own visit rate (gamma distribution: a few heavy, many light)
  - after each visit, a shopper may leave forever, with their own chance (beta distribution)
  - brand-new possible shoppers keep arriving every day (inflow)
  - each visit leads to a first purchase with chance buy_prob
  Heavy users arriving first is not a rule: it comes out of the different visit rates.

TREATMENT RULES (3 numbers, calibrated on the early part of each test):
  - lift:  lasting change in the chance to buy per visit (+0.05 = 5% more likely, forever)
  - boost: extra change when the treatment is NEW to a shopper (novelty if same sign as lift,
           primacy if the opposite sign)
  - fade:  days until the boost shrinks to 37% (e^-1). Each shopper's clock starts at THEIR
           first visit, as in Microsoft's user-learning research.
  Buy chance per visit for a treated shopper = buy_prob * (1 + lift + boost * exp(-age / fade))

OUTPUT, in the same format as ASOS (cumulative, metric 1 = "bought at least once so far"):
  entered(t)   share of possible shoppers who visited at least once (same in both groups)
  conv_c(t)    control: share of entered shoppers who bought at least once
  conv_t(t)    treatment: same, for the treatment group

HOW NOVELTY PER SHOPPER IS TRACKED (without tracking every single person):
  For the "entered, not bought yet" shoppers we keep two numbers per shopper type:
      E = how many there are,   W = sum over them of exp(-age / fade)
  W / E is their average remaining excitement. Every step, W shrinks by exp(-dt / fade),
  and new visitors add excitement 1. This is exact for the average, and a close
  approximation for who buys (we treat excitement as equal within a type).
"""

import numpy as np
from scipy import stats

N_RATE_Q, N_CHURN_Q = 40, 10


def _quantiles(n):
    return (np.arange(n) + 0.5) / n


def shopper_types(rate_shape, rate_mean, churn_a, churn_b):
    """Cut the visit-rate and churn distributions into 40 x 10 equally likely shopper types."""
    rates = stats.gamma.ppf(_quantiles(N_RATE_Q), rate_shape, scale=rate_mean / rate_shape)
    churns = stats.beta.ppf(_quantiles(N_CHURN_Q), churn_a, churn_b)
    rate, churn = np.meshgrid(rates, churns)
    return rate.ravel(), churn.ravel()


def simulate_arm(times, shopper, lift=0.0, boost=0.0, fade=7.0):
    """
    One group of shoppers. shopper = dict(rate_shape, rate_mean, churn_a, churn_b, buy_prob, inflow).
    lift = boost = 0 gives the control group.
    Returns entered(t), converted(t) as numpy arrays.
    """
    rate, churn = shopper_types(shopper["rate_shape"], shopper["rate_mean"],
                                shopper["churn_a"], shopper["churn_b"])
    q, inflow = shopper["buy_prob"], shopper.get("inflow", 0.0)
    q_new = np.clip(q * (1 + lift + boost), 0, 1)          # buy chance on a shopper's first visit

    NE = np.ones_like(rate)              # not entered yet (never visited)
    E0 = np.zeros_like(rate)             # entered, alive, not bought yet
    W = np.zeros_like(rate)              # excitement-weighted amount of E0
    E1 = np.zeros_like(rate)             # entered, alive, bought
    G0 = np.zeros_like(rate)             # left forever, never bought
    G1 = np.zeros_like(rate)             # left forever, had bought

    entered, converted = [], []
    t_prev = 0.0
    for t in times:
        dt = t - t_prev
        t_prev = t
        NE = NE + inflow * dt                               # new possible shoppers
        W = W * np.exp(-dt / fade)                          # everyone's excitement fades
        v = 1 - np.exp(-rate * dt)                          # chance of a visit this step

        x, y, z = NE * v, E0 * v, E1 * v                    # first visits, returning non-buyers, returning buyers
        x_buy = x * q_new
        # returning non-buyers: lasting part + their remaining excitement
        y_buy = np.clip(q * ((1 + lift) * y + boost * W * v), 0, y)
        y_buy_share = np.divide(y_buy, y, out=np.zeros_like(y), where=y > 0)

        stay = 1 - churn
        NE = NE - x
        E0_new = E0 - y + (x - x_buy) * stay + (y - y_buy) * stay
        W = W - W * v + W * v * (1 - y_buy_share) * stay + (x - x_buy) * stay   # newcomers start with excitement 1
        E0 = E0_new
        E1 = E1 - z + (x_buy + y_buy + z) * stay
        G0 = G0 + ((x - x_buy) + (y - y_buy)) * churn
        G1 = G1 + (x_buy + y_buy + z) * churn

        ent = (E0 + E1 + G0 + G1).mean()
        entered.append(ent)
        converted.append((E1 + G1).mean() / max(ent, 1e-12))
    return np.array(entered), np.array(converted)


def simulate_test(times, shopper, lift, boost, fade):
    """
    Control and treatment groups from the SAME shoppers (randomization makes them alike).
    Returns entered(t), conv_c(t), conv_t(t), relative effect(t) = conv_t / conv_c - 1.
    """
    ent, conv_c = simulate_arm(times, shopper)
    _, conv_t = simulate_arm(times, shopper, lift, boost, fade)
    return ent, conv_c, conv_t, conv_t / conv_c - 1
