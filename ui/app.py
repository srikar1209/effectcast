"""
EffectCast app.

  Forecast your test   upload the data of a running A/B test (or use the example) and get the expected effect
                       at the planned end, with a range and advice
  Plan before launch   a synthetic population built from past tests predicts users, noise, and how far an early
                       result may still move, so you can pick the test length. No test data needed
  Real ASOS backtest   how the forecast did on 67 real tests, with settings frozen in advance
  Pick a headline      extra tool: chance that a new headline beats the current one (no LLM)
  Smart traffic        extra tool: where to send the next visitors (bandit)

Run from the repo root:  streamlit run ui/app.py
Works without the ASOS data (the backtest tab then shows the saved results).
"""

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from effectcast.example import example_test
from effectcast.forecast import forecast_test, REQUIRED
from effectcast.prelaunch import plan_test
from effectcast.picker import compare_headlines
from effectcast.bandit import allocate

OUT = ROOT / "outputs"
RESULTS = ROOT / "results"
BLUE, ORANGE, GRAY, INK = "#2a78d6", "#eb6834", "#9b9a96", "#2c2c2a"
COLORS = {"B0 nothing changes": GRAY, "B2 cross-experiment regression": ORANGE, "ABM (frozen)": BLUE}

st.set_page_config(page_title="EffectCast", layout="wide")
st.title("EffectCast: forecast how your A/B test will end")
st.caption("Simulated shoppers predict the final effect from early data. Extra tools help you plan the test, "
           "pick a headline and share the traffic.")
tab_new, tab_plan, tab_backtest, tab_pick, tab_smart = st.tabs(
    ["Forecast your test", "Plan before launch", "Real ASOS backtest", "Pick a headline", "Smart traffic"])


# ------------------------------------------------------------------ forecast
@st.cache_data(show_spinner=False)
def run_forecast(csv_text, planned_days, planned_users):
    from io import StringIO
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = forecast_test(pd.read_csv(StringIO(csv_text)), planned_days, planned_users)
    return res.to_dict(), [str(w.message) for w in caught]


def show_forecast():
    st.caption("Give the data of a running test (cumulative, yes/no metric such as 'bought at least once'). "
               "The model learned typical shopper behavior and effect sizes from 67 real ASOS tests.")
    left, right = st.columns([1, 2])
    with left:
        source = st.radio("Data", ["Use the example test", "Upload my CSV"], horizontal=True)
        if source == "Upload my CSV":
            up = st.file_uploader("CSV file", type="csv")
            csv_text = up.getvalue().decode() if up else None
        else:
            csv_text = example_test().to_csv(index=False)
            st.caption("Made-up test: 15 of 60 planned days seen. A small lasting lift plus a novelty boost.")
        planned_days = st.number_input("Planned length of the test (days)", min_value=1.0, value=60.0, step=1.0)
        users_known = st.checkbox("I know the planned total users")
        planned_users = st.number_input("Planned total users (both groups)", min_value=1.0, value=3_000_000.0,
                                        step=100_000.0) if users_known else None
        with st.expander("CSV format"):
            st.write("One row per time point, cumulative since the start. Columns: "
                     + ", ".join(f"`{c}`" for c in REQUIRED) + " (optional `variance_c`, `variance_t`).")
            st.download_button("Download a template (the example test)", example_test().to_csv(index=False),
                               "effectcast_example.csv", "text/csv")

    with right:
        if not csv_text:
            st.info("Upload a CSV to get a forecast.")
        else:
            data = pd.read_csv(__import__("io").StringIO(csv_text))
            try:
                with st.spinner("Fitting shoppers and calibrating the model..."):
                    r, warns = run_forecast(csv_text, float(planned_days), planned_users)
            except ValueError as err:
                st.error(f"Can't forecast this file: {err}")
                return
            pct = lambda x: f"{100 * x:+.2f}%"
            m1, m2 = st.columns(2)
            m1.metric("Effect so far", pct(r["effect_now"]),
                      f"80% range {pct(r['effect_now_lo'])} to {pct(r['effect_now_hi'])}", delta_color="off")
            m2.metric(f"Expected on day {r['planned_days']:g}", pct(r["effect_at_end"]),
                      f"80% range {pct(r['effect_at_end_lo'])} to {pct(r['effect_at_end_hi'])}", delta_color="off")

            d = data.sort_values("time_since_start")
            seen = d.mean_t / d.mean_c - 1
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=r["path_days"] + r["path_days"][::-1],
                                     y=[100 * v for v in r["path_hi"]] + [100 * v for v in r["path_lo"]][::-1],
                                     fill="toself", fillcolor="rgba(42,120,214,0.15)", line=dict(width=0),
                                     name="its 80% range", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=r["path_days"], y=[100 * v for v in r["path_mid"]], mode="lines",
                                     line=dict(color=BLUE, width=2), name="model's best guess of the true effect"))
            fig.add_trace(go.Scatter(x=d.time_since_start, y=100 * seen, mode="markers",
                                     marker=dict(color=INK, size=6), name="your data so far"))
            fig.add_hline(y=0, line_color="#ccc")
            fig.update_layout(height=380, xaxis_title="Days since the test started",
                              yaxis_title="Relative effect (%)", margin=dict(t=10),
                              legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(fig)

            for w in warns:
                st.warning(w)
            advice = r["advice"]
            (st.success if advice.startswith("Likely a win") else st.error if advice.startswith("Likely a loss")
             else st.info)(advice)
            st.caption(f"Why the day {r['planned_days']:g} number is not exactly on the line: the line is the true effect. "
                       "The number is what your results page will likely show, so it also keeps the luck "
                       "already in your early data.")
            st.caption(f"What the model sees: {r['pattern']}; fade speed is a rough guess "
                       f"({r['likely_fade_days']:g} days). Final users "
                       f"{'projected' if r['users_projected'] else 'given'}: {r['planned_users']:,.0f}.")
            with st.expander("Experimental: the effect once novelty is gone"):
                st.write(f"The model says {pct(r['lasting_effect'])} (80% range {pct(r['lasting_lo'])} to "
                         f"{pct(r['lasting_hi'])}). **Don't use this number to decide.** On 200 made-up tests it was "
                         "barely better than always guessing zero (error 0.24 vs 0.28), and it misses big lasting "
                         "effects. To measure a lasting effect, keep a small group on the old version after launch.")
            st.download_button("Download this forecast (JSON)", json.dumps(r, indent=2),
                               "effectcast_forecast.json", "application/json")
    st.caption("Checked on 79 results from 67 real ASOS tests: 26% less error than 'nothing changes' (0.213 vs 0.290 "
               "points), and the 80% ranges were right 80% of the time. The best simple method did about as well "
               "(0.214). Limits: group-level model, yes/no metrics only, learned from one online shop.")


with tab_new:
    show_forecast()


# ------------------------------------------------------------------ plan
@st.cache_data(show_spinner=False)
def run_plan(days, users, rate, target):
    return plan_test(days, users, rate, target).to_dict()


with tab_plan:
    st.caption("Before launch, EffectCast builds a synthetic population of shoppers from 67 past ASOS tests "
               "and re-runs it on your planned schedule. No data from your test is needed.")
    left, right = st.columns([1, 2])
    with left:
        p_days = st.number_input("Planned length (days)", min_value=2.0, max_value=120.0, value=28.0, step=1.0)
        p_users = st.number_input("Planned total users (both groups)", min_value=1000.0, value=2_000_000.0,
                                  step=100_000.0)
        p_rate = st.number_input("Baseline rate: share of users who buy during a test like this (%)",
                                 min_value=0.1, max_value=99.0, value=5.0, step=0.5) / 100
        p_target = st.number_input("Smallest effect you care about (relative, %)", min_value=0.05,
                                   value=2.0, step=0.25) / 100
    with right:
        with st.spinner("Re-running past populations on your schedule..."):
            plan = run_plan(float(p_days), float(p_users), float(p_rate), float(p_target))
        day = lambda x: "never" if x is None else f"day {x:g}"
        c1, c2, c3 = st.columns(3)
        c1.metric("Smallest detectable effect at the end", f"{100 * plan['smallest_detectable_at_end']:.2f}%")
        c2.metric("Target becomes detectable", day(plan["days_to_detect_target"]))
        c3.metric("Earliest safe day to read the result", day(plan["earliest_safe_read_day"]))
        (st.error if plan["advice"].startswith("Too small") else st.info)(plan["advice"])
        f1 = go.Figure()
        f1.add_trace(go.Scatter(x=plan["days"] + plan["days"][::-1], y=plan["users_hi"] + plan["users_lo"][::-1],
                                fill="toself", fillcolor="rgba(42,120,214,0.15)", line=dict(width=0),
                                name="80% band across past populations", hoverinfo="skip"))
        f1.add_trace(go.Scatter(x=plan["days"], y=plan["users_mid"], line=dict(color=BLUE, width=2),
                                name="expected users so far"))
        f1.add_trace(go.Scatter(x=plan["days"], y=[plan["planned_users"] * d / plan["planned_days"]
                                                  for d in plan["days"]],
                                line=dict(color=GRAY, dash="dash"), name="standard calculator (even arrivals)"))
        f1.update_layout(height=300, xaxis_title="Day", yaxis_title="Users (both groups)", margin=dict(t=10),
                         legend=dict(orientation="h", y=-0.35))
        st.plotly_chart(f1)
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=plan["days"], y=[100 * v for v in plan["detectable"]],
                                line=dict(color=INK, width=2), name="smallest detectable effect if you stop here"))
        f2.add_trace(go.Scatter(x=plan["days"], y=[100 * v for v in plan["may_still_move"]],
                                line=dict(color=BLUE, width=2),
                                name="how far the result may still move (80%): noise + novelty"))
        f2.add_trace(go.Scatter(x=plan["days"], y=[100 * v for v in plan["noise_only_move"]],
                                line=dict(color=GRAY, dash="dash"), name="same, standard view (noise only)"))
        f2.add_hline(y=100 * p_target, line_dash="dot", line_color=ORANGE, annotation_text="your target",
                     annotation_position="top right")
        f2.update_layout(height=320, xaxis_title="Day you read the result", yaxis_title="Relative effect (%)",
                         margin=dict(t=10), legend=dict(orientation="h", y=-0.35))
        st.plotly_chart(f2)
        st.download_button("Download this plan (JSON)", json.dumps(plan, indent=2), "effectcast_plan.json",
                           "application/json")
    st.caption("Checked on 67 real ASOS tests, each planned using only the other tests: users-so-far error 8.3 "
               "vs 13.0 for a standard calculator (even arrivals), buy-rate error 7.5 vs 15.8. Ranges for how far "
               "an early result still moves caught 82% of real moves (target 80%) vs 68% for the standard "
               "noise-only view. Copying past tests' curves did about as well when past tests looked alike. "
               "Limits: priors come from ASOS (an online retailer); yes/no metrics only.")


# ------------------------------------------------------------------ backtest
with tab_backtest:
    st.caption("Each method saw only the first 25% of a real ASOS test (metric 1) and forecast the last day. "
               "Settings were frozen before this backtest.")
    have_data = (OUT / "asos_backtest_predictions.csv").exists() and (OUT / "clean.parquet").exists()
    table_path = OUT / "asos_backtest_results.csv" if have_data else RESULTS / "asos_backtest_results.csv"
    if (ROOT / "images/forecast_results.png").exists():
        st.image(str(ROOT / "images/forecast_results.png"))
    if table_path.exists():
        st.dataframe(pd.read_csv(table_path, index_col=0).round(3))

    if not have_data:
        st.info("To replay single tests, add the ASOS data and run `python scripts/run_all.py` (see README).")
    else:
        clean = pd.read_parquet(OUT / "clean.parquet")
        preds = pd.read_csv(OUT / "asos_backtest_predictions.csv")
        abm = preds[preds.method == "ABM (frozen)"].copy()
        abm["label"] = (abm.experiment_id + " · variant " + abm.variant_id.astype(int).astype(str)
                        + " · drift z " + abm.drift_z.round(1).astype(str))
        choice = st.selectbox("Replay one test (sorted by how much its effect drifted)",
                              abm.sort_values("drift_z", key=abs, ascending=False).label)
        row = abm[abm.label == choice].iloc[0]
        s = clean[(clean.experiment_id == row.experiment_id) & (clean.variant_id == row.variant_id)
                  & (clean.metric_id == 1)].sort_values("time_since_start")
        t = s.time_since_start.to_numpy()
        k = max(4, math.ceil(0.25 * len(t)))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t[:k], y=100 * s.rel_effect[:k], mode="lines+markers",
                                 name="seen by the models (first 25%)", line=dict(color=INK)))
        fig.add_trace(go.Scatter(x=t[k - 1:], y=100 * s.rel_effect[k - 1:], mode="lines", name="hidden future",
                                 line=dict(color="#b4b2a9", dash="dot")))
        for i, m in enumerate(COLORS):
            p = preds[(preds.method == m) & (preds.series == row.series)].iloc[0]
            x = t[-1] + (i - 1) * 0.6
            fig.add_trace(go.Scatter(x=[x, x], y=[100 * p.pred - p.width_pct / 2, 100 * p.pred + p.width_pct / 2],
                                     mode="lines", line=dict(color=COLORS[m], width=3), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[x], y=[100 * p.pred], mode="markers", marker=dict(color=COLORS[m], size=11),
                                     name=f"{m}: {100 * p.pred:+.2f}% (80% range)"))
        fig.add_vline(x=t[k - 1], line_dash="dash", line_color="#888")
        fig.add_hline(y=0, line_color="#ccc")
        fig.update_layout(height=400, xaxis_title="Days since the test started", yaxis_title="Relative effect (%)",
                          legend=dict(orientation="h", y=-0.3), margin=dict(t=10))
        st.plotly_chart(fig)
        c1, c2 = st.columns(2)
        c1.metric("True final effect", f"{100 * row['final']:+.2f}%")
        c2.metric("ABM forecast", f"{100 * row.pred:+.2f}%", f"error {abs(100 * (row.pred - row['final'])):.2f} pts",
                  delta_color="off")


# ------------------------------------------------------------------ pick a headline
@st.cache_data(show_spinner=False)
def pick(a, b, use_embeddings):
    p, push, meta = compare_headlines(a, b, use_embeddings)
    return p, push.to_dict(), meta


NAMES = {"n_words": "number of words", "n_chars": "number of letters", "question": "asks a question",
         "has_number": "has a number", "starts_number": "starts with a number", "this_these": "'this / here's'",
         "watch_see": "'watch / see / video'", "curiosity": "curiosity phrase", "you": "'you / your'",
         "we": "'we / our'", "i_me": "'I / me / my'", "sent_compound": "overall tone (positive)",
         "sent_pos": "positive words", "sent_neg": "negative words", "exclaim": "exclamation mark",
         "superlative": "'best / most / ever'", "wh_word": "'what / why / how'", "negation": "'not / never'",
         "colon": "colon", "quote": "quotes", "ellipsis": "'...'", "all_caps_words": "ALL CAPS words",
         "sentences": "number of sentences", "avg_word_len": "average word length", "cta": "'share / read'",
         "word choice": "specific words used", "meaning (embeddings)": "overall meaning"}

def show_pick():
    st.caption("Before you test two headlines, see which one is likely to win. Learned from 11,590 real "
               "Upworthy headline A/B tests (2013 to 2015) with a simple text model (no LLM).")
    a = st.text_input("Headline A (current)", "Why We Need More Women In Science")
    b = st.text_input("Headline B (new)", "9 Women Scientists Who Changed The World And You've Never Heard Of Them")
    use_emb = st.checkbox("Also use meaning (embeddings): more accurate; downloads a 70 MB model the first time",
                          value=False)
    if a.strip() and b.strip():
        try:
            with st.spinner("Scoring..."):
                prob, push, meta = pick(a, b, use_emb)
        except ImportError:
            st.error("Embeddings need fastembed: pip install 'effectcast[embeddings]'")
            return
        push = pd.Series(push).sort_values(key=abs, ascending=False).head(6)
        winner = "B" if prob >= 0.5 else "A"
        c1, c2 = st.columns(2)
        c1.metric("Chance B gets more clicks than A", f"{100 * prob:.0f}%")
        c2.metric("Pick", f"{winner} ({100 * max(prob, 1 - prob):.0f}% confident)")
        fig = go.Figure(go.Bar(x=push.values, y=[NAMES.get(k, k) for k in push.index], orientation="h",
                               marker_color=[BLUE if v > 0 else ORANGE for v in push.values]))
        fig.update_layout(height=280, margin=dict(t=10, l=10), xaxis_title="pushes toward B (right) or A (left)",
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig)
    st.caption("Checked on new tests, rules frozen first. Clear winners picked: text model 66.6% on 6,498 "
               "tests (trained on 1,996) and 73.5% on 1,403 holdout tests (trained on 11,590); with embeddings "
               "71.1% and 77.0%. Simple rules: older headline 58-59%, longer headline 54-55%. When it says 70%, "
               "it is right about 70% of the time. Limits: news headlines from 2013-2015; same image assumed; "
               "use it to choose what to test, not to skip the test.")


with tab_pick:
    show_pick()


# ------------------------------------------------------------------ smart traffic (bandit)
@st.cache_data(show_spinner=False)
def split(headlines, impressions, clicks, start):
    return allocate(headlines, impressions, clicks, start)


with tab_smart:
    st.caption("While the test runs, send more visitors to the headlines that look better (a bandit, the simplest "
               "kind of reinforcement learning). Type your counts so far; use 0 before launch.")
    counts = st.data_editor(
        pd.DataFrame(dict(headline=["Why We Need More Women In Science",
                                    "9 Women Scientists Who Changed The World And You've Never Heard Of Them",
                                    "She Won A Nobel Prize. Her Husband Got The Credit."],
                          impressions=[1000, 1000, 1000], clicks=[9, 16, 14])),
        num_rows="dynamic", hide_index=True, key="counts")
    start = st.radio("Starting belief", ["Text picker", "Embedding picker (more accurate)", "None (all equal)"],
                     horizontal=True)
    kind = {"Text picker": "text", "None (all equal)": "cold"}.get(start, "embeddings")
    try:
        ok = counts.dropna(how="all")
        T = split(ok.headline.fillna("").tolist(), ok.impressions.tolist(), ok.clicks.tolist(), kind)
    except ImportError:
        st.error("The embedding picker needs fastembed: pip install 'effectcast[embeddings]'")
    except (ValueError, TypeError) as err:
        st.error(str(err))
    else:
        T = T.sort_values("next_share", ascending=False)
        st.metric("Send most of the next visitors to", T.headline.iloc[0], f"{100 * T.next_share.iloc[0]:.0f}% of visitors",
                  delta_color="off")
        fig = go.Figure(go.Bar(x=100 * T.next_share, y=T.headline, orientation="h", marker_color=BLUE,
                               text=[f"{100 * v:.0f}%" for v in T.next_share], textposition="auto"))
        fig.update_layout(height=90 + 50 * len(T), margin=dict(t=10, l=10),
                          xaxis_title="share of the next visitors (= chance it is the best headline, %)",
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig)
        st.dataframe(pd.DataFrame({"headline": T.headline, "views": T.impressions, "clicks": T.clicks,
                                   "likely click rate": [f"{100 * v:.2f}%" for v in T.expected_rate],
                                   "80% range": [f"{100 * a:.2f}% to {100 * b:.2f}%" for a, b in zip(T.rate_lo, T.rate_hi)]}),
                     hide_index=True)
    st.caption("Simulated on 2,062 real Upworthy holdout tests, rules frozen first: 16.1% more clicks during the test "
               "than an equal split, and the right headline kept slightly more often (70% vs 68%). A plain bandit "
               "without the picker: 13.9%. If the picker were useless, the head start would cost about 2 points. "
               "Limits: simulated from real tests, news headlines from 2013 to 2015, click rates near 1%.")
