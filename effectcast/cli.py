"""
Command-line tool.

    effectcast compare "Old headline" "New headline"            # which headline will win?
    effectcast compare "Old headline" "New headline" --embeddings   # more accurate (needs fastembed)
    effectcast plan --days 30 --users 200000 --baseline-rate 0.05 --target 0.01   # plan before launch
    effectcast allocate counts.csv                               # bandit: how to split the next visitors
    effectcast forecast my_test.csv --planned-days 30            # forecast a test
    effectcast forecast my_test.csv --planned-days 30 --json     # same, as JSON
    effectcast example example_test.csv                          # write a made-up example CSV
"""

import argparse
import json
import sys
import warnings


def main(argv=None):
    parser = argparse.ArgumentParser(prog="effectcast",
                                     description="Plan an A/B test before launch, and forecast where its effect will land.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compare", help="chance that headline B gets more clicks than headline A (no LLM)")
    p.add_argument("headline_a", help="current headline (A)")
    p.add_argument("headline_b", help="new headline (B)")
    p.add_argument("--embeddings", action="store_true",
                   help="also use meaning (embeddings): more accurate, downloads a 70 MB model once")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")

    p = sub.add_parser("plan", help="plan a test before launch (synthetic population from past tests)")
    p.add_argument("--days", type=float, required=True, help="planned length of the test in days")
    p.add_argument("--users", type=float, required=True, help="planned total users (both groups)")
    p.add_argument("--baseline-rate", type=float, required=True,
                   help="share of users who buy during a test like this, e.g. 0.05 for 5%%")
    p.add_argument("--target", type=float, default=None,
                   help="smallest relative effect you care about, e.g. 0.01 for 1%%")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")

    b = sub.add_parser("allocate", help="bandit: how to split the next visitors between headlines")
    b.add_argument("csv", help="CSV with headline, impressions, clicks (one row per headline; 0 before launch)")
    b.add_argument("--embeddings", action="store_true", help="start from the more accurate picker (needs fastembed)")
    b.add_argument("--cold", action="store_true", help="ignore the headline picker (all headlines start equal)")
    b.add_argument("--json", action="store_true", help="print JSON instead of text")

    f = sub.add_parser("forecast", help="forecast a test from the data seen so far")
    f.add_argument("csv", help="CSV with time_since_start, count_c, mean_c, count_t, mean_t "
                               "(optional variance_c, variance_t); cumulative, yes/no metric")
    f.add_argument("--planned-days", type=float, required=True, help="planned length of the test in days")
    f.add_argument("--planned-users", type=float, default=None,
                   help="planned total users at the end (both groups); projected if not given")
    f.add_argument("--json", action="store_true", help="print JSON instead of text")

    e = sub.add_parser("example", help="write a made-up example test to a CSV")
    e.add_argument("out", help="output CSV path")
    e.add_argument("--days-seen", type=float, default=15)

    args = parser.parse_args(argv)
    if args.command == "example":
        from .example import example_test
        example_test(days_seen=args.days_seen).to_csv(args.out, index=False)
        print(f"Wrote {args.out}. Try: effectcast forecast {args.out} --planned-days 60")
        return 0

    if args.command == "compare":
        from .picker import compare_headlines
        if not args.headline_a.strip() or not args.headline_b.strip():
            print("Error: both headlines must have text.", file=sys.stderr)
            return 2
        try:
            prob, push, meta = compare_headlines(args.headline_a, args.headline_b, args.embeddings)
        except ImportError:
            print("Error: --embeddings needs fastembed: pip install 'effectcast[embeddings]'", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(dict(prob_b_wins=prob, embeddings=args.embeddings,
                                  top_reasons={k: float(v) for k, v in push.head(5).items()})))
        else:
            pick = "B" if prob >= 0.5 else "A"
            print(f"Chance B gets more clicks than A: {100 * prob:.0f}%  ->  pick {pick} "
                  f"({100 * max(prob, 1 - prob):.0f}% confident)")
            for k, v in push.head(5).items():
                print(f"  {k:22s} {'helps B' if v > 0 else 'helps A'} ({v:+.2f})")
            print(f"Note: learned from {meta['tests']:,} Upworthy headline tests (2013-2015); picked the clear "
                  f"winner in {100 * meta['holdout_clear_accuracy']:.0f}% of new tests. Test it for real before "
                  "you trust it.")
        return 0

    if args.command == "allocate":
        import pandas as pd
        from .bandit import allocate
        start = "cold" if args.cold else "embeddings" if args.embeddings else "text"
        try:
            d = pd.read_csv(args.csv)
            missing = {"headline", "impressions", "clicks"} - set(d.columns)
            if missing:
                raise ValueError(f"The CSV is missing columns: {', '.join(sorted(missing))}")
            T = allocate(d.headline.fillna(""), d.impressions, d.clicks, start)
        except ImportError:
            print("Error: --embeddings needs fastembed: pip install 'effectcast[embeddings]'", file=sys.stderr)
            return 2
        except (ValueError, OSError) as err:
            print(f"Error: {err}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(dict(start=start, headlines=json.loads(T.to_json(orient="records"))), indent=2))
        else:
            print("Send the next visitors like this:")
            for r in T.sort_values("next_share", ascending=False).itertuples():
                print(f"  {100 * r.next_share:4.0f}%  {r.headline}\n         click rate about {100 * r.expected_rate:.2f}% "
                      f"(80% range {100 * r.rate_lo:.2f} to {100 * r.rate_hi:.2f}), "
                      f"{r.clicks:,} clicks in {r.impressions:,} views")
            print("The share is also the chance that the headline is the best one. Update the counts and run "
                  "again as new visitors arrive.")
        return 0

    if args.command == "plan":
        from .prelaunch import plan_test
        try:
            plan = plan_test(args.days, args.users, args.baseline_rate, args.target)
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 2
        print(json.dumps(plan.to_dict(), indent=2) if args.json else plan.summary())
        return 0

    from .forecast import forecast_test
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = forecast_test(args.csv, args.planned_days, args.planned_users)
        except (ValueError, FileNotFoundError) as err:
            print(f"Error: {err}", file=sys.stderr)
            return 2
    for w in caught:
        print(f"Warning: {w.message}", file=sys.stderr)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
