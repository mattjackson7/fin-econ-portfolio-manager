"""Shock watcher: is anything due that the manager would react to? Run after updating data.

    python3 report/watch.py

Checks, on the latest data:
  market    U.S. stocks (SPY): fall from their 1-year high and over the last month
  rates     the Fed project's public rule: today's rule rate, how far it moved last quarter, and the
            gap to the actual fed funds rate
  clients   each example client's demo account (models/account.py), with the manager's own triggers:
            a quarterly review, a 10% fall since the last review (shock), 5% drift from target, and a
            macro review if the rule rate has moved 0.5 points since the last review
  data      how old each dataset is
Writes report/results/watch.md (for people) and watch.json (for the weekly GitHub Action, which
opens an issue when `alerts` is not empty). Nothing here trades or changes any portfolio.
"""
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from models import account as acc  # noqa: E402
from models import policy_rule  # noqa: E402
from models.clients import EXAMPLE_INDIVIDUALS, EXAMPLE_INSTITUTIONS  # noqa: E402
from models.estimation import daily_returns  # noqa: E402
from models.macro import load_macro  # noqa: E402
from models.portfolio import make_client_strategy  # noqa: E402
from models.spec import profile_to_spec  # noqa: E402
from models.universe import PRICES_FILE, load_universe  # noqa: E402

OUT = ROOT / "report" / "results"
MARKET_FALL = 0.10  # alert when U.S. stocks are this far below their 1-year high
RULE_MOVE = 0.5  # alert when the rule rate moved this much in the latest quarter (points)
STALE_DAYS = {"prices": 7, "macro": 140}  # alert when a dataset is older than this


def market(prices: pd.DataFrame) -> dict:
    spy = prices["SPY"].dropna()
    year = spy.loc[spy.index[-1] - pd.DateOffset(years=1):]
    return {"as_of": str(spy.index[-1].date()), "fall_from_1y_high": round(float(spy.iloc[-1] / year.max() - 1), 4),
            "return_1m": round(float(spy.iloc[-1] / spy.loc[:spy.index[-1] - pd.DateOffset(months=1)].iloc[-1] - 1), 4)}


def rates(macro: pd.DataFrame) -> dict:
    q = policy_rule.quarterly_rule(macro)
    now, before = q.iloc[-1], q.iloc[-2]
    return {"quarter": str(q.index[-1].date()), "rule_rate": round(float(now["rule"]), 2),
            "actual_rate": round(float(now["policy_rate"]), 2),
            "gap_rule_minus_actual": round(float(now["rule"] - now["policy_rate"]), 2),
            "rule_move_last_quarter": round(float(now["rule"] - before["rule"]), 2)}


def clients(returns: pd.DataFrame, universe: pd.DataFrame, macro: pd.DataFrame) -> list:
    signal = policy_rule.signal(returns.index, macro)
    out = []
    for p in EXAMPLE_INDIVIDUALS + EXAMPLE_INSTITUTIONS:
        a = acc.simulate_account(returns, make_client_strategy(universe, profile_to_spec(p)), 100_000)
        due = acc.review_due(a)
        moved = float(signal.iloc[-1] - signal.loc[a.last_review])
        if due is None and abs(moved) >= RULE_MOVE:
            due = "macro review"
        out.append({"client": p.name, "due": acc.REASON_TEXT.get(due, due),
                    "fall_since_last_review": round(float(a.values.iloc[-1] / a.value_at_last_review - 1), 4),
                    "last_review": str(a.last_review.date()),
                    "rule_move_since_last_review": round(moved, 2),
                    "trading_days_to_next_quarterly_review": acc.MANAGER["rebalance_every"] - 1 - a.trading_days_since_review})
    return out


def main() -> None:
    universe = load_universe()
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
    macro = load_macro()
    returns = daily_returns(prices)
    today = pd.Timestamp(date.today())
    report = {"run_on": str(today.date()), "market": market(prices), "rates": rates(macro),
              "clients": clients(returns, universe, macro),
              "data_age_days": {"prices": int((today - prices.index[-1]).days),
                                "macro": int((today - macro.index[-1]).days)}}

    alerts = []
    m, r = report["market"], report["rates"]
    if m["fall_from_1y_high"] <= -MARKET_FALL:
        alerts.append(f"U.S. stocks are {-m['fall_from_1y_high']:.0%} below their 1-year high.")
    if abs(r["rule_move_last_quarter"]) >= RULE_MOVE:
        alerts.append(f"The public rule rate moved {r['rule_move_last_quarter']:+.2f} points last quarter "
                      f"(now {r['rule_rate']:.2f}% vs actual {r['actual_rate']:.2f}%).")
    for c in report["clients"]:
        if c["due"] in ("shock review", "macro review", "drift above 5%"):
            alerts.append(f"{c['client']}: {c['due']} due (change since last review {c['fall_since_last_review']:.1%}, "
                          f"rule rate moved {c['rule_move_since_last_review']:+.2f} points).")
    for name, days in report["data_age_days"].items():
        if days > STALE_DAYS[name]:
            alerts.append(f"{name} data are {days} days old: run python3 data/update_all.py.")
    report["alerts"] = alerts

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "watch.json").write_text(json.dumps(report, indent=2))
    lines = [f"# Shock watcher, {report['run_on']}", "",
             "**Alerts:** " + ("none." if not alerts else ""), *[f"- {a}" for a in alerts], "",
             f"**Market** (to {m['as_of']}): U.S. stocks {m['fall_from_1y_high']:.1%} from their 1-year high, "
             f"{m['return_1m']:+.1%} over the last month.", "",
             f"**Rates** ({r['quarter']}): public rule {r['rule_rate']:.2f}%, actual {r['actual_rate']:.2f}% "
             f"(gap {r['gap_rule_minus_actual']:+.2f}); the rule moved {r['rule_move_last_quarter']:+.2f} points last quarter.", "",
             "| Client | Due now | Change since last review | Last review | Rule move since | Days to next quarterly review |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {c['client']} | {c['due'] or 'nothing'} | {c['fall_since_last_review']:.1%} | {c['last_review']} | "
              f"{c['rule_move_since_last_review']:+.2f} | {c['trading_days_to_next_quarterly_review']} |" for c in report["clients"]]
    lines += ["", f"Data age: prices {report['data_age_days']['prices']} days, macro {report['data_age_days']['macro']} days."]
    (OUT / "watch.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
