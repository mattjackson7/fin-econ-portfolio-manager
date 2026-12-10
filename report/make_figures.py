"""Make every figure for the report and slides as PNG files in report/figures/.

Run from the repo root after the results are regenerated (data/update_all.py --robustness):
    python3 report/make_figures.py
Also writes report/figures/README.md: each figure, what it shows, and its takeaway with the numbers.

Charts follow one style: a fixed colour order (the "manager" in blue, benchmarks in grey), thin
lines, light grids, a legend whenever there are several series, and the data source under each.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import textwrap  # noqa: E402

import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from models import policy_rule  # noqa: E402
from models.clients import EXAMPLE_INDIVIDUALS, EXAMPLE_INSTITUTIONS  # noqa: E402
from models.estimation import daily_returns  # noqa: E402
from models.frontier import efficient_frontier, estimates, fund_points, risk_return  # noqa: E402
from models.portfolio import build_portfolio  # noqa: E402
from models.rates import fallback_risk_free  # noqa: E402
from models.spec import profile_to_spec  # noqa: E402
from models.universe import PRICES_FILE, load_universe  # noqa: E402

RESULTS = ROOT / "report" / "results"
OUT = ROOT / "report" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
GREY, GREY_LIGHT = "#8a8a8a", "#c8c8c8"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
CLIENTS = [p.name for p in EXAMPLE_INDIVIDUALS + EXAMPLE_INSTITUTIONS]
MANAGER = " (shock-aware)"  # the manager's own setting
PCT = FuncFormatter(lambda v, _: f"{v:.0%}" if abs(v * 100 - round(v * 100)) < 1e-6 else f"{v:.1%}")
NOTES = []  # (file, title, what it shows, takeaway) for the README

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
    "axes.axisbelow": True,  # grid lines behind the bars
})


def finish(fig, ax, name, title, subtitle, source, what, takeaway):
    """Titles the figure, adds the source line, saves it, and records it for the README."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", y=0.995)
    fig.text(0.01, 0.935, subtitle, ha="left", va="top", color=INK_2, fontsize=10.5)
    fig.text(0.01, 0.01, source, ha="left", va="bottom", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.915))
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    NOTES.append((name, title, what, takeaway))
    print("saved", name)


def results(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name, **kw)


# ---------------------------------------------------------------- figures
def growth():
    g = results("growth_of_1_dollar.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, c in enumerate(CLIENTS):
        ax.plot(g.index, g[c + MANAGER], color=SERIES[i], lw=1.8, label=c)
    ax.plot(g.index, g["Benchmark: 60/40"], color=GREY, lw=1.8, ls="--", label="60/40 benchmark")
    ax.set_yscale("log")
    ticks = [t for t in (0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12) if g.min().min() * 0.9 <= t <= g.max().max() * 1.1]
    ax.set_yticks(ticks, [f"${t:g}" for t in ticks])
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_ylabel("Value of $1 invested in January 2007 (log scale)")
    ax.legend(loc="upper left", ncols=2)
    end = {c: g[c + MANAGER].iloc[-1] for c in CLIENTS}
    best, worst = max(end, key=end.get), min(end, key=end.get)
    finish(fig, ax, "01_growth_of_1_dollar.png", "Growth of $1 since 2007",
           "The manager's portfolio for each example client (shock-aware rebalancing), against 60/40",
           "Walk-forward backtest on daily ETF prices, net of 5 bp trading costs. Source: report/results/growth_of_1_dollar.csv",
           "Value over time of $1 invested in 2007 for each example client and the 60/40 benchmark.",
           f"$1 became ${end[best]:.2f} for the {best.lower()} and ${end[worst]:.2f} for the {worst.lower()}, against "
           f"${g['Benchmark: 60/40'].iloc[-1]:.2f} for 60/40: riskier clients grew more and fell further.")


def risk_return_map():
    s = results("summary_from_2007.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for c in CLIENTS:
        r = s.loc[c + MANAGER]
        ax.scatter(r["Annual volatility"], r["Annual return"], s=70, color=SERIES[0], zorder=3, edgecolor="white", lw=1.5)
        ax.annotate(c, (r["Annual volatility"], r["Annual return"]), xytext=(7, 4), textcoords="offset points", fontsize=9)
    for b in [i for i in s.index if i.startswith("Benchmark")]:
        r = s.loc[b]
        ax.scatter(r["Annual volatility"], r["Annual return"], s=70, color=GREY, marker="s", zorder=3, edgecolor="white", lw=1.5)
        ax.annotate(b.replace("Benchmark: ", ""), (r["Annual volatility"], r["Annual return"]), xytext=(7, -10),
                    textcoords="offset points", fontsize=9, color=INK_2)
    ax.scatter([], [], color=SERIES[0], s=60, label="Example clients (the manager)")
    ax.scatter([], [], color=GREY, marker="s", s=60, label="Benchmarks")
    ax.legend(loc="lower right")
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Annual return")
    mk = s.loc["Benchmark: Markowitz"]
    finish(fig, ax, "02_risk_and_return.png", "Risk and return, 2007 to now",
           "Each client sits where their risk tolerance puts them; plain Markowitz takes risk without the return",
           "Walk-forward backtests, net of costs. Source: report/results/summary_from_2007.csv",
           "Annual return against annual volatility for every example client and the four benchmarks.",
           f"Clients line up from cautious to bold as intended. Textbook Markowitz returned {mk['Annual return']:.1%} a year "
           f"with {mk['Annual volatility']:.1%} volatility and {mk['Turnover per year']:.0%} turnover a year.")


def crises():
    c = results("crises.csv")
    names = [n + MANAGER for n in CLIENTS] + ["Benchmark: 60/40"]
    crisis_names = list(dict.fromkeys(c["Crisis"]))
    fig, axes = plt.subplots(1, len(crisis_names), figsize=(12, 5), sharey=True)
    for ax, crisis in zip(axes, crisis_names):
        d = c[(c["Crisis"] == crisis) & c["Strategy"].isin(names)].set_index("Strategy").reindex(names)
        y = np.arange(len(names))
        colors = [SERIES[0]] * len(CLIENTS) + [GREY]
        ax.barh(y, d["Crisis return"], color=colors, height=0.62, edgecolor="white", linewidth=2)
        for yi, v in zip(y, d["Crisis return"]):
            ax.text(v - 0.01, yi, f"{v:.0%}".replace("-", "−"), va="center", ha="right", fontsize=8.5, color=INK)
        ax.set_title(crisis.replace(" and rate rises", ""), fontsize=11)
        ax.xaxis.set_major_formatter(PCT)
        ax.set_xlim(min(d["Crisis return"].min() * 1.35, -0.05), 0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(names)), [n.replace(MANAGER, "").replace("Benchmark: ", "") for n in names])
    axes[0].invert_yaxis()
    d08 = c[(c["Crisis"] == crisis_names[0])].set_index("Strategy")
    finish(fig, axes[0], "03_crisis_losses.png", "Losses through three market crises",
           "Market peak to trough; the manager's clients (blue) against 60/40 (grey)",
           "Actual backtested returns over each crisis. Source: report/results/crises.csv",
           "Each client's and 60/40's return from the stock market's peak to its trough in 2008, 2020 and 2022.",
           f"In 2008 the near-retiree lost {-d08.loc['Near-retiree' + MANAGER, 'Crisis return']:.0%} and the young professional "
           f"{-d08.loc['Young professional' + MANAGER, 'Crisis return']:.0%}, against {-d08.loc['Benchmark: 60/40', 'Crisis return']:.0%} "
           "for 60/40: losses match each client's risk level.")


def allocations(universe, window):
    rows = {}
    for p in EXAMPLE_INDIVIDUALS + EXAMPLE_INSTITUTIONS:
        w = build_portfolio(window, universe, profile_to_spec(p)).weights
        rows[p.name] = w.groupby(universe.loc[w.index, "bucket"]).sum()
    mix = pd.DataFrame(rows).T.fillna(0.0)
    order = [b for b in ("equity", "bonds", "real_assets", "crypto") if b in mix.columns]
    labels = {"equity": "Stocks", "bonds": "Bonds", "real_assets": "Real assets", "crypto": "Crypto"}
    fig, ax = plt.subplots(figsize=(10, 4.6))
    left = np.zeros(len(mix))
    for i, b in enumerate(order):
        ax.barh(mix.index, mix[b], left=left, color=SERIES[i], height=0.6, edgecolor="white", linewidth=2, label=labels[b])
        for yi, (l, v) in enumerate(zip(left, mix[b])):
            if v >= 0.07:
                ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += mix[b].values
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=len(order))
    finish(fig, ax, "04_allocations.png", "What each client holds today",
           "The manager's portfolio by asset class for each example client",
           f"Built from the last two years of daily returns to {window.index[-1].date()}. Source: models/portfolio.py",
           "Each example client's current portfolio split into stocks, bonds, real assets and crypto.",
           "From mostly bonds for the pension and near-retiree to mostly stocks for the young professional; "
           + ", ".join(f"{n}: {mix.loc[n, 'equity']:.0%} stocks" for n in mix.index) + ".")


def frontier(universe, window):
    p = EXAMPLE_INDIVIDUALS[0]
    spec = profile_to_spec(p)
    rf = fallback_risk_free().rate
    est = estimates(window, universe, spec, rf)
    f = efficient_frontier(est, spec)
    w = build_portfolio(window, universe, spec).weights
    rr = risk_return(w, est)
    funds = fund_points(est)
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.scatter(funds["volatility"], funds["expected_return"], s=18, color=GREY_LIGHT, zorder=2, label="Individual funds")
    ax.plot(f["volatility"], f["expected_return"], color=SERIES[0], lw=2.2, zorder=3, label="Efficient frontier (within the client's limits)")
    best = ((f["expected_return"] - rf) / f["volatility"]).idxmax()
    ax.plot([0, f["volatility"].max()], [rf, rf + (f.loc[best, "expected_return"] - rf) / f.loc[best, "volatility"] * f["volatility"].max()],
            color=GREY, lw=1.2, ls="--", label=f"Capital market line from cash ({rf:.1%})")
    ax.scatter([rr["volatility"]], [rr["expected_return"]], s=110, color="white", edgecolor=SERIES[1], lw=2.5, zorder=4,
               label="The client's portfolio")
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlim(0, min(funds["volatility"].quantile(0.95) * 1.1, 0.6))
    ax.set_xlabel("Volatility (expected, yearly)")
    ax.set_ylabel("Expected return (yearly)")
    ax.legend(loc="upper left")
    finish(fig, ax, "05_efficient_frontier.png", f"Efficient frontier: {p.name.lower()}",
           "Every point is the best portfolio for one level of risk, under the client's own limits",
           "Equilibrium expected returns plus the cash rate; Ledoit-Wolf covariance from two years of daily returns. Source: models/frontier.py",
           "The young professional's efficient frontier, the individual funds, the capital market line and where their portfolio sits.",
           f"The portfolio expects {rr['expected_return']:.1%} a year with {rr['volatility']:.1%} volatility, on the frontier. "
           "With equilibrium returns every efficient mix has a similar Sharpe ratio: clients differ in how much risk, not how efficiently.")


def rebalancing():
    r = results("rebalancing_settings.csv")
    settings = list(dict.fromkeys(r["Rebalancing"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    y = np.arange(len(CLIENTS))
    h = 0.8 / len(settings)
    for ax, col, fmt in ((axes[0], "Turnover per year", PCT), (axes[1], "Annual return", PCT)):
        for i, s in enumerate(settings):
            d = r[r["Rebalancing"] == s].set_index("Client").reindex(CLIENTS)
            ax.barh(y + (i - (len(settings) - 1) / 2) * h, d[col], height=h, color=SERIES[i], edgecolor="white",
                    linewidth=2, label=s)
        ax.set_yticks(y, CLIENTS)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(fmt)
        ax.set_title(col, fontsize=11)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.08), ncols=len(settings))
    avg = r.groupby("Rebalancing")[["Turnover per year", "Annual return", "Trades per year"]].mean()
    finish(fig, axes[0], "06_rebalancing_settings.png", "Three ways to rebalance",
           "Monthly, shock-aware (quarterly + after a 10% fall + 5% drift), and shock-aware plus macro reviews",
           "Walk-forward backtests 2007 to now, net of costs. Source: report/results/rebalancing_settings.csv",
           "Turnover and annual return of each example client under three rebalancing settings.",
           "Average over the clients: " + "; ".join(f"{k.lower()} {v['Trades per year']:.1f} trades and {v['Turnover per year']:.0%} turnover "
                                                    f"a year for {v['Annual return']:.1%} a year" for k, v in avg.iterrows()) + ".")


def robustness():
    runs = results("robustness_runs.csv")
    avg = runs.groupby("Variant", sort=False)[["Sharpe ratio", "Turnover per year", "Annual return"]].mean()
    full = avg.loc["Full design"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True)
    y = np.arange(len(avg))
    colors = [SERIES[1] if v == "Full design" else SERIES[0] for v in avg.index]
    for ax, col, fmt in ((axes[0], "Sharpe ratio", FuncFormatter(lambda v, _: f"{v:.2f}")), (axes[1], "Turnover per year", PCT)):
        ax.barh(y, avg[col], color=colors, height=0.65, edgecolor="white", linewidth=2)
        ax.axvline(full[col], color=SERIES[1], lw=1, ls=":")
        ax.xaxis.set_major_formatter(fmt)
        ax.set_title(col + " (average of the five clients)", fontsize=11)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, avg.index)
    axes[0].invert_yaxis()
    hist = avg.loc[[v for v in avg.index if v.startswith("Historical")][0]]
    finish(fig, axes[0], "07_robustness.png", "Does each design choice matter?",
           "Each bar changes one thing from the full design (orange); the dotted line marks the full design",
           "Every example client from 2008 with shock-aware rebalancing. Source: report/results/robustness_runs.csv",
           "Average Sharpe ratio and turnover when one design choice is switched off or one policy number is moved.",
           f"Equilibrium returns matter most: with historical averages the Sharpe ratio falls from {full['Sharpe ratio']:.2f} to "
           f"{hist['Sharpe ratio']:.2f} and turnover rises from {full['Turnover per year']:.0%} to {hist['Turnover per year']:.0%} a year. "
           "The reference portfolio is the one policy number that shifts results; the others barely move them.")


def bond_sensitivity(universe):
    s = results("fed_sensitivities.csv", index_col=0)
    bonds = [t for t in s.index if t in universe.index and universe.loc[t, "bucket"] == "bonds"]
    d = s.loc[bonds, ["yield_10y (% per point)", "r_squared"]].dropna().sort_values("yield_10y (% per point)")
    d = d[d["r_squared"] >= 0.3]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.barh(d.index, d["yield_10y (% per point)"] / 100, color=SERIES[0], height=0.6, edgecolor="white", linewidth=2)
    for yi, v in enumerate(d["yield_10y (% per point)"] / 100):
        ax.text(v - 0.003, yi, f"{v:.1%}".replace("-", "−"), va="center", ha="right", fontsize=8.5)
    ax.set_xlim(d["yield_10y (% per point)"].min() / 100 * 1.2, 0)
    ax.xaxis.set_major_formatter(PCT)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Estimated return when the 10-year Treasury yield rises 1 point")
    finish(fig, ax, "08_bond_rate_sensitivity.png", "How bond funds react to interest rates",
           "Estimated from quarterly returns since 1990; the losses match each fund's duration",
           "Regression of quarterly fund returns on FRED rate, inflation and unemployment changes (bond funds with R² ≥ 0.3). Source: models/macro.py",
           "Each bond fund's estimated return for a 1-point rise in the 10-year Treasury yield.",
           f"Long Treasuries (TLT) lose about {-s.loc['TLT', 'yield_10y (% per point)']:.0f}% per point and 7-10 year Treasuries "
           f"(IEF) about {-s.loc['IEF', 'yield_10y (% per point)']:.0f}%, close to their durations: the link to the Fed project rests on this.")


def fed_scenarios():
    f = results("fed_scenarios.csv")
    t = f.pivot(index="Scenario", columns="Client", values="Portfolio").reindex(columns=CLIENTS)
    t = t.reindex(list(dict.fromkeys(f["Scenario"])))
    lim = max(abs(t.values).max(), 0.01)
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    fig, ax = plt.subplots(figsize=(11.5, 0.7 * len(t) + 2.4))
    ax.imshow(t.values, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(t.values):
        ax.text(j, i, f"{v:+.1%}".replace("-", "−"), ha="center", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(t.columns)), [textwrap.fill(c, 14) for c in t.columns], rotation=0, fontsize=9)
    ax.set_yticks(range(len(t)), [textwrap.fill(s, 48) for s in t.index], fontsize=9)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    finish(fig, ax, "09_fed_scenarios.png", "Federal Reserve scenarios and each client",
           "Immediate effect on today's portfolios; the 'Public rule' rows let the Fed project's rule set the rate",
           "Fund sensitivities to rates (regression), stocks via Bernanke-Kuttner (2005). Not forecasts. Source: report/results/fed_scenarios.csv",
           "The estimated immediate effect of each Fed or macro scenario on each example client's portfolio (red = loss).",
           "Rate hikes hurt every client, most for stock-heavy ones; under the public rule, an inflation surprise brings a "
           "1.90-point rate rise and real losses, while stagflation's two forces partly cancel.")


def public_rule():
    q = policy_rule.quarterly_rule()
    q = q.loc["2000":]
    path = policy_rule.path(quarters=20)
    future = pd.date_range(q.index[-1], periods=len(path), freq="QE")
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.plot(q.index, q["policy_rate"], color=GREY, lw=2, label="Actual fed funds rate")
    ax.plot(q.index, q["rule"], color=SERIES[0], lw=2, label="Fed project's public rule")
    ax.plot(future, path["rate"].values, color=SERIES[0], lw=2, ls="--", label="Rule's expected path (no new shocks)")
    ax.axhline(policy_rule.long_run_rate(), color=SERIES[0], lw=0.8, ls=":")
    ax.set_ylabel("Policy rate (%)")
    ax.legend(loc="upper left")
    now = policy_rule.current()
    finish(fig, ax, "10_public_rule.png", "The Fed project's rule against the actual Fed",
           "If the rule were public, anyone could compute the rate from inflation and unemployment data",
           "Rule: r* + inflation + 0.90 x (inflation − 2) − 2.33 x unemployment gap, floored at 0; FRED data. Source: models/policy_rule.py",
           "The rule's rate each quarter since 2000 against the actual fed funds rate, and the rule's expected path from today.",
           f"Today the rule says {now.rate:.2f}% against the actual {now.actual:.2f}%; with no new shocks it falls to about "
           f"{policy_rule.long_run_rate():.1f}% (r* + 2). In 2021-22 it would have raised rates far earlier.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    universe = load_universe()
    window = daily_returns(pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)).iloc[-504:]
    for make in (growth, risk_return_map, crises, lambda: allocations(universe, window), lambda: frontier(universe, window),
                 rebalancing, robustness, lambda: bond_sensitivity(universe), fed_scenarios, public_rule):
        try:
            make()
        except FileNotFoundError as e:
            print(f"skipped a figure: {e.filename} is missing (regenerate the results first)")
    lines = ["# Figures", "", "Made by `report/make_figures.py` from the files in `report/results/`. Rerun it after "
             "regenerating results. 200 dpi PNGs, white background, ready for slides and the report.", ""]
    for name, title, what, takeaway in NOTES:
        lines += [f"## {title}", "", f"File: `{name}`", "", f"**Shows:** {what}", "", f"**Takeaway:** {takeaway}", ""]
    (OUT / "README.md").write_text("\n".join(lines))
    print(f"Wrote {len(NOTES)} figures and {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
