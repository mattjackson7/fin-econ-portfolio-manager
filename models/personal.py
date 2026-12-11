"""Optional personal details that tailor a client's plan: account type, dependents, assets held
outside the account, withdrawals in the next three years, a stated capacity for loss, and whether
dividends are reinvested.

Every one of them is optional. Each function here returns the neutral value (no change, empty
notes) when its input is missing, so a client who skips them all gets exactly the portfolio they
would have had without this module. models/spec.py applies the portfolio rules; models/intake.py
collects the answers.

Two kinds of content:
  * Contribution limits (facts, not choices): update LIMITS and TFSA_ANNUAL each November, when the
    IRS and the CRA announce the next year's figures.
  * Portfolio adjustments (the team's judgment calls): the POLICY constants below. They are kept
    small on purpose: the extras tilt the mix, they never replace the client's own answers.
"""
from __future__ import annotations

from datetime import date

# ---- Accounts and their contribution limits (facts; update yearly) ----
ACCOUNT_TYPES = {
    "taxable": "taxable (non-registered) account",
    "rrsp": "RRSP",
    "tfsa": "TFSA",
    "401k": "401(k)",
    "roth_ira": "Roth IRA",
    "traditional_ira": "traditional IRA",
}
CANADIAN = ("rrsp", "tfsa")

# Sources: IRS IR-2025 (2026 limits) and IR-2026-136 / Notice 2026-66 (2027 limits); CRA "MP, DB,
# RRSP, DPSP, ALDA, TFSA limits, YMPE and the YAMPE" page. Amounts in each account's own currency.
LIMITS = {
    2026: {"rrsp": 33_810, "401k": 24_500, "401k_catch_up": 8_000, "401k_catch_up_60_63": 11_250,
           "ira": 7_500, "ira_catch_up": 1_100,
           "roth_phase_out": {"single": (153_000, 168_000), "married filing jointly": (242_000, 252_000)}},
    2027: {"rrsp": 35_390, "401k": 25_500, "401k_catch_up": 8_500, "401k_catch_up_60_63": 11_750,
           "ira": 7_500, "ira_catch_up": 1_100,
           "roth_phase_out": {"single": (158_000, 173_000), "married filing jointly": (250_000, 260_000)}},
}
# New TFSA room added each year since the TFSA began (room accumulates from the year you turn 18).
TFSA_ANNUAL = {**{y: 5_000 for y in range(2009, 2013)}, 2013: 5_500, 2014: 5_500, 2015: 10_000,
               **{y: 5_500 for y in range(2016, 2019)}, **{y: 6_000 for y in range(2019, 2023)},
               2023: 6_500, 2024: 7_000, 2025: 7_000, 2026: 7_000, 2027: 7_500}
RRSP_INCOME_SHARE = 0.18  # new RRSP room is 18% of last year's earned income, up to the dollar limit
RRSP_LAST_AGE = 71  # no RRSP contributions after the year you turn 71
RRSP_BUFFER = 2_000  # over-contribution allowed without penalty


# ---- POLICY: how the optional answers shift the portfolio. Change them here, nowhere else. ----
# Dependents: each person relying on you lowers the risk you can afford (risk capacity, 1-10) by
# this many points, counting at most MAX_DEPENDENTS_COUNTED people.
DEPENDENT_CAPACITY_STEP = 0.25
MAX_DEPENDENTS_COUNTED = 3
DEFAULT_SUPPORT_YEARS = 10  # if they give a yearly cost for dependents but not for how long

# Stated capacity for loss: the highest 1-10 tolerance each level allows (None = no extra limit).
# The risk used is the lower of willingness (the risk answers) and capacity, as in a KYC risk profile.
RISK_CAPACITY_CAP = {"low": 3.5, "medium": 6.5, "high": None}

# Money paid out of the account in the next 36 months (must-have goals due then, support for dependents and
# withdrawals the client mentions) is kept in bonds, so paying it never forces selling stocks in a crash (the
# same idea as the endowment rule in spec.py). With withdrawals but no amount given, DEFAULT_SHORT_TERM_FLOOR.
SHORT_TERM_YEARS = 3
DEFAULT_SHORT_TERM_FLOOR = 0.15
MAX_SHORT_TERM_FLOOR = 0.80
MIN_SHORT_TERM_FLOOR = 0.01  # a smaller floor is ignored: any portfolio holds that much in bonds anyway
# The 36-month amount is the TOTAL the client will take out over those years (the question asks "in total"),
# so goals already due in that window (a lump sum next year, support for dependents, the first years of an
# income) are part of it, not extra: only the rest of it becomes a separate goal with this name.
SHORT_TERM_GOAL = "Withdrawals in the next 3 years"
# Money the client might need at short notice (intake.emergency_fund) is a liquidity reserve: it is held in
# bonds with the withdrawals above, so it can be sold without a loss, but it is not counted as spending,
# because it may never be used and, if it is, it pays for the same expenses as the goals.

# Tax-sheltered accounts: income inside them is already untaxed (or taxed only on withdrawal), so U.S.
# municipal bonds, whose only advantage is interest free of U.S. federal tax in exchange for a lower yield,
# just pay less there. Funds in these categories are left out for these accounts.
TAX_SHELTERED = ("rrsp", "tfsa", "401k", "roth_ira", "traditional_ira")
SHELTER_EXCLUDED_CATEGORIES = ("municipal_bonds",)

# Assets outside the account: (label, asset class it resembles, weight toward risk capacity,
# weight toward that asset class's exposure). Capacity weights are below 1 because these assets
# aren't earmarked for the goals and are often hard to sell. Debts count against capacity at half
# (they are usually repaid from income, not from the portfolio).
# A home counts at half toward real-asset exposure (you live in it).
OUTSIDE_KINDS = {
    "home_equity": ("Home (value minus mortgage)", "real_assets", 0.25, 0.5),
    "real_estate": ("Other property (net of mortgages)", "real_assets", 0.25, 1.0),
    "precious_metals": ("Gold, silver and other precious metals", "real_assets", 0.5, 1.0),
    "cash": ("Cash, savings, GICs or CDs", "bonds", 0.5, 0.0),
    "bonds": ("Bonds held elsewhere", "bonds", 0.5, 0.0),
    "stocks": ("Stocks and funds in other accounts", "equity", 0.5, 0.25),
    "business": ("A business you own, or your employer's stock", "equity", 0.25, 0.25),
    "crypto": ("Crypto held elsewhere", "crypto", 0.25, 1.0),
    "debts": ("Other debts (not your mortgage)", None, -0.5, 0.0),
}
# Outside holdings in an asset class shrink the account's cap for it in proportion:
# cap x wealth / (wealth + weighted outside holdings). Equity never loses more than this much.
MAX_EQUITY_CAP_CUT = 0.15

# Dividends and interest paid out instead of reinvested leave the account, so projections grow by
# total return minus this yield. Rough yearly yields by category (assumptions, not data).
CATEGORY_YIELD = {
    "us_equity": 0.013, "sector_equity": 0.018, "international_equity": 0.030, "emerging_equity": 0.027,
    "clean_energy": 0.015, "aggregate_bonds": 0.038, "cash_like": 0.040, "corporate_bonds": 0.045,
    "government_bonds": 0.038, "high_yield_bonds": 0.065, "inflation_linked_bonds": 0.030,
    "international_bonds": 0.035, "mortgage_bonds": 0.040, "municipal_bonds": 0.032,
    "real_estate": 0.038, "commodities": 0.030, "gold": 0.0, "crypto": 0.0,
}


# ---- Contribution limits ----
def _limits(year: int) -> tuple[int, dict]:
    """Takes a calendar year; returns (the year whose limits are used, those limits): the year itself
    if known, else the latest known year before it (or the earliest, for years before the table)."""
    known = sorted(LIMITS)
    use = max([y for y in known if y <= year], default=known[0])
    return use, LIMITS[use]


def tfsa_room_if_never_used(age: int, year: int) -> int:
    """Takes an age and a year; returns the TFSA room someone would have if they had lived in Canada
    since turning 18 and never contributed (room accumulates from the year you turn 18, or 2009)."""
    first = max(2009, year - age + 18)
    return sum(v for y, v in TFSA_ANNUAL.items() if first <= y <= year)


def _money(amount: float, account: str) -> str:
    return f"{'C$' if account in CANADIAN else '$'}{amount:,.0f}"


def contribution_check(account_type: str | None, age: int | None, contribution: float | None,
                       income: float | None = None, room: float | None = None, year: int | None = None) -> dict | None:
    """Takes the account type, age, planned yearly contribution and (optionally) earned income, the
    client's known remaining room, and the year; returns whether the contribution fits:
    {"account", "year", "limit", "contribution", "status", "message", "notes"}. status is "within",
    "over", "check" (can't be confirmed without more information, e.g. carried-forward room or tax
    filing status), "no_plan" (no yearly contribution given) or "no_limit". Returns None without
    an account type."""
    if not account_type:
        return None
    year = year or date.today().year
    used_year, lim = _limits(year)
    label = ACCOUNT_TYPES.get(account_type, account_type)
    c = float(contribution or 0)
    m = lambda x: _money(x, account_type)  # noqa: E731
    notes, limit = [], None

    if account_type == "taxable":
        return {"account": label, "year": year, "limit": None, "contribution": c, "status": "no_limit",
                "message": "A taxable (non-registered) account has no contribution limit.",
                "notes": ["Gains, dividends and interest are taxed each year in a taxable account, so tax-sheltered "
                          "accounts are usually filled first."]}

    if account_type == "tfsa":
        limit = TFSA_ANNUAL.get(year, TFSA_ANNUAL[max(TFSA_ANNUAL)])
        notes.append("TFSA over-contributions cost 1% a month on the excess. Your exact room is in CRA My Account.")
        notes.append("U.S. funds' dividends lose 15% to U.S. withholding tax in a TFSA (it can't be recovered); in "
                     "an RRSP they don't.")
        if not c:
            status, msg = "no_plan", f"No yearly contribution given; the TFSA adds {m(limit)} of new room in {year}."
        elif room is not None:
            status = "within" if c <= room else "over"
            msg = f"Your planned {m(c)} a year is {'within' if status == 'within' else 'over'} the {m(room)} of TFSA room you have."
        elif c <= limit:
            status, msg = "within", f"Your planned {m(c)} a year fits within the {m(limit)} of new TFSA room added in {year}."
        else:
            total = tfsa_room_if_never_used(age, year) if age else None
            status = "check"
            msg = (f"Your planned {m(c)} a year is more than the {m(limit)} of new TFSA room added each year, so it only "
                   "fits while you have unused room carried forward")
            msg += (f" (about {m(total)} in total if you've lived in Canada since 18 and never contributed)."
                    if total else ".")
        return {"account": label, "year": year, "limit": limit, "contribution": c, "status": status,
                "message": msg, "notes": notes}

    if account_type == "rrsp":
        limit = lim["rrsp"]
        notes.append(f"Up to {m(RRSP_BUFFER)} of over-contribution is allowed; beyond that the excess costs 1% a month. "
                     "Your exact deduction limit is on your latest Notice of Assessment.")
        notes.append("U.S. funds' dividends are exempt from U.S. withholding tax in an RRSP.")
        if age is not None and age > RRSP_LAST_AGE:
            status, msg = "over", f"RRSP contributions stop after the year you turn {RRSP_LAST_AGE}; the plan becomes a RRIF."
        elif not c:
            status, msg = "no_plan", (f"No yearly contribution given; the {used_year} RRSP limit is 18% of last year's "
                                      f"earned income, up to {m(limit)}, plus any unused room.")
        elif room is not None:
            status = "within" if c <= room else "over"
            msg = f"Your planned {m(c)} a year is {'within' if status == 'within' else 'over'} your {m(room)} of RRSP room."
        else:
            new_room = min(RRSP_INCOME_SHARE * income, limit) if income else limit
            basis = (f"the {m(new_room)} of new RRSP room you earn each year (18% of your {m(income)} income)"
                     if income and new_room < limit else f"the {used_year} RRSP dollar limit of {m(limit)}")
            if c <= new_room:
                status = "within" if income else "check"
                msg = f"Your planned {m(c)} a year is within {basis}" + (
                    "." if income else "; your own limit is 18% of last year's earned income if that's lower, "
                                       "plus any unused room.")
            else:
                status = "check"
                msg = (f"Your planned {m(c)} a year is more than {basis}, so it only fits while you have unused "
                       "room carried forward.")
        return {"account": label, "year": year, "limit": limit, "contribution": c, "status": status,
                "message": msg, "notes": notes}

    if account_type == "401k":
        limit = lim["401k"]
        if age is not None and 60 <= age <= 63:
            limit += lim["401k_catch_up_60_63"]
            notes.append(f"Includes the {m(lim['401k_catch_up_60_63'])} catch-up for ages 60-63.")
        elif age is not None and age >= 50:
            limit += lim["401k_catch_up"]
            notes.append(f"Includes the {m(lim['401k_catch_up'])} catch-up for ages 50 and over.")
        notes.append("The limit is on your own contributions: an employer match doesn't count toward it.")
    elif account_type in ("roth_ira", "traditional_ira"):
        limit = lim["ira"] + (lim["ira_catch_up"] if age is not None and age >= 50 else 0)
        notes.append("The IRA limit is shared between all your traditional and Roth IRAs.")
        if income is not None and income < limit:
            limit = income
            notes.append("IRA contributions can't exceed your earned income for the year.")
    else:
        return None

    if not c:
        return {"account": label, "year": year, "limit": limit, "contribution": c, "status": "no_plan",
                "message": f"No yearly contribution given; the {used_year} {label} limit for you is {m(limit)}.",
                "notes": notes}
    status = "within" if c <= limit else "over"
    msg = f"Your planned {m(c)} a year is {status} the {used_year} {label} limit of {m(limit)}."
    if account_type == "roth_ira" and income is not None and status == "within":
        allowed = {f: limit * min(max((hi - income) / (hi - lo), 0.0), 1.0) for f, (lo, hi) in lim["roth_phase_out"].items()}
        single, joint = allowed["single"], allowed["married filing jointly"]
        if single < limit:
            notes.append("Roth IRA contributions shrink with income: " + "; ".join(
                f"{f} {m(lo)}-{m(hi)}" for f, (lo, hi) in lim["roth_phase_out"].items()) + f" ({used_year}).")
            msg = (f"At your income a Roth IRA allows about {m(single)} a year if you file as single and {m(joint)} if "
                   f"married filing jointly, so your planned {m(c)} a year ")
            if c > joint:
                status, msg = "over", msg + "is over either limit."
            elif c > single:
                status, msg = "check", msg + "fits only if you file jointly."
            else:
                msg += "fits either way."
    if room is not None and c > room:
        status, msg = "over", f"Your planned {m(c)} a year is over the {m(room)} of room you have left."
    return {"account": label, "year": year, "limit": limit, "contribution": c, "status": status,
            "message": msg, "notes": notes}


# ---- Risk capacity ----
def dependent_capacity(capacity: float, dependents: int | None) -> float:
    """Takes the 1-10 risk capacity from the client's resources and their number of dependents;
    returns the capacity after allowing for the people who rely on them (never below 1)."""
    if not dependents:
        return capacity
    return max(capacity - DEPENDENT_CAPACITY_STEP * min(dependents, MAX_DEPENDENTS_COUNTED), 1.0)


def stated_capacity_cap(level: str | None) -> float | None:
    """Takes "low"/"medium"/"high" (or None); returns the highest 1-10 tolerance it allows, or None."""
    return RISK_CAPACITY_CAP.get(level) if level else None


# ---- Assets outside the account ----
def capacity_credit(outside: dict | None) -> float:
    """Takes {kind: dollars} of assets outside the account; returns the dollars added to the client's
    resources when judging how large a loss they could make up (debts subtract)."""
    return sum(OUTSIDE_KINDS[k][2] * float(v) for k, v in (outside or {}).items() if k in OUTSIDE_KINDS)


def outside_exposure(outside: dict | None) -> dict:
    """Takes {kind: dollars}; returns {asset class: weighted dollars held outside the account}."""
    out = {}
    for k, v in (outside or {}).items():
        if k in OUTSIDE_KINDS and OUTSIDE_KINDS[k][1] and OUTSIDE_KINDS[k][3]:
            bucket = OUTSIDE_KINDS[k][1]
            out[bucket] = out.get(bucket, 0.0) + OUTSIDE_KINDS[k][3] * float(v)
    return out


def scaled_cap(cap: float, wealth: float, held_outside: float) -> float:
    """Takes an asset class's cap, the account's wealth and the weighted amount of that class held
    outside; returns the cap shrunk in proportion (unchanged if nothing is held outside)."""
    if held_outside <= 0:
        return cap
    if wealth <= 0:
        return 0.0
    return cap * wealth / (wealth + held_outside)


# ---- Withdrawals in the next 36 months ----
def short_term_floor(uses_account: bool | None, amount: float | None, wealth: float, reserve: float = 0.0,
                     due: float = 0.0) -> float:
    """Takes whether the client will draw on the account for expenses in the next 36 months, roughly how much,
    the account's value, any money they might need at short notice (a reserve) and the must-have payments due
    from the account in the next 36 months (their goals, support for dependents and any withdrawals added as
    SHORT_TERM_GOAL: each counted once, see short_term_extra); returns the minimum share to hold in bonds (0 if
    none), at most MAX_SHORT_TERM_FLOOR. Payments due soon are held in bonds whether or not the client called them
    withdrawals; if they said they'd withdraw but not how much, DEFAULT_SHORT_TERM_FLOOR is assumed. The reserve is
    for the unexpected, so it is held on top of the planned payments. A floor under MIN_SHORT_TERM_FLOOR is 0."""
    reserve, due = max(float(reserve or 0.0), 0.0), max(float(due or 0.0), 0.0)
    unknown = uses_account is True and amount is None  # withdrawing, amount not given
    if not (due or reserve or unknown):
        return 0.0
    if wealth <= 0:
        return MAX_SHORT_TERM_FLOOR
    planned = max(due / wealth, DEFAULT_SHORT_TERM_FLOOR if unknown else 0.0)
    floor = min(planned + reserve / wealth, MAX_SHORT_TERM_FLOOR)
    return floor if floor >= MIN_SHORT_TERM_FLOOR else 0.0


def due_within(goals, age: float, years: float = SHORT_TERM_YEARS) -> float:
    """Takes goals (models.goals.Goal), the client's age and a number of years; returns the total of their
    payments due within that many years (the same years the simulation pays them in, years 1..`years`)."""
    total = 0.0
    for g in goals:
        times, amounts = g.cash_flows(age)
        total += float(amounts[times <= years].sum())
    return total


def short_term_extra(amount: float | None, already_due: float) -> float:
    """Takes the client's total withdrawals over the next 36 months and the goal payments already due in that
    window; returns the part of the total that isn't one of those goals (0 if the goals cover it), which
    becomes the SHORT_TERM_GOAL. Counting both in full would count the same money twice."""
    if not amount:
        return 0.0
    return max(float(amount) - max(float(already_due), 0.0), 0.0)


# ---- Dividends ----
def payout_yield(weights, universe) -> float:
    """Takes portfolio weights (by ticker) and the universe; returns the rough yearly income the
    portfolio pays out (CATEGORY_YIELD by each fund's category)."""
    cats = universe["category"].reindex(weights.index)
    return float(sum(w * CATEGORY_YIELD.get(c, 0.0) for w, c in zip(weights.values, cats.values)))
