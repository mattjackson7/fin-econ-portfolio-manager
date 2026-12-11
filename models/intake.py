"""Client intake: every variable we collect from a client, in one place.

An intake is a plain dict of values (easy to save, show in a form, or fill from a chat).
FIELDS below is the single list of variables: type, allowed values, the question to ask,
and the order to ask in. Everything else is built from it:

    intake = new_intake("individual")
    set_values(intake, {"age": 25, "investable_assets": 60_000})   # validates; returns errors
    missing(intake)                     # what to ask next, most important first
    profile = to_profile(intake, universe)   # -> IndividualProfile / InstitutionalProfile
    spec = profile_to_spec(profile)           # -> what the optimizer uses (models/spec.py)

A chatbot's only job is to call set_values with whatever the client has said, then ask about
the first item from missing(). json_schema() describes the variables for a chatbot tool.

Only the age and the amount to invest are required. Everything else has a stated default (see
ASSUMED below), so a portfolio is built as soon as those two are known and never waits on detail.
"""
from dataclasses import dataclass, field

from models import personal, risk
from models.clients import IndividualProfile, InstitutionalProfile
from models.goals import Goal
from models.universe import CATEGORY_RULES

CLIENT_TYPES = ("individual", "institution")
CATEGORIES = sorted({c for _, _, c in CATEGORY_RULES})
BUCKET_NAMES = ("equity", "bonds", "real_assets", "crypto")

# ---- POLICY: how answers become optimizer inputs. Change them here, nowhere else. ----
# minimum portfolio-average ESG score (1-100): "prefer" = the median fund (75), "require" = about
# the top quarter of funds (80). Funds without a score count at the median (see portfolio.py).
ESG_MIN_SCORE = {"none": None, "prefer": 75.0, "require": 80.0}
INSTITUTION_TOLERANCE = {"low": 3.0, "medium": 5.5, "high": 8.0}  # committee risk level -> 1-10
# Defaults for what the client didn't say, so a portfolio is never held up (each is stated in the trace):
DEFAULT_TOLERANCE = 5.5  # no risk answers: the market's average risk aversion (spec.MIDPOINT_TOLERANCE)
RETIREMENT_AGE = 65  # no goals: the money is for retirement at 65; savings stop then if no age is given
MIN_HORIZON = 10  # ... but never less than this many years away
DEFAULT_END_AGE = 90  # a regular income with no end age runs to 90


# ---- The variables ----
@dataclass(frozen=True)
class Field:
    """One client variable. kind: int, number, choice, yesno, goals, categories, ranges, assets."""

    name: str
    kind: str
    question: str
    for_types: tuple[str, ...]
    required: bool = True
    default: object = None  # used when an optional field is never answered
    choices: tuple = ()
    minimum: float | None = None
    maximum: float | None = None
    required_if: tuple[str, object] | None = None  # (other field, value) making this required


FIELDS = [
    # individuals, most important first
    Field("age", "int", "How old are you?", ("individual",), minimum=18, maximum=100),
    Field("investable_assets", "number", "How much do you have to invest today (in dollars)?",
          ("individual",), minimum=0),
    Field("goals", "goals", "What is this money for? For each goal: roughly how much, at what age, "
          "whether it is one payment or a regular income (and until what age), and whether it is a "
          "must-have or a nice-to-have.", ("individual",), required=False),
    # risk: kinds of evidence, each converted to risk aversion by a formula (models/risk.py). Any one
    # counts; more are averaged. None at all = DEFAULT_TOLERANCE.
    Field("max_loss", "number", "In a really bad year (the kind that happens about 1 in 20), what is the "
          "largest fall in your savings you could live with without changing your plans? (a fraction, "
          "e.g. 0.18 for 18%)", ("individual",), required=False, minimum=0.02, maximum=0.8),
    Field("certainty_equivalent", "number", "Imagine a 50/50 bet: your savings rise 30% or fall 15%. What is the "
          "smallest guaranteed gain you would accept instead of the bet, the point where you can't choose between "
          "them? (a fraction, e.g. 0.04 for 4%; negative if you would pay to avoid it. If you only know which you'd "
          "pick, answer bet_preference instead)", ("individual",), required=False, minimum=-0.15, maximum=0.30),
    Field("max_loss_dollars", "number", "In your own dollars: what is the biggest drop in a bad year you "
          "could sit through?", ("individual",), required=False, minimum=0),
    Field("target_return", "number", "What yearly return are you hoping for? (a fraction, e.g. 0.08 for 8%)",
          ("individual",), required=False, minimum=-0.05, maximum=0.30),
    Field("stock_share", "number", "Roughly what share of your money would you like in stocks? (a fraction, "
          "e.g. 0.7 for 70%)", ("individual",), required=False, minimum=0, maximum=1),
    Field("self_rating", "number", "On a scale of 1 (very cautious) to 10 (very aggressive), how would you rate "
          "your own risk tolerance?", ("individual",), required=False, minimum=1, maximum=10),
    Field("bet_preference", "choice", "Offered a sure, smaller gain or a riskier chance at a bigger one, which do "
          "you usually pick: always the sure thing, usually the sure thing, either, usually the risky one, or "
          "always the risky one?", ("individual",), required=False, choices=tuple(risk.BET_PREFERENCES)),
    Field("target_volatility", "number", "How big are the yearly ups and downs you're comfortable with? "
          "(a fraction: typical yearly swing, e.g. 0.12 for 12%)", ("individual",), required=False,
          minimum=0.01, maximum=0.6),
    Field("annual_savings", "number", "How much will you add per year?", ("individual",),
          required=False, default=0.0, minimum=0),
    Field("savings_until_age", "int", "Until what age will you keep adding savings?", ("individual",),
          required=False, minimum=18, maximum=100),
    Field("emergency_fund", "number", "How much might you need at short notice in the next year or two? (kept in "
          "bonds as a reserve; it is not counted as spending on top of your goals)",
          ("individual",), required=False, default=0.0, minimum=0),
    Field("equity_limit", "number", "What is the most you would want in stocks, as a hard limit? (a fraction, "
          "e.g. 1.0 for up to 100%; leave unset to let your horizon decide)", ("individual",), required=False,
          minimum=0, maximum=1),
    # Optional personal details (models/personal.py). None is ever required: each one left blank
    # changes nothing, and the portfolio is built exactly as it would be without it.
    Field("account_type", "choice", "What kind of account is this: RRSP, TFSA, 401(k), Roth IRA, traditional IRA, "
          "or a regular taxable account? (used to check your contribution limit)", ("individual",), required=False,
          choices=tuple(personal.ACCOUNT_TYPES)),
    Field("annual_income", "number", "Your yearly earned income before tax (for the RRSP 18% limit and Roth IRA "
          "income limits)", ("individual",), required=False, minimum=0),
    Field("contribution_room", "number", "Your remaining contribution room in this account, if you know it (e.g. "
          "from your CRA Notice of Assessment or My Account)", ("individual",), required=False, minimum=0),
    Field("dependents", "int", "How many people rely on you financially (children, a partner, parents)?",
          ("individual",), required=False, minimum=0, maximum=20),
    Field("dependent_support", "number", "How much a year will you pay for your dependents out of THIS investment "
          "account? (0 if it comes from your income)", ("individual",), required=False, minimum=0),
    Field("dependent_support_years", "int", "For about how many more years will you pay for them?", ("individual",),
          required=False, minimum=1, maximum=40),
    Field("outside_assets", "assets", "What else do you own outside this account, in dollars: home equity (value "
          "minus mortgage), other property, gold or other precious metals, cash/GICs/CDs, bonds, stocks in other "
          "accounts, a business or employer stock, crypto; and any other debts?", ("individual",), required=False),
    Field("short_term_withdrawals", "yesno", "Do you expect to use this account to cover ongoing or short-term "
          "expenses during the next 36 months?", ("individual",), required=False),
    Field("short_term_amount", "number", "Roughly how much in total will you take out over those 36 months? (the "
          "total, including any goal paid in those years; it is never counted twice)",
          ("individual",), required=False, minimum=0),
    Field("risk_capacity", "choice", "Apart from how you feel about risk: how much loss could you endure without it "
          "changing your life (think job security, other savings, how soon you need the money): low, medium or high?",
          ("individual",), required=False, choices=tuple(personal.RISK_CAPACITY_CAP)),
    Field("reinvest_dividends", "yesno", "Should dividends and interest be reinvested (the default) or paid out "
          "to you?", ("individual",), required=False, default=True),
    # institutions
    Field("institution_kind", "choice", "Is the institution a pension plan or an endowment/foundation?",
          ("institution",), choices=("pension", "endowment")),
    Field("assets", "number", "What are the total assets (in dollars)?", ("institution",), minimum=0),
    Field("liabilities", "goals", "What benefit payments are expected? For each: amount per year, and "
          "the years from now they start and end.", ("institution",), required=False,
          required_if=("institution_kind", "pension")),
    Field("spending_rate", "number", "What share of assets is paid out each year (e.g. 0.045)?",
          ("institution",), required=False, minimum=0, maximum=0.2,
          required_if=("institution_kind", "endowment")),
    Field("committee_risk", "choice", "What level of risk has the investment committee approved?",
          ("institution",), choices=tuple(INSTITUTION_TOLERANCE)),
    Field("policy_ranges", "ranges", "Does the investment policy set min/max shares for equity, bonds "
          "or real assets?", ("institution",), required=False, default={}),
    # everyone
    Field("esg_preference", "choice", "How much does ESG (environmental, social, governance) matter to "
          "you: no preference, prefer high ESG ratings, or require them?", CLIENT_TYPES, required=False,
          default="none", choices=tuple(ESG_MIN_SCORE)),
    Field("excluded_categories", "categories", "Are there any kinds of investments you want to avoid?",
          CLIENT_TYPES, required=False, default=[], choices=tuple(CATEGORIES)),
]
FIELD = {f.name: f for f in FIELDS}


def fields_for(client_type: str) -> list[Field]:
    """Takes "individual" or "institution"; returns its fields in asking order."""
    return [f for f in FIELDS if client_type in f.for_types]


def new_intake(client_type: str) -> dict:
    """Takes a client type; returns an empty intake (every value None = not answered yet)."""
    if client_type not in CLIENT_TYPES:
        raise ValueError(f"client_type must be one of {CLIENT_TYPES}")
    return {"client_type": client_type, **{f.name: None for f in fields_for(client_type)}}


# ---- Validation ----
def _check_number(f: Field, v, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("must be a number")
    if integer and int(v) != v:
        raise ValueError("must be a whole number")
    if f.minimum is not None and v < f.minimum:
        raise ValueError(f"must be at least {f.minimum}")
    if f.maximum is not None and v > f.maximum:
        raise ValueError(f"must be at most {f.maximum}")
    return int(v) if integer else float(v)


def _check_goals(v, age):
    if not isinstance(v, list):
        raise ValueError("must be a list of goals")
    out = []
    for i, g in enumerate(v):
        if not isinstance(g, dict):
            raise ValueError(f"goal {i + 1} must be an object")
        unknown = set(g) - {"name", "amount", "start_age", "end_age", "per_year", "essential"}
        if unknown:
            raise ValueError(f"goal {i + 1}: unknown keys {sorted(unknown)}")
        name, amount, start = g.get("name"), g.get("amount"), g.get("start_age")
        if not name or not isinstance(amount, (int, float)) or amount <= 0 or not isinstance(start, (int, float)):
            raise ValueError(f"goal {i + 1} needs a name, a positive amount and a start_age")
        if age is not None and start < age:
            raise ValueError(f"goal {i + 1} ({name}) starts at {start}, before the current age {age}")
        end = g.get("end_age")
        if end is not None and end <= start:
            raise ValueError(f"goal {i + 1} ({name}): end_age must be after start_age")
        per_year = g.get("per_year", 1)
        if per_year not in (1, 12):
            raise ValueError(f"goal {i + 1} ({name}): per_year must be 1 (yearly/once) or 12 (monthly)")
        if per_year == 12 and end is None:
            end = max(DEFAULT_END_AGE, start + 1)  # a monthly income with no end runs to 90
        out.append({"name": str(name), "amount": float(amount), "start_age": start, "end_age": end,
                    "per_year": per_year, "essential": bool(g.get("essential", True))})
    return out


def _check(f: Field, v, intake):
    """Returns the cleaned value of field f, or raises ValueError with a readable reason."""
    if f.kind in ("int", "number"):
        return _check_number(f, v, integer=f.kind == "int")
    if f.kind == "choice":
        if v not in f.choices:
            raise ValueError(f"must be one of {list(f.choices)}")
        return v
    if f.kind == "yesno":
        if not isinstance(v, bool):
            raise ValueError("must be true or false")
        return v
    if f.kind == "assets":
        if not isinstance(v, dict):
            raise ValueError("must map kinds of asset to dollar amounts")
        out = {}
        for k, amount in v.items():
            if k not in personal.OUTSIDE_KINDS:
                raise ValueError(f"unknown kind {k!r}; use {list(personal.OUTSIDE_KINDS)}")
            if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount < 0:
                raise ValueError(f"{k}: must be a dollar amount of 0 or more")
            if amount:
                out[k] = float(amount)
        return out
    if f.kind == "goals":
        return _check_goals(v, intake.get("age") if f.name == "goals" else 0)
    if f.kind == "categories":
        if not isinstance(v, list) or any(c not in f.choices for c in v):
            raise ValueError(f"must be a list drawn from {list(f.choices)}")
        return sorted(set(v))
    if f.kind == "ranges":
        if not isinstance(v, dict):
            raise ValueError("must map asset classes to [min, max]")
        out = {}
        for b, r in v.items():
            if b not in BUCKET_NAMES:
                raise ValueError(f"unknown asset class {b!r}; use {list(BUCKET_NAMES)}")
            lo, hi = r
            if not 0 <= lo <= hi <= 1:
                raise ValueError(f"{b}: need 0 <= min <= max <= 1")
            out[b] = [float(lo), float(hi)]
        return out
    raise ValueError(f"unknown field kind {f.kind}")


def set_values(intake: dict, updates: dict) -> list[str]:
    """Takes an intake and {field: value}; stores every valid value and returns a list of
    readable errors for the rest (empty list = all stored). Setting a value to None clears it."""
    errors = []
    allowed = {f.name for f in fields_for(intake["client_type"])}
    # age first, so goals given in the same update can be checked against it
    for name in sorted(updates, key=lambda n: n != "age"):
        value = updates[name]
        if name not in allowed:
            errors.append(f"{name}: not a variable for {intake['client_type']} clients")
            continue
        if value is None:
            intake[name] = None
            continue
        try:
            intake[name] = _check(FIELD[name], value, intake)
        except (ValueError, TypeError) as e:
            errors.append(f"{name}: {e}")
    return errors


def _is_required(f: Field, intake: dict) -> bool:
    if f.required:
        return True
    if f.required_if:
        other, value = f.required_if
        return intake.get(other) == value
    return False


def _is_answered(f: Field, intake: dict) -> bool:
    v = intake.get(f.name)
    if v is None:
        return False
    if f.kind == "goals" and _is_required(f, intake):
        return len(v) > 0
    return True


def missing(intake: dict, include_optional: bool = True) -> list[Field]:
    """Takes an intake; returns the unanswered fields in the order to ask them: required ones
    first, then optional ones (which fall back to their default if the client skips them).
    Risk measures appear only while risk.needed() still wants them."""
    todo = [f for f in fields_for(intake["client_type"]) if not _is_answered(f, intake)
            and (f.name not in risk.MEASURES or f.name in risk.needed(intake))]
    required = [f for f in todo if _is_required(f, intake)]
    optional = [f for f in todo if not _is_required(f, intake)]
    return required + (optional if include_optional else [])


def questions_for_portfolio(intake: dict) -> list[Field]:
    """Takes an intake; returns the questions that must be answered before a portfolio can be built
    (for individuals only the age and the amount), all at once. Empty once a portfolio can be built:
    everything else falls back to a stated default (assumed())."""
    return missing(intake, include_optional=False)


# Asked for alongside the age and the amount (in the same one message) because they shape the plan most;
# never required: each left out falls back to assumed(). Risk: three easy kinds, any of which counts.
WORTH_ASKING = ("goals", "annual_savings", "savings_until_age", "max_loss", "stock_share", "self_rating")


def worth_asking(intake: dict) -> list[Field]:
    """Takes an individual's intake; returns the questions to ask in the same message as the required ones:
    goals, savings and risk, while none of that kind has been answered. Skipping any is fine."""
    out = []
    if not intake.get("goals"):
        out.append(FIELD["goals"])
    if intake.get("annual_savings") is None:
        out += [FIELD["annual_savings"], FIELD["savings_until_age"]]
    if not risk.measures(intake):
        out += [FIELD[k] for k in ("max_loss", "stock_share", "self_rating")]
    return out


def assumed(intake: dict) -> list[str]:
    """Takes an individual's intake; returns, in words, each default standing in for something the
    client didn't say and that changes the portfolio (so it can be stated and corrected)."""
    out = []
    if not risk.measures(intake):
        out.append(f"an average risk tolerance ({DEFAULT_TOLERANCE:g} of 10), since you didn't describe your feel for risk")
    if not intake.get("goals"):
        out.append(f"the money is for retirement at {RETIREMENT_AGE}, since no goals were given")
    if intake.get("annual_savings") and intake.get("savings_until_age") is None:
        out.append(f"you keep adding savings until {_savings_stop(intake)}")
    return out


def _savings_stop(intake: dict) -> int:
    """The age savings stop when the client didn't say: when a regular income goal starts, else 65."""
    age = intake.get("age") or 0
    incomes = [g["start_age"] for g in intake.get("goals") or [] if g.get("end_age")]
    return int(max(min(incomes) if incomes else RETIREMENT_AGE, age))


# Optional details that tailor the plan, offered once in the same message as the required questions
# (never as a follow-up, and never holding up the portfolio): variable -> what to ask, in a few words.
# Follow-on details (income, room, support years, amount) belong to the item before them.
OPTIONAL_EXTRAS = {
    "account_type": "the account type (RRSP, TFSA, 401(k), Roth IRA, traditional IRA or taxable), to check "
                    "the contribution limit (with income or known room if they have it)",
    "dependents": "how many people rely on them, and any yearly cost for them paid from this account (for how long)",
    "outside_assets": "a home (value minus mortgage) or other assets (property, gold, cash, a business, crypto) "
                      "and other debts",
    "short_term_withdrawals": "whether they'll use this account for expenses in the next 36 months, and roughly how much",
    "risk_capacity": "how much loss they could endure without it changing their life: low, medium or high",
    "reinvest_dividends": "whether to reinvest dividends (the default) or pay them out",
}


def optional_extras(intake: dict) -> dict:
    """Takes an intake; returns {variable: what to ask} for the optional personal details not given yet
    (individuals only). Skipping any of them is always fine."""
    if intake["client_type"] != "individual":
        return {}
    return {k: v for k, v in OPTIONAL_EXTRAS.items() if intake.get(k) is None}


def account_check(intake: dict) -> dict | None:
    """Takes an intake; returns whether the planned yearly savings fit the account's contribution limit
    (personal.contribution_check), or None if no account type was given."""
    return personal.contribution_check(intake.get("account_type"), intake.get("age"), intake.get("annual_savings"),
                                       intake.get("annual_income"), intake.get("contribution_room"))


def is_complete(intake: dict) -> bool:
    """True when every required variable is answered, so a portfolio can be built."""
    return not missing(intake, include_optional=False)


# ---- Into the optimizer ----
def _value(intake, name):
    v = intake.get(name)
    return FIELD[name].default if v is None else v


def _excluded_tickers(intake, universe):
    cats = _value(intake, "excluded_categories")
    return frozenset(universe.index[universe["category"].isin(cats)]) if cats else frozenset()


def _goals(raw):
    return [Goal(g["name"], g["amount"], start=g["start_age"], end=g["end_age"],
                 payments_per_year=g["per_year"], essential=g["essential"]) for g in raw or []]


def _personal_goals(intake: dict, goals: list[Goal]) -> list[Goal]:
    """Takes an intake and the client's own goals; returns the cash flows implied by the optional personal
    details: yearly support for dependents paid from the account, and withdrawals over the next 36 months.
    Empty if not given.

    The 36-month amount is the total the client will take out over those years, so goals already due in them
    (their own goals and the support) are part of it: only what is left over is added, never the same money
    twice (personal.short_term_extra)."""
    age, out = intake["age"], []
    support = intake.get("dependent_support")
    if support:
        years = intake.get("dependent_support_years") or personal.DEFAULT_SUPPORT_YEARS
        out.append(Goal("Support for dependents", support, start=age + 1, end=age + 1 + years))
    amount = intake.get("short_term_amount")
    if amount and intake.get("short_term_withdrawals") is not False:
        n = personal.SHORT_TERM_YEARS
        extra = personal.short_term_extra(amount, personal.due_within(goals + out, age, n))
        if extra > 0:
            out.append(Goal(personal.SHORT_TERM_GOAL, extra / n, start=age + 1, end=age + 1 + n))
    return out


def _sheltered_exclusions(intake: dict, universe) -> frozenset:
    """Takes an intake and the universe; returns the funds left out because of the account type: U.S.
    municipal bonds in a tax-sheltered account (personal.TAX_SHELTERED), where their tax exemption is wasted."""
    if intake.get("account_type") not in personal.TAX_SHELTERED or "category" not in universe.columns:
        return frozenset()
    return frozenset(universe.index[universe["category"].isin(personal.SHELTER_EXCLUDED_CATEGORIES)])


def to_profile(intake: dict, universe, name: str = "Client"):
    """Takes a complete intake and the fund universe; returns the IndividualProfile or
    InstitutionalProfile that models/spec.py turns into optimizer inputs."""
    gaps = missing(intake, include_optional=False)
    if gaps:
        raise ValueError(f"Intake incomplete, still need: {[f.name for f in gaps]}")
    esg = ESG_MIN_SCORE[_value(intake, "esg_preference")]
    excluded = _excluded_tickers(intake, universe)

    if intake["client_type"] == "individual":
        age = intake["age"]
        goals = _goals(intake.get("goals"))
        # Money needed at short notice is a reserve held in bonds (spec.py), not a goal: it isn't spending.
        goals += _personal_goals(intake, goals)
        tolerance = risk.tolerance(intake)
        return IndividualProfile(
            name, age=age, wealth=intake["investable_assets"],
            risk_tolerance=DEFAULT_TOLERANCE if tolerance is None else tolerance, goals=goals,
            horizon_years=None if goals else max(RETIREMENT_AGE - age, MIN_HORIZON),
            annual_savings=_value(intake, "annual_savings"),
            savings_until_age=intake.get("savings_until_age") or _savings_stop(intake),
            min_esg_score=esg, excluded_tickers=excluded, equity_limit=intake.get("equity_limit"),
            account_type=intake.get("account_type"), annual_income=intake.get("annual_income"),
            contribution_room=intake.get("contribution_room"), dependents=intake.get("dependents"),
            outside_assets=dict(intake.get("outside_assets") or {}),
            short_term_withdrawals=intake.get("short_term_withdrawals"),
            short_term_amount=intake.get("short_term_amount"), risk_capacity=intake.get("risk_capacity"),
            short_notice_reserve=float(_value(intake, "emergency_fund") or 0.0),
            account_excluded_tickers=_sheltered_exclusions(intake, universe),
            reinvest_dividends=_value(intake, "reinvest_dividends"),
            risk_evidence=risk.describe(intake)["implied_tolerance_1_to_10"],
        )
    kind = intake["institution_kind"]
    return InstitutionalProfile(
        name, kind=kind, assets=intake["assets"],
        risk_tolerance=INSTITUTION_TOLERANCE[intake["committee_risk"]],
        liabilities=_goals(intake.get("liabilities")),
        spending_rate=intake.get("spending_rate") or 0.0,
        policy_ranges={b: tuple(r) for b, r in _value(intake, "policy_ranges").items()},
        min_esg_score=esg, excluded_tickers=excluded,
    )


# ---- For a chatbot tool or a form ----
def json_schema(client_type: str) -> dict:
    """Takes a client type; returns a JSON Schema for a partial update (any subset of the
    variables), with each field's question as its description. Suitable as the input schema
    of a chatbot tool such as set_client_info."""
    goal = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "name": {"type": "string"},
            "amount": {"type": "number", "description": "Dollars PER PAYMENT in today's dollars. With per_year 12 "
                       "this is the MONTHLY amount (e.g. 4500 for $4,500 a month), never the yearly total."},
            "start_age": {"type": "number", "description": "Age at first payment (institutions: years from now)"},
            "end_age": {"type": ["number", "null"], "description": "Age payments stop; null for a one-off goal"},
            "per_year": {"type": "integer", "enum": [1, 12], "description": "1 = once/yearly, 12 = monthly"},
            "essential": {"type": "boolean", "description": "true = must-have, false = nice-to-have"},
        },
        "required": ["name", "amount", "start_age"],
    }
    props = {}
    for f in fields_for(client_type):
        if f.kind in ("int", "number"):
            s = {"type": "integer" if f.kind == "int" else "number"}
            if f.minimum is not None:
                s["minimum"] = f.minimum
            if f.maximum is not None:
                s["maximum"] = f.maximum
        elif f.kind == "choice":
            s = {"type": "string", "enum": list(f.choices)}
        elif f.kind == "yesno":
            s = {"type": "boolean"}
        elif f.kind == "assets":
            s = {"type": "object", "additionalProperties": False, "properties": {
                k: {"type": "number", "minimum": 0, "description": label}
                for k, (label, *_rest) in personal.OUTSIDE_KINDS.items()}}
        elif f.kind == "goals":
            s = {"type": "array", "items": goal}
        elif f.kind == "categories":
            s = {"type": "array", "items": {"type": "string", "enum": list(f.choices)}}
        else:  # ranges
            s = {"type": "object", "additionalProperties": False, "properties": {
                b: {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
                for b in BUCKET_NAMES}}
        s["description"] = f.question + ("" if f.required else " (optional)")
        props[f.name] = s
    return {"type": "object", "additionalProperties": False, "properties": props}


def summary(intake: dict) -> list[str]:
    """Takes an intake; returns one readable line per variable, for the client to confirm."""
    lines = []
    for f in fields_for(intake["client_type"]):
        v = intake.get(f.name)
        if v is None:
            if _is_required(f, intake):
                shown = "(missing)"
            elif f.default is not None:
                shown = f"(default: {f.default})"
            else:
                shown = "(not given; optional)"
        elif f.kind == "goals":
            shown = "; ".join(
                f"{g['name']}: ${g['amount']:,.0f}{'/month' if g['per_year'] == 12 else ''} at {g['start_age']}"
                + (f"-{g['end_age']}" if g["end_age"] else "") + ("" if g["essential"] else " (nice-to-have)")
                for g in v) or "none"
        elif f.kind == "assets":
            shown = "; ".join(f"{k} ${a:,.0f}" for k, a in v.items()) or "none"
        else:
            shown = v
        lines.append(f"{f.name}: {shown}")
    if intake["client_type"] == "individual" and risk.measures(intake):
        lines.append(f"risk tolerance (estimated): {risk.tolerance(intake):.1f}/10")
    return lines
