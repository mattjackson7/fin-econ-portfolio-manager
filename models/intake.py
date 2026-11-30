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
"""
from dataclasses import dataclass, field

from models.clients import IndividualProfile, InstitutionalProfile
from models.goals import Goal
from models.universe import CATEGORY_RULES

CLIENT_TYPES = ("individual", "institution")
CATEGORIES = sorted({c for _, _, c in CATEGORY_RULES})
BUCKET_NAMES = ("equity", "bonds", "real_assets")

# ---- POLICY: how answers become optimizer inputs. Change them here, nowhere else. ----
# minimum portfolio-average ESG score (1-100): "prefer" = the median fund (75), "require" = about
# the top quarter of funds (80). Funds without a score count at the median (see portfolio.py).
ESG_MIN_SCORE = {"none": None, "prefer": 75.0, "require": 80.0}
INSTITUTION_TOLERANCE = {"low": 3.0, "medium": 5.5, "high": 8.0}  # committee risk level -> 1-10


# ---- Risk questionnaire: each option scores 1 (cautious) to 4 (aggressive). ----
@dataclass(frozen=True)
class Question:
    text: str
    options: dict[str, tuple[str, int]]  # option key -> (label shown to client, score)
    weight: float = 1.0


RISK_QUESTIONS = {
    "loss_reaction": Question(
        "If your investments fell 20% in one year (for example $100,000 to $80,000), what would you do?",
        {"sell_all": ("Sell everything", 1), "sell_some": ("Sell some", 2),
         "hold": ("Hold and wait", 3), "buy_more": ("Invest more", 4)},
    ),
    "max_loss": Question(
        "What is the largest one-year loss you could accept without changing your plans?",
        {"5pct": ("5%", 1), "10pct": ("10%", 2), "20pct": ("20%", 3), "30pct_plus": ("30% or more", 4)},
    ),
    "tradeoff": Question(
        "Which would you choose?",
        {"sure": ("A sure gain of $5,000", 1), "small_risk": ("50/50: gain $2,000 or $10,000", 2),
         "medium_risk": ("50/50: gain $0 or $14,000", 3), "large_risk": ("50/50: lose $5,000 or gain $25,000", 4)},
    ),
    "priority": Question(
        "What matters most to you?",
        {"protect": ("Protecting what I have", 1), "mostly_safe": ("Mostly safety, some growth", 2),
         "balanced": ("A balance of growth and safety", 3), "growth": ("Growing my money as much as possible", 4)},
    ),
    "experience": Question(
        "How much investing experience do you have?",
        {"none": ("None", 1), "some": ("Some (savings, a few funds)", 2),
         "moderate": ("Moderate (several years)", 3), "extensive": ("Extensive", 4)},
        weight=0.5,  # weak signal of risk tolerance
    ),
}


def risk_score(answers: dict[str, str]) -> float:
    """Takes {question key: option key} for every risk question; returns a tolerance from
    1 to 10: the weighted average score (1-4) stretched linearly onto 1-10."""
    total = sum(q.weight * q.options[answers[k]][1] for k, q in RISK_QUESTIONS.items())
    avg = total / sum(q.weight for q in RISK_QUESTIONS.values())
    return 1 + 9 * (avg - 1) / 3


# ---- The variables ----
@dataclass(frozen=True)
class Field:
    """One client variable. kind: int, number, choice, goals, answers, categories, ranges."""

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
          "must-have or a nice-to-have.", ("individual",)),
    Field("risk_answers", "answers", "Risk questionnaire (ask each question in RISK_QUESTIONS).",
          ("individual",)),
    Field("annual_savings", "number", "How much will you add per year?", ("individual",),
          required=False, default=0.0, minimum=0),
    Field("savings_until_age", "int", "Until what age will you keep adding savings?", ("individual",),
          required=False, minimum=18, maximum=100),
    Field("emergency_fund", "number", "How much might you need at short notice in the next year or two?",
          ("individual",), required=False, default=0.0, minimum=0),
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
    if f.kind == "goals":
        return _check_goals(v, intake.get("age") if f.name == "goals" else 0)
    if f.kind == "answers":
        if not isinstance(v, dict):
            raise ValueError("must map question keys to option keys")
        merged = dict(intake.get(f.name) or {})
        for q, opt in v.items():
            if q not in RISK_QUESTIONS:
                raise ValueError(f"unknown question {q!r}; questions are {list(RISK_QUESTIONS)}")
            if opt not in RISK_QUESTIONS[q].options:
                raise ValueError(f"{q}: answer must be one of {list(RISK_QUESTIONS[q].options)}")
            merged[q] = opt
        return merged  # answers accumulate, one question at a time is fine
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
    if f.name == "savings_until_age":
        return bool(intake.get("annual_savings"))
    return False


def _is_answered(f: Field, intake: dict) -> bool:
    v = intake.get(f.name)
    if v is None:
        return False
    if f.kind == "answers":
        return set(v) >= set(RISK_QUESTIONS)
    if f.kind == "goals" and _is_required(f, intake):
        return len(v) > 0
    return True


def missing(intake: dict, include_optional: bool = True) -> list[Field]:
    """Takes an intake; returns the unanswered fields in the order to ask them: required ones
    first, then optional ones (which fall back to their default if the client skips them).
    For the risk questionnaire, use unanswered_risk_questions() to see which questions remain."""
    todo = [f for f in fields_for(intake["client_type"]) if not _is_answered(f, intake)]
    required = [f for f in todo if _is_required(f, intake)]
    optional = [f for f in todo if not _is_required(f, intake)]
    return required + (optional if include_optional else [])


def unanswered_risk_questions(intake: dict) -> list[str]:
    """Takes an intake; returns the keys of risk questions not answered yet."""
    return [q for q in RISK_QUESTIONS if q not in (intake.get("risk_answers") or {})]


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
        goals = _goals(intake["goals"])
        emergency = _value(intake, "emergency_fund")
        if emergency:
            goals.append(Goal("Emergency reserve", emergency, start=age + 1))
        return IndividualProfile(
            name, age=age, wealth=intake["investable_assets"],
            risk_tolerance=risk_score(intake["risk_answers"]), goals=goals,
            annual_savings=_value(intake, "annual_savings"),
            savings_until_age=intake.get("savings_until_age") or age,
            min_esg_score=esg, excluded_tickers=excluded,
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
            "amount": {"type": "number", "description": "Dollars per payment (today's dollars)"},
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
        elif f.kind == "goals":
            s = {"type": "array", "items": goal}
        elif f.kind == "answers":
            s = {"type": "object", "additionalProperties": False, "properties": {
                q: {"type": "string", "enum": list(Q.options), "description": Q.text}
                for q, Q in RISK_QUESTIONS.items()}}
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
            shown = f"(default: {f.default})" if f.default is not None and not _is_required(f, intake) else "(missing)"
        elif f.kind == "answers":
            shown = ", ".join(f"{q}: {RISK_QUESTIONS[q].options[o][0]}" for q, o in v.items())
            if set(v) >= set(RISK_QUESTIONS):
                shown += f"  -> risk tolerance {risk_score(v):.1f}/10"
        elif f.kind == "goals":
            shown = "; ".join(
                f"{g['name']}: ${g['amount']:,.0f}{'/month' if g['per_year'] == 12 else ''} at {g['start_age']}"
                + (f"-{g['end_age']}" if g["end_age"] else "") + ("" if g["essential"] else " (nice-to-have)")
                for g in v) or "none"
        else:
            shown = v
        lines.append(f"{f.name}: {shown}")
    return lines
