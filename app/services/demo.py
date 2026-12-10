"""The demo client: what the presenter says to the assistant, and a safety net for the "Try an example" button.

The live demo speaks SCRIPT[0] (the client introduces themselves) and later SCRIPT[1] (they mention their
kids) into the Assistant's microphone. The small "Try an example" button sends the same lines as typed
messages, through the same assistant, and guarantees the same result even if OpenAI is slow, down or
records something differently:

    1. prepare(step)  records the answers the line contains (CANON[step]) before the assistant runs, so it
                      finds the profile complete and goes straight to the portfolio;
    2. the assistant runs as usual (services/assistant.run_turn);
    3. ensure(...)    checks the answers are still the intended ones and the portfolio was presented; if
                      not (an error, a timeout, a different value), it records them again and replaces the
                      reply with one written from the model's own explanation (fallback_reply).

The numbers the demo relies on are checked in tests/test_demo.py.
"""
from __future__ import annotations

from models.intake import FIELD
from models.portfolio import BUCKET_WORDS
from services import profile

SCRIPT = (
    "Hi! I'm 35 and I've got about $150,000 to invest right now. I'm putting in around $15,000 a year until I "
    "retire at 65. I have two big goals: an $80,000 down payment on a house when I'm 40, and $5,000 a month in "
    "retirement income from 65 to 90. On risk, I could live with about a 30% drop in a bad year, I'd want "
    "roughly 90% in stocks, and I'd rate myself an 8 out of 10.",
    "Oh, I should mention I have two kids. I'll be paying about $10,000 a year for them out of this account "
    "for the next 15 years.",
)

# The answers each line records (the second adds to the first).
CANON = (
    {"age": 35, "investable_assets": 150_000, "annual_savings": 15_000, "savings_until_age": 65,
     "goals": [{"name": "Home down payment", "amount": 80_000, "start_age": 40, "end_age": None, "per_year": 1,
                "essential": True},
               {"name": "Retirement income", "amount": 5_000, "start_age": 65, "end_age": 90, "per_year": 12,
                "essential": True}],
     "max_loss": 0.30, "stock_share": 0.90, "self_rating": 8},
    {"dependents": 2, "dependent_support": 10_000, "dependent_support_years": 15},
)


def next_step(intake: dict) -> int | None:
    """Takes the client's answers; returns which script line comes next (0: introduce themselves, 1: the
    kids), or None once both have been given."""
    if profile.missing_required():
        return 0
    if intake.get("dependents") is None:
        return 1
    return None


def _effective(intake: dict, name: str):
    """A recorded value as the model uses it (unanswered optional fields take their default)."""
    value = intake.get(name)
    return FIELD[name].default if value is None else value


def _goal_key(g: dict) -> tuple:
    """A goal without its name (the name doesn't change the portfolio)."""
    return (float(g["amount"]), float(g["start_age"]), None if g.get("end_age") is None else float(g["end_age"]),
            int(g.get("per_year") or 1), bool(g.get("essential", True)))


def matches(intake: dict, step: int) -> bool:
    """True if the answers recorded so far are the ones script lines 0..step contain (goal names aside)."""
    for s in range(step + 1):
        for name, want in CANON[s].items():
            have = _effective(intake, name)
            if name == "goals":
                if sorted(map(_goal_key, have or [])) != sorted(map(_goal_key, want)):
                    return False
            elif have is None or abs(float(have) - float(want)) > 1e-9:
                return False
    return True


def prepare(step: int) -> None:
    """Records exactly the answers of script lines 0..step (the button's line and any line before it):
    anything else recorded earlier, e.g. by a misheard voice attempt, is cleared first."""
    wanted = {k: v for s in range(step + 1) for k, v in CANON[s].items()}
    intake = profile.intake()
    stray = {k: None for k, v in intake.items() if k != "client_type" and k not in wanted and v is not None}
    if stray:
        profile.update(stray)
    profile.update(wanted)


def _mix(slices) -> str:
    words = dict(BUCKET_WORDS)
    parts = [f"{s.weight:.0%} {words.get(s.label, s.label)}" for s in slices]
    return ", ".join(parts[:-1]) + f" and {parts[-1]}" if len(parts) > 1 else "".join(parts)


def _lead(value: str | None) -> str:
    """The first number in a step's result ("6.8 of 10" -> "6.8", "88% funded" -> "88%")."""
    return (value or "").split(" ")[0]


def fallback_reply(source, step: int = 0) -> str:
    """Takes the data source and the script line just sent; returns a reply written from the model's own
    decision trail, with no language model involved: the portfolio, or what changed and why."""
    trail = source.decision_trail()
    if trail is None:
        return "I've recorded your answers. Your portfolio is on the Portfolio page."
    steps = {s.key: s.value for s in trail.steps}
    see = "Every step, with the rule behind it, is on the Portfolio page."
    if trail.changes and trail.mix_before:
        moved = {c.key: c for c in trail.changes}
        text = (f"Thanks, that changes the plan. Your mix moves from {_mix(trail.mix_before)} to "
                f"{_mix(trail.mix)}.\n\n")
        if step == 1 and {"funded", "capacity", "dependents"} <= set(moved) | set(steps):
            capacity = moved.get("capacity")
            text += (f"Two things drive it. The $10,000 a year for your kids is now a must-have goal, so your money "
                     f"covers {_lead(steps['funded'])} of your goals instead of {_lead(moved['funded'].before)}"
                     + (f", and the risk you can afford falls from {_lead(capacity.before)} to "
                        f"{_lead(capacity.after)} out of 10" if capacity else "")
                     + f". And with two people relying on you, it drops a little further, to "
                       f"{steps['dependents'].split('→ ')[-1]}. ")
        else:
            text += "What moved: " + "; ".join(
                f"{c.step.lower()}, {c.before or 'not applied'} → {c.after or 'no longer applies'}"
                for c in trail.changes) + ". "
        return text + see
    text = f"Here's your portfolio: {_mix(trail.mix)} across {len(trail.top)} funds."
    if {"willingness", "funded", "capacity", "risk_used"} <= set(steps):
        will, cap = _lead(steps["willingness"]), _lead(steps["capacity"])
        used = _lead(steps["risk_used"])
        text += (f"\n\nYour answers put your willingness to take risk at {will} out of 10. Your money covers "
                 f"{_lead(steps['funded'])} of your must-have goals, so the risk you can afford is {cap}, and the "
                 f"lower of the two, {used}, is what the optimizer uses.")
    if "horizon" in steps and "≤ " in steps["horizon"]:
        years, limit = _lead(steps["horizon"]), steps["horizon"].split("≤ ")[1].split(" ")[0]
        text += f" With {years} years until the money is needed on average, up to {limit} can go into stocks."
    return text + " " + see


def ensure(step: int, messages: list, start: int, failed: bool, source) -> bool:
    """After the assistant's turn for script line `step` (its messages begin at index `start`): if the turn
    failed, the answers aren't the intended ones, or no portfolio was presented, records the answers again
    and makes the last reply fallback_reply. Returns True if the fallback was needed."""
    presented = any(c["function"]["name"] == "get_portfolio"
                    for m in messages[start:] for c in m.get("tool_calls") or [])
    if not failed and presented and matches(profile.intake(), step):
        return False
    prepare(step)
    reply = {"role": "assistant", "content": fallback_reply(source, step), "attachments": [{"kind": "portfolio"}]}
    if len(messages) > start and messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls"):
        messages[-1] = reply
    else:
        messages.append(reply)
    return True
