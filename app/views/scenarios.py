"""Scenarios: what a shock (rates, inflation, oil, stocks, the dollar, credit, bitcoin, or a
replay of a past crisis) would do to a copy of the portfolio. The real portfolio never changes.
The chosen scenario is saved (services/scenarios.py) so the assistant can talk about it."""
import streamlit as st

from models.shocks import LABELS, POINTS, PRESETS, clean_shock
from services import persist
from services import scenarios as state
from services.source import get_source
from ui import components as ui

source = get_source()
chosen = state.get()

ui.page_header("Scenarios", "Runs on a copy. Your real portfolio never changes.")

CUSTOM = "custom"
PORTFOLIO_LABELS = {"optimized": "Optimized", "current": "Current"}
SHOCKS = [k for k, p in PRESETS.items() if not p.crisis]
REPLAYS = [k for k, p in PRESETS.items() if p.crisis]
# Custom sliders: (shock key, slider min, max, step). Points for rates and spreads, percent otherwise.
SLIDERS = [("policy_rate", -3.0, 5.0, 0.25), ("yield_10y", -3.0, 4.0, 0.25), ("inflation", -3.0, 6.0, 0.5),
           ("unemployment", -2.0, 6.0, 0.5), ("credit_spread", -2.0, 6.0, 0.25), ("equity", -50, 30, 5),
           ("oil", -60, 100, 5), ("dollar", -20, 20, 1), ("bitcoin", -80, 100, 5)]


def key(name: str) -> str:
    return persist.wkey(f"{state.WIDGET_PREFIX}{name}")


# Widgets start from the saved scenario (or one the assistant opened here).
saved = chosen["preset"]
defaults = {"preset": CUSTOM if saved is None else (saved if saved in SHOCKS else None),
            "replay": saved if saved in REPLAYS else None,
            "portfolio": chosen["portfolio"], "co_move": chosen["co_move"]}
for k, *_ in SLIDERS:
    v = chosen["shock"].get(k, 0.0)
    defaults[k] = float(v) if k in POINTS else int(round(v * 100))
for name, value in defaults.items():
    st.session_state.setdefault(key(name), value)


def _only(keep: str, clear: str):
    """The shock pills and the replay pills are one choice: picking in one row clears the other."""
    def callback():
        if st.session_state.get(key(keep)) is not None:
            st.session_state[key(clear)] = None
    return callback


with st.container(key="scenario-presets"):
    ui.label("Shocks")
    st.pills("Shocks", SHOCKS + [CUSTOM], format_func=lambda k: "Custom…" if k == CUSTOM else PRESETS[k].label,
             key=key("preset"), on_change=_only("preset", "replay"), label_visibility="collapsed")
    ui.gap(4)
    ui.label("Past crises, replayed")
    st.pills("Past crises", REPLAYS, format_func=lambda k: PRESETS[k].label, key=key("replay"),
             on_change=_only("replay", "preset"), label_visibility="collapsed")
# Clicking the selected pill again unselects it; the scenario then stays as it was.
preset = st.session_state.get(key("preset")) or st.session_state.get(key("replay")) or saved or CUSTOM

shock = {}
if preset == CUSTOM:
    with ui.card("scenario-custom"):
        ui.card_title("Your shock", "Points for rates and spreads; percent for prices")
        cols = st.columns(3, gap="large")
        for i, (k, lo, hi, step) in enumerate(SLIDERS):
            with cols[i % 3]:
                unit = " (pts)" if k in POINTS else " (%)"
                v = st.slider(LABELS[k][0].upper() + LABELS[k][1:] + unit, lo, hi, step=step, key=key(k))
                shock[k] = float(v) if k in POINTS else v / 100
        shock = clean_shock(shock)  # only the sliders that moved
        st.toggle("Let other markets move as they typically do alongside these", key=key("co_move"),
                  help="On: a factor you leave at zero moves as it has on average alongside the ones you set "
                       "(weekly data, last five years). Off: everything you don't set stays put.")

ui.gap(8)
head, control = st.columns([1.4, 1], vertical_alignment="bottom")
with control, st.container(horizontal=True, horizontal_alignment="right"):
    # Optimized first: the portfolio the assistant presents and every goal chance is planned on.
    portfolio = st.segmented_control("Portfolio", ["optimized", "current"], format_func=PORTFOLIO_LABELS.get,
                                     required=True, key=key("portfolio"), label_visibility="collapsed",
                                     help="Optimized: the recommended portfolio (the one the Assistant describes). "
                                          "Current: the demo account's holdings today, which drift from it between "
                                          "quarterly reviews.")
co_move = st.session_state.get(key("co_move"), True)
state.put({"preset": None if preset == CUSTOM else preset, "shock": shock, "co_move": co_move,
           "portfolio": portfolio})

if preset != CUSTOM:
    title, description = PRESETS[preset].label, PRESETS[preset].description
else:
    title, description = "Custom shock", state.label(state.get()).removeprefix("Custom: ")
with head:
    st.html(f'<h2 class="section-title">{ui.escape(title)}</h2><p class="note">{ui.escape(description)}</p>')

ui.gap(12)
outcome = source.scenario(None if preset == CUSTOM else preset, shock, co_move, portfolio)
if outcome is None:
    ui.empty("No portfolio to test yet",
             "Complete your profile in My Profile or with the Assistant, then come back to see how each shock would hit it.")
elif preset == CUSTOM and not shock:
    ui.empty("Move a slider to set a shock", "Each slider is one market moving by surprise, all at once, today.")
else:
    ui.scenario_view(outcome, key="scenario-tab")
