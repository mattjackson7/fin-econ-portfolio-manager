"""Assistant: a chat that collects the client's answers and explains the portfolio, by text or voice
(speech in with OpenAI Whisper, replies read aloud with ElevenLabs; services/voice.py).

The conversation logic and tools live in services/assistant.py; this page only draws the chat.
Answers recorded here are the same intake the Settings and Goals pages edit.
"""
import requests
import streamlit as st

from models.risk_measures import HORIZONS as RISK_HORIZONS
from services import assistant, demo, profile, voice
from services import scenarios as scenario_state
from services.source import get_source
from ui import charts
from ui import components as ui
from ui import format as fmt
from ui.shell import page

_HISTORY = "assistant_messages"
_AUDIO = "assistant_reply_audio"
_SCRIPTED = "demo_pending"  # set by the "Try an example" button: which script line to send (services/demo.py)
TIMEOUT_SECONDS = 40  # per OpenAI request; one retry. A stuck request must never freeze the page.
GREETING = ("Hi, I'm the Stratos assistant. To build your portfolio, tell me in one message, in your own words:\n\n"
            "1. Your age, and how much you have to invest today\n"
            "2. What the money is for: each goal, roughly how much and when (a home at 35, $4,000 a month "
            "from 65...)\n"
            "3. How much you'll add each year, and until what age\n"
            "4. Your feel for risk: the biggest bad-year fall you could live with, roughly what share you'd "
            "want in stocks, and a 1–10 self-rating\n\n"
            "Optional, to tailor it (skip any, the portfolio works without them): the account type (RRSP, TFSA, "
            "401(k), Roth IRA...), anyone who depends on you, a home or other assets and debts, whether you'll draw "
            "on this money in the next 3 years, how big a loss you could endure without it changing your life, and "
            "whether to reinvest dividends.\n\n"
            "Rough answers are fine. Once I have them I'll build the portfolio straight away, and you can ask "
            "me anything, like \"what happens if interest rates rise 3%?\"")

TERMS = (
    "What you type or say is sent to OpenAI to understand it and write a reply. When replies are read aloud, "
    "their text is also sent to ElevenLabs. Use made-up details in demos.",
    "Figures are model estimates and backtests, not guarantees. Past results don't predict future ones.",
    "Stratos is a student project, not financial advice.",
)

ui.page_header("Assistant", "Describe what you're investing for. The assistant fills in your profile and "
                            "explains the portfolio the model builds. Every figure comes from the model.")

key = assistant.api_key(st.secrets)
if not key:
    ui.empty("The assistant needs an OpenAI API key.",
             "Add OPENAI_API_KEY as a Codespaces secret (GitHub: Settings → Codespaces → Secrets) or in "
             ".streamlit/secrets.toml, which git ignores, then restart the dashboard. Never commit a key.")
    st.stop()

messages = st.session_state.setdefault(_HISTORY, [{"role": "assistant", "content": GREETING}])
speech = voice.elevenlabs_settings(st.secrets)

with st.container(horizontal=True, horizontal_alignment="right"):
    read_aloud = st.toggle("Read replies aloud", key="assistant-speak", disabled=speech is None,
                           help=None if speech else "Add ELEVENLABS_API_KEY to .env to hear replies.")
    if st.button("New conversation", type="tertiary", key="assistant-reset"):
        st.session_state[_HISTORY] = [{"role": "assistant", "content": GREETING}]
        st.session_state.pop(_AUDIO, None)
        st.rerun()

source = get_source()


def attachments(m: dict, i: int) -> None:
    """Draws the charts a reply asked for, recomputed from their parameters (nothing figure-sized is stored)."""
    for j, a in enumerate(m.get("attachments") or []):
        k = f"chat-{i}-{j}"
        if a.get("kind") == "scenario":
            state = scenario_state.clean(a)
            outcome = source.scenario(state["preset"], state["shock"], state["co_move"], state["portfolio"])
            if outcome is None:
                continue
            with st.container(key=f"attach-{k}"):
                ui.label(outcome.name, outcome.description if state["preset"] else None)
                ui.scenario_view(outcome, compact=True, key=k)
                if st.button("Open in Scenarios", key=f"{k}-open", type="tertiary", icon=":material/arrow_forward:"):
                    scenario_state.open_in_tab(state)
                    st.switch_page(page("scenarios"))
        elif a.get("kind") == "portfolio":
            if st.button("See how it was built", key=f"{k}-why", type="tertiary", icon=":material/arrow_forward:"):
                st.switch_page(page("portfolio"))
        elif a.get("kind") == "risk" and a.get("horizon") in RISK_HORIZONS:
            r = source.risk_measures(float(a.get("confidence", 0.95)), RISK_HORIZONS[a["horizon"]])
            if r is None:
                continue
            with st.container(key=f"attach-{k}"):
                ui.label(f"Downside risk, {a['horizon']}", f"{r.confidence:.0%} confidence")
                ui.table(["", "Current", "Optimized"],
                         [["Value at risk (VaR)", fmt.pct(r.current.var), fmt.pct(r.optimized.var)],
                          ["Expected shortfall (CVaR)", fmt.pct(r.current.es), fmt.pct(r.optimized.es)]],
                         numeric={1, 2}, empty="")
                ui.chart(charts.risk_histogram(r), height=220, key=f"{k}-risk")


for i, m in enumerate(messages):  # show only what was said, not the tool calls behind it
    if m["role"] in ("user", "assistant") and m.get("content") and not m.get("tool_calls"):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            attachments(m, i)

if audio := st.session_state.pop(_AUDIO, None):  # the last reply, spoken (played once)
    st.audio(audio, format="audio/mpeg", autoplay=True)

import openai  # noqa: E402  (only needed once a key is set)

client = openai.OpenAI(api_key=key, timeout=TIMEOUT_SECONDS, max_retries=1)
# One input for typing and speaking: the microphone sits inside the text box. (A separate
# st.audio_input widget remounts after every reply and tries to replay a recording the browser
# has already discarded, which showed "An error has occurred, please try again".)
submitted = st.chat_input("Tell the assistant about your goals, or ask about your portfolio",
                          accept_audio=True, audio_sample_rate=16000, key="assistant-input")
prompt, scripted = None, st.session_state.pop(_SCRIPTED, None)
if scripted is not None:  # the example button: the next line of the demo client's script
    prompt = demo.SCRIPT[scripted]
    demo.prepare(scripted)
elif submitted is not None:
    prompt = (submitted.text or "").strip() or None
    recording = submitted.audio
    if prompt is None and recording is not None:
        data = recording.getvalue()
        try:  # keep the last recording so microphone problems can be diagnosed
            voice.DEBUG_FILE.write_bytes(data)
        except OSError:
            pass
        if voice.is_silent(data):
            st.warning("That recording was silent. Your browser may be using a different microphone (for "
                       "example an iPhone): click the microphone icon in the address bar, choose your "
                       "computer's microphone, and reload the page.")
        else:
            with st.spinner("Listening..."):
                try:
                    prompt = voice.transcribe(client, data) or None
                except openai.OpenAIError as e:
                    st.error(f"Couldn't transcribe the recording: {e}")
            if not prompt:
                st.warning("I didn't catch that. Try again, a little closer to the microphone.")

if prompt:
    start = len(messages)
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"), st.spinner("Thinking..."):
        failed = True
        try:
            reply = assistant.run_turn(client, assistant.model_name(st.secrets), messages, source)
            failed = False
        except openai.AuthenticationError:
            reply = "The OpenAI API key was rejected. Check the OPENAI_API_KEY secret."
        except openai.NotFoundError:
            reply = (f"The model '{assistant.model_name(st.secrets)}' isn't available to this key. "
                     "Set OPENAI_MODEL to a model your account can use.")
        except openai.RateLimitError:
            reply = "OpenAI's rate or spending limit was reached. Try again in a moment."
        except openai.APIConnectionError:
            reply = "Couldn't reach OpenAI. Check the internet connection and try again."
        except openai.APIStatusError as e:
            reply = f"OpenAI returned an error ({e.status_code}). Try again."
        except Exception as e:  # never show a traceback mid-conversation
            reply = f"Something went wrong on my side ({type(e).__name__}). Try that again."
        if messages[-1].get("content") != reply:  # errors are kept in the history too
            messages.append({"role": "assistant", "content": reply})
        if scripted is not None and demo.ensure(scripted, messages, start, failed, source):
            reply = messages[-1]["content"]  # the example always ends with its portfolio (services/demo.py)
        st.markdown(reply)
    if read_aloud and speech:
        with st.spinner("Speaking..."):
            try:
                # The opening paragraph only: the summary, without a minute of narration.
                st.session_state[_AUDIO] = voice.speak(reply.strip().split("\n\n")[0], **speech)
            except requests.RequestException as e:
                detail = getattr(getattr(e, "response", None), "text", "") or str(e)
                st.session_state[_HISTORY].append(
                    {"role": "assistant", "content": f"(Couldn't play the reply aloud: {detail[:200]})"})
    st.rerun()  # redraw so the other pages' figures, this history and the audio are up to date



@st.dialog("Terms")
def terms():
    """What happens to what the client says, and what the figures are (and aren't)."""
    for line in TERMS:
        ui.note(line)


with st.container(horizontal=True, horizontal_alignment="right", key="terms-row"):
    step = demo.next_step(profile.intake())
    if step is not None:  # sends the demo client's next line as a typed message (services/demo.py)
        st.button("Try an example", type="tertiary", key="assistant-example",
                  on_click=lambda: st.session_state.__setitem__(_SCRIPTED, step),
                  help="Sends an example client's message, as if typed.")
    if st.button("Terms", type="tertiary", key="assistant-terms"):
        terms()
