"""Assistant: a chat that collects the client's answers and explains the portfolio, by text or voice
(speech in with OpenAI Whisper, replies read aloud with ElevenLabs; services/voice.py).

The conversation logic and tools live in services/assistant.py; this page only draws the chat.
Answers recorded here are the same intake the Settings and Goals pages edit.
"""
import requests
import streamlit as st

from services import assistant, voice
from services.source import get_source
from ui import components as ui

_HISTORY = "assistant_messages"
_AUDIO = "assistant_reply_audio"
_HEARD = "assistant_last_recording"
GREETING = ("Hi, I'm the Stratos assistant. Tell me in your own words what you're investing for: "
            "for example your age, what you have saved, and what the money is for (a home, retirement, "
            "your children...). I'll ask about anything else I need.")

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

for m in messages:  # show only what was said, not the tool calls behind it
    if m["role"] in ("user", "assistant") and m.get("content") and not m.get("tool_calls"):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

if audio := st.session_state.pop(_AUDIO, None):  # the last reply, spoken (played once)
    st.audio(audio, format="audio/mpeg", autoplay=True)

import openai  # noqa: E402  (only needed once a key is set)

client = openai.OpenAI(api_key=key)
prompt = st.chat_input("Tell the assistant about your goals, or ask about your portfolio")
recording = st.audio_input("Or speak", key="assistant-mic", label_visibility="collapsed")
if recording is not None and not prompt:
    data = recording.getvalue()
    fingerprint = hash(data)
    if st.session_state.get(_HEARD) != fingerprint:  # each recording is used once
        st.session_state[_HEARD] = fingerprint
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
                    prompt = voice.transcribe(client, data)
                except openai.OpenAIError as e:
                    st.error(f"Couldn't transcribe the recording: {e}")
            if not prompt:
                st.warning("I didn't catch that. Try again, a little closer to the microphone.")

if prompt:
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"), st.spinner("Thinking..."):
        try:
            reply = assistant.run_turn(client, assistant.model_name(st.secrets), messages, get_source())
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
        if messages[-1].get("content") != reply:  # errors are kept in the history too
            messages.append({"role": "assistant", "content": reply})
        st.markdown(reply)
    if read_aloud and speech:
        with st.spinner("Speaking..."):
            try:
                st.session_state[_AUDIO] = voice.speak(reply, **speech)
            except requests.RequestException as e:
                detail = getattr(getattr(e, "response", None), "text", "") or str(e)
                st.session_state[_HISTORY].append(
                    {"role": "assistant", "content": f"(Couldn't play the reply aloud: {detail[:200]})"})
    st.rerun()  # redraw so the other pages' figures, this history and the audio are up to date

ui.note("What you type or say is sent to OpenAI (and, when replies are read aloud, to ElevenLabs). Results "
        "are model estimates and backtests, not guarantees, and this is a student project, not financial advice.")
