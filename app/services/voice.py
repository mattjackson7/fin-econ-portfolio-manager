"""Talking to the assistant: speech to text with OpenAI Whisper, text to speech with ElevenLabs.

    text = transcribe(openai_client, wav_bytes)           # what the client said
    mp3 = speak(reply, elevenlabs_key)                     # the assistant's reply, spoken

Keys and choices come from Streamlit secrets, the environment or the repo's .env file (the same
lookup as the assistant): OPENAI_API_KEY for Whisper; ELEVENLABS_API_KEY for speech, with optional
ELEVENLABS_VOICE_ID and ELEVENLABS_MODEL. Without an ElevenLabs key the chat still listens; it just
doesn't speak.
"""
from __future__ import annotations

import io
import re
import tempfile
import wave
from pathlib import Path

import numpy as np
import requests

from services.assistant import _setting

WHISPER_MODEL = "whisper-1"
ELEVENLABS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
DEFAULT_VOICE_ID = "EXAVITQu4vr4xnSDxMaL"  # "Sarah", a standard voice that works on the free plan
DEFAULT_TTS_MODEL = "eleven_turbo_v2_5"  # fast and lower cost
MAX_SPOKEN_CHARS = 1500  # long replies are cut at a sentence end to keep speech short and cheap
SILENT_DB = -70.0  # quieter than this (average level, dB below full scale) is silence, e.g. a disconnected mic;
# soft speech is around -55 to -35 and is boosted, not rejected
TARGET_PEAK_DB = -3.0  # quiet recordings are boosted so their loudest moment reaches this level
LANGUAGE = "en"
# Words Whisper should expect, so financial terms are spelled correctly.
VOCABULARY = ("Retirement, savings, investments, portfolio, ETF, down payment, mortgage, ESG, stocks, bonds, "
              "Federal Reserve, interest rates, risk tolerance, per month, per year.")


DEBUG_FILE = Path(tempfile.gettempdir()) / "stratos-last-recording.wav"  # last recording, for diagnosing mics


def is_silent(audio: bytes) -> bool:
    """Takes WAV bytes; True only if the recording is digital silence (every sample within 4 of
    zero out of 32,767), which is what an unavailable microphone produces. Quiet speech is not
    silent: it is boosted and transcribed."""
    samples = _samples(audio)
    return samples is not None and samples.size > 0 and int(np.abs(samples.astype(np.int32)).max()) <= 4


def describe_recording(audio: bytes) -> dict:
    """Takes recorded audio; returns its format and loudness, for troubleshooting."""
    info = {"bytes": len(audio), "starts_with": audio[:4].decode("latin-1")}
    try:
        with wave.open(io.BytesIO(audio)) as w:
            info.update(channels=w.getnchannels(), bits=8 * w.getsampwidth(), rate=w.getframerate(),
                        seconds=round(w.getnframes() / max(w.getframerate(), 1), 2))
    except (wave.Error, EOFError) as e:
        info["wav_error"] = str(e)
    samples = _samples(audio)
    if samples is not None and samples.size:
        info.update(peak=int(np.abs(samples.astype(np.int32)).max()), level_db=round(level_db(audio), 1))
    return info


def level_db(audio: bytes) -> float | None:
    """Takes WAV bytes; returns the recording's average loudness in dB below full scale (0 is the
    loudest possible, -60 is near silence), or None if it isn't 16-bit PCM WAV."""
    samples = _samples(audio)
    if samples is None or samples.size == 0:
        return None
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) / 32768
    return 20 * np.log10(max(rms, 1e-10))


def _samples(audio: bytes):
    try:
        with wave.open(io.BytesIO(audio)) as w:
            if w.getsampwidth() != 2:
                return None
            return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    except (wave.Error, EOFError):
        return None


def boost(audio: bytes, target_peak_db: float = TARGET_PEAK_DB) -> bytes:
    """Takes WAV bytes; returns them with quiet speech amplified so the loudest moment reaches
    target_peak_db (never made quieter). Non-WAV input is returned unchanged."""
    samples = _samples(audio)
    if samples is None or samples.size == 0:
        return audio
    peak = int(np.abs(samples.astype(np.int32)).max())
    if peak == 0:
        return audio
    gain = (32767 * 10 ** (target_peak_db / 20)) / peak
    if gain <= 1:
        return audio
    louder = np.clip(samples.astype(np.float64) * gain, -32768, 32767).astype("<i2")
    with wave.open(io.BytesIO(audio)) as src:  # copy the format, not the length (some headers leave it unset)
        channels, width, rate = src.getnchannels(), src.getsampwidth(), src.getframerate()
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(width)
        dst.setframerate(rate)
        dst.writeframes(louder.tobytes())
    return out.getvalue()


def transcribe(client, audio: bytes, model: str = WHISPER_MODEL, filename: str = "speech.wav") -> str:
    """Takes an OpenAI client and recorded audio (e.g. WAV bytes from st.audio_input); returns the
    transcribed text. Quiet recordings are boosted first, and Whisper is told the language and the
    financial words to expect."""
    result = client.audio.transcriptions.create(model=model, file=(filename, boost(audio)),
                                                language=LANGUAGE, prompt=VOCABULARY)
    return (result.text or "").strip()


def plain_text(markdown: str, limit: int = MAX_SPOKEN_CHARS) -> str:
    """Takes a reply in Markdown; returns text suitable for reading aloud: formatting marks
    removed, and cut at the last sentence end before `limit` characters."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown)  # links -> their text
    text = re.sub(r"[*_`#>|]", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)  # bullet marks
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[: end + 1] if end > 0 else cut


def speak(text: str, api_key: str, voice_id: str = DEFAULT_VOICE_ID, model: str = DEFAULT_TTS_MODEL,
          timeout: float = 60) -> bytes:
    """Takes reply text and an ElevenLabs key; returns MP3 audio of it spoken. Raises
    requests.HTTPError with ElevenLabs' message if the request fails."""
    response = requests.post(
        ELEVENLABS_URL.format(voice_id=voice_id),
        params={"output_format": "mp3_44100_128"},
        headers={"xi-api-key": api_key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
        json={"text": plain_text(text), "model_id": model},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.content


def elevenlabs_settings(secrets=None) -> dict | None:
    """Returns {"api_key", "voice_id", "model"} for ElevenLabs, or None if there is no key."""
    key = _setting("ELEVENLABS_API_KEY", secrets, None)
    if not key:
        return None
    return {"api_key": key, "voice_id": _setting("ELEVENLABS_VOICE_ID", secrets, None) or DEFAULT_VOICE_ID,
            "model": _setting("ELEVENLABS_MODEL", secrets, None) or DEFAULT_TTS_MODEL}
