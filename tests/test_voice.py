"""Tests for speech in (Whisper) and out (ElevenLabs), with stand-ins for both services."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from services import assistant, voice  # noqa: E402


def test_plain_text_removes_formatting_and_cuts_at_a_sentence():
    md = "**Your portfolio** holds:\n- 78% stocks\n- [SPY](http://x) at 25%\n\n# Note"
    assert voice.plain_text(md) == "Your portfolio holds: 78% stocks SPY at 25% Note"
    long = "First sentence here. " * 200
    out = voice.plain_text(long, limit=100)
    assert len(out) <= 100 and out.endswith(".")


def test_transcribe_sends_the_recording_to_whisper():
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(text="  I'm 32 and I have 100k saved. ")

    client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    assert voice.transcribe(client, b"RIFF...") == "I'm 32 and I have 100k saved."
    assert sent["model"] == "whisper-1" and sent["file"][1] == b"RIFF..."


def test_speak_posts_plain_text_to_elevenlabs(monkeypatch):
    calls = {}

    class Response:
        content = b"mp3-bytes"

        def raise_for_status(self):
            pass

    def post(url, **kwargs):
        calls.update(url=url, **kwargs)
        return Response()

    monkeypatch.setattr(voice.requests, "post", post)
    assert voice.speak("**Hello** there.", "key123", voice_id="v1") == b"mp3-bytes"
    assert calls["url"].endswith("/v1") and calls["headers"]["xi-api-key"] == "key123"
    assert calls["json"]["text"] == "Hello there."


def test_elevenlabs_settings_need_a_key(monkeypatch, tmp_path):
    monkeypatch.setattr(assistant, "ENV_FILE", tmp_path / "none.env")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    assert voice.elevenlabs_settings({}) is None
    settings = voice.elevenlabs_settings({"ELEVENLABS_API_KEY": "k"})
    assert settings == {"api_key": "k", "voice_id": voice.DEFAULT_VOICE_ID, "model": voice.DEFAULT_TTS_MODEL}


def _wav(samples):
    import io
    import wave
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.astype("<i2").tobytes())
    return out.getvalue()


def test_silence_is_detected_and_quiet_speech_is_boosted():
    import numpy as np
    t = np.arange(16000) / 16000
    quiet = _wav(40 * np.sin(2 * np.pi * 220 * t))  # very soft tone
    silent = _wav(np.zeros(16000))
    assert voice.level_db(silent) < voice.SILENT_DB < voice.level_db(quiet)
    louder = voice.boost(quiet)
    assert voice.level_db(louder) > voice.level_db(quiet) + 30
    loud = _wav(30000 * np.sin(2 * np.pi * 220 * t))
    assert voice.boost(loud) == loud  # already loud: left alone
    assert voice.level_db(b"not a wav") is None and voice.boost(b"not a wav") == b"not a wav"
