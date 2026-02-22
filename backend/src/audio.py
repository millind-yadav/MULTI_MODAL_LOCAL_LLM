"""
audio.py — Speech-to-Text (Whisper) + Text-to-Speech (gTTS)
"""
import io
import tempfile
import asyncio
from pathlib import Path

import whisper
from gtts import gTTS

# pydub removed 'audioop' in Python 3.13 — import lazily so server still starts
try:
    from pydub import AudioSegment
    _PYDUB_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    _PYDUB_AVAILABLE = False
    AudioSegment = None  # type: ignore[assignment]

from .config import settings

# ── Whisper model singleton ───────────────────────────────────────────────────
_whisper_model = None

def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisper.load_model(settings.WHISPER_MODEL)
    return _whisper_model

# ── Sync helpers (run in thread pool) ────────────────────────────────────────

def _sync_transcribe(audio_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    model = _get_whisper_model()

    if _PYDUB_AVAILABLE:
        # Convert to wav for best whisper compatibility
        try:
            segment = AudioSegment.from_file(tmp_path)
        except Exception:
            segment = AudioSegment.from_file(tmp_path, format="webm")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_tmp:
            wav_path = wav_tmp.name
        segment.export(wav_path, format="wav")
        result = model.transcribe(wav_path, language=None)
    else:
        # Whisper uses ffmpeg internally and handles webm/ogg/mp4 natively
        result = model.transcribe(tmp_path, language=None)

    return result["text"].strip()

def _sync_tts(text: str, lang: str) -> bytes:
    tts = gTTS(text=text, lang=lang, slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()

# ── Public async functions ────────────────────────────────────────────────────

async def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/webm") -> str:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync_transcribe, audio_bytes)

async def synthesize_speech(text: str, lang: str = "en") -> bytes:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync_tts, text, lang)
