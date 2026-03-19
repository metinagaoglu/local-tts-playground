"""
TTS HTTP Server
FastAPI tabanlı Text-to-Speech servisi.

Kullanım:
  source venv/bin/activate
  python server.py

Endpoints:
  GET  /                - API bilgisi
  GET  /voices          - Mevcut sesler
  POST /tts             - Metin → WAV
  GET  /tts?text=...    - Metin → WAV (GET ile)
"""

import io
import time

import scipy.io.wavfile
import soundfile as sf
import torch
import numpy as np
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel
from kokoro_onnx import Kokoro
from transformers import VitsModel, AutoTokenizer

app = FastAPI(title="Local TTS API", version="1.0.0")

# --- Model containers ---
models = {}


def get_kokoro():
    if "kokoro" not in models:
        models["kokoro"] = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
    return models["kokoro"]


def get_mms_tur():
    if "mms_tur" not in models:
        models["mms_tur_model"] = VitsModel.from_pretrained("facebook/mms-tts-tur")
        models["mms_tur_tokenizer"] = AutoTokenizer.from_pretrained("facebook/mms-tts-tur")
        models["mms_tur"] = True
    return models["mms_tur_model"], models["mms_tur_tokenizer"]


# --- Schemas ---
class TTSRequest(BaseModel):
    text: str
    voice: str = "af_heart"
    lang: str = "en-us"
    speed: float = 1.0


KOKORO_LANGS = {"en-us", "en-gb", "fr-fr", "es", "ja", "it", "hi", "pt-br"}
MMS_LANG = "tr"

KOKORO_VOICES = None


def get_kokoro_voices():
    global KOKORO_VOICES
    if KOKORO_VOICES is None:
        KOKORO_VOICES = sorted(get_kokoro().voices.keys())
    return KOKORO_VOICES


# --- Endpoints ---
@app.get("/")
def root():
    return {
        "service": "Local TTS API",
        "models": {
            "kokoro": {
                "languages": sorted(KOKORO_LANGS),
                "voices": "GET /voices for full list",
            },
            "mms-tts-tur": {
                "languages": ["tr"],
                "voices": ["default"],
            },
        },
        "usage": "POST /tts with {text, voice, lang, speed}",
    }


@app.get("/voices")
def voices():
    return {
        "kokoro": get_kokoro_voices(),
        "mms-tts-tur": ["default"],
    }


def generate_kokoro(text: str, voice: str, lang: str, speed: float) -> tuple[np.ndarray, int]:
    kokoro = get_kokoro()
    if voice not in kokoro.voices:
        raise HTTPException(404, f"Voice '{voice}' not found. GET /voices for list.")
    samples, sample_rate = kokoro.create(text, voice=voice, speed=speed, lang=lang)
    return samples, sample_rate


def generate_mms(text: str) -> tuple[np.ndarray, int]:
    model, tokenizer = get_mms_tur()
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs).waveform
    samples = output.squeeze().numpy()
    return samples, model.config.sampling_rate


def to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV")
    buf.seek(0)
    return buf.read()


def synthesize(text: str, voice: str, lang: str, speed: float) -> Response:
    if not text or not text.strip():
        raise HTTPException(400, "Text is required.")

    start = time.time()

    if lang == MMS_LANG:
        samples, sample_rate = generate_mms(text)
    elif lang in KOKORO_LANGS:
        samples, sample_rate = generate_kokoro(text, voice, lang, speed)
    else:
        raise HTTPException(
            400,
            f"Unsupported language '{lang}'. Supported: {sorted(KOKORO_LANGS | {MMS_LANG})}",
        )

    wav_bytes = to_wav_bytes(samples, sample_rate)
    elapsed = time.time() - start
    duration = len(samples) / sample_rate

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Audio-Duration": f"{duration:.2f}",
            "X-Generation-Time": f"{elapsed:.2f}",
            "Content-Disposition": "attachment; filename=speech.wav",
        },
    )


@app.post("/tts")
def tts_post(req: TTSRequest):
    return synthesize(req.text, req.voice, req.lang, req.speed)


@app.get("/tts")
def tts_get(
    text: str = Query(..., description="Text to synthesize"),
    voice: str = Query("af_heart", description="Voice name"),
    lang: str = Query("en-us", description="Language code"),
    speed: float = Query(1.0, ge=0.5, le=2.0, description="Speed multiplier"),
):
    return synthesize(text, voice, lang, speed)


if __name__ == "__main__":
    import uvicorn

    print("Loading models...")
    get_kokoro()
    get_mms_tur()
    print("Models loaded. Starting server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
