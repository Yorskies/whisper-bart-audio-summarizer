# app/main.py
import os
import time
import tempfile
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request

from app.config import settings
from app.services.audio import preprocess_audio_to_wav, apply_silero_vad
from app.services.asr import transcribe
from app.services.summarizer import summarize
from app.services.postprocess import summary_to_bullets

# Diarization (opsional; fallback)
try:
    from app.services.diarization import build_diarizer, assign_speakers_to_whisper
    _HAS_DIAR = True
except Exception as _e:
    print(f"[WARN] Diarization module unavailable: {_e}")
    _HAS_DIAR = False

# ------------------------------------------------------------------------------------
# App & static
# ------------------------------------------------------------------------------------
app = FastAPI(title="TF_Bart_Infer — Whisper + VAD + (Diar) + BART + (LLM Refiner)")

static_dir = os.path.join("app", "static")
templates_dir = os.path.join("app", "templates")

if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=templates_dir)

# ------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------
def _normalize_segments(segments: List[Any]) -> List[Dict[str, Any]]:
    """
    Pastikan format segmen seragam:
    {start: float, end: float, text: str, speaker: str (optional)}
    Mendukung input object (punya attr .start/.end/.text) atau dict.
    """
    out = []
    for s in segments:
        if isinstance(s, dict):
            start = float(s.get("start", 0.0))
            end = float(s.get("end", 0.0))
            text = str(s.get("text", ""))
            speaker = s.get("speaker")
        else:
            # object with attributes
            start = float(getattr(s, "start", 0.0))
            end = float(getattr(s, "end", 0.0))
            text = str(getattr(s, "text", ""))
            speaker = getattr(s, "speaker", None)
        out.append({
            "start": start,
            "end": end,
            "text": text,
            **({"speaker": speaker} if speaker else {})
        })
    return out


def _pipeline_on_path(src_path: str) -> Dict[str, Any]:
    """
    Jalankan pipeline end-to-end dan kembalikan payload untuk template/JSON.
    """
    t0 = time.perf_counter()
    timings: Dict[str, float] = {}

    os.makedirs(settings.TEMP_AUDIO_DIR, exist_ok=True)

    # 1) Preprocess → WAV 16k mono + normalize
    wav_pre = preprocess_audio_to_wav(src_path, settings.TEMP_AUDIO_DIR, target_sr=settings.VAD_SR)
    timings["preprocess_sec"] = time.perf_counter() - t0

    # 2) VAD (opsional)
    t1 = time.perf_counter()
    wav_for_asr = wav_pre
    if settings.VAD_ENABLED:
        wav_for_asr = apply_silero_vad(wav_pre, sr=settings.VAD_SR)
    timings["vad_sec"] = time.perf_counter() - t1

    # 3) ASR (Faster-Whisper)
    t2 = time.perf_counter()
    segments, meta = transcribe(wav_for_asr)
    lang = (meta or {}).get("language", "id")
    segments = _normalize_segments(segments)
    timings["asr_sec"] = time.perf_counter() - t2

    # 4) Diarization (opsional) → label speaker pada segmen Whisper
    diar_table: Optional[List[Dict[str, Any]]] = None
    if settings.DIARIZATION_ENABLED and _HAS_DIAR:
        t3 = time.perf_counter()
        try:
            diarizer = build_diarizer(
                sample_rate=settings.VAD_SR,
                max_speakers=settings.DIAR_MAX_SPEAKERS,
                frame_sec=settings.DIAR_FRAME_SEC,
                hop_sec=settings.DIAR_HOP_SEC,
                energy_gate_db=settings.DIAR_ENERGY_GATE_DB
            )
            diar_table, segments = assign_speakers_to_whisper(
                wav_path=wav_pre,            # pakai pre-VAD agar perubahan speaker tidak hilang
                whisper_segments=segments,
                diarizer=diarizer
            )
        except Exception as e:
            print(f"[WARN] Diarization failed: {e}")
            diar_table = None
        timings["diar_sec"] = time.perf_counter() - t3

    # 5) Summarize (BART → opsional LLM refiner di dalam summarize())
    t4 = time.perf_counter()
    final_summary = summarize(segments, lang_code=lang)
    timings["summarize_sec"] = time.perf_counter() - t4

    # 6) Bullet points
    bullets = summary_to_bullets(final_summary)

    timings["total_sec"] = time.perf_counter() - t0

    return {
        "lang": lang,
        "segments": segments,
        "summary_raw": final_summary,
        "summary_bullets": bullets,
        "diarization": diar_table,
        "timings": timings,
        "paths": {
            "src": src_path,
            "wav_pre": wav_pre,
            "wav_asr": wav_for_asr
        }
    }

# ------------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/healthz")
def healthz():
    return PlainTextResponse("ok")


@app.post("/upload-audio/", response_class=HTMLResponse)
async def upload_audio(request: Request, file: UploadFile = File(...)):
    # simpan file tmp (pertahankan ekstensi jika ada)
    suffix = "." + (file.filename.split(".")[-1] if "." in file.filename else "wav")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        src_path = tmp.name

    payload = _pipeline_on_path(src_path)

    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "lang": payload["lang"],
            "segments": payload["segments"],
            "summary_raw": payload["summary_raw"],
            "summary_bullets": payload["summary_bullets"],
            "diar": payload["diarization"],
            "timings": payload["timings"],
        },
    )


@app.post("/record-audio/", response_class=HTMLResponse)
async def record_audio(request: Request, audio_data: UploadFile = File(...)):
    # expect WAV blob dari frontend
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await audio_data.read())
        src_path = tmp.name

    payload = _pipeline_on_path(src_path)

    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "lang": payload["lang"],
            "segments": payload["segments"],
            "summary_raw": payload["summary_raw"],
            "summary_bullets": payload["summary_bullets"],
            "diar": payload["diarization"],
            "timings": payload["timings"],
        },
    )


@app.post("/api/process", response_class=JSONResponse)
async def api_process(file: UploadFile = File(...)):
    """Endpoint JSON (tanpa UI) untuk integrasi pihak lain."""
    suffix = "." + (file.filename.split(".")[-1] if "." in file.filename else "wav")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        src_path = tmp.name

    payload = _pipeline_on_path(src_path)
    return JSONResponse(
        {
            "language": payload["lang"],
            "segments": payload["segments"],
            "summary": payload["summary_raw"],
            "bullets": payload["summary_bullets"],
            "diarization": payload["diarization"],
            "timings": payload["timings"],
        }
    )
