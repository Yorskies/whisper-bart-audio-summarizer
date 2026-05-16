# app/services/asr.py
"""
ASR with Faster-Whisper (ctranslate2 backend)
- Memuat model sekali (lazy) sesuai konfigurasi di app.config.settings
- Transkripsi WAV 16 kHz mono (hasil dari services.audio)
- Mengembalikan daftar segmen + info bahasa/probabilitas

Return format:
segments = [
    {"start": float, "end": float, "text": str}
]
meta = {
    "language": "id" | "en" | ...,
    "language_probability": float,
    "duration": float,
    "model": str,
    "compute_type": str,
    "device": "cuda" | "cpu"
}
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from faster_whisper import WhisperModel
from app.config import settings

# -----------------------------------------------------------------------------
# Global state (lazy-loaded)
# -----------------------------------------------------------------------------
_ASR_MODEL: Optional[WhisperModel] = None
_ASR_DEVICE: Optional[str] = None
_ASR_COMPUTE_TYPE: Optional[str] = None
_ASR_NAME: Optional[str] = None


def _choose_device() -> str:
    dev = (settings.DEVICE or "cuda").lower()
    return "cuda" if dev == "cuda" else "cpu"


def _candidate_compute_types(pref: Optional[str]) -> List[str]:
    chain: List[str] = []
    if pref:
        chain.append(pref)
    for ct in ["int8_float16", "int8", "float16", "float32"]:
        if ct not in chain:
            chain.append(ct)
    return chain


def _parse_suppress_tokens(raw: Optional[str]):
    """
    .env -> tipe yang valid untuk faster-whisper:
    - None / "" / "default" -> None
    - "-1"                  -> [-1]
    - "none"                -> []
    - "0,1,2,50256"         -> [0,1,2,50256]
    """
    if raw is None:
        return None
    s = raw.strip().lower()
    if s == "" or s == "default":
        return None
    if s == "-1":
        return [-1]
    if s == "none":
        return []
    try:
        return [int(x) for x in s.split(",") if x.strip() != ""]
    except Exception:
        return None


def _parse_patience(raw: Optional[str]) -> float:
    """
    Patience harus > 0. Default 1.0.
    """
    if raw is None:
        return 1.0
    try:
        val = float(str(raw).strip())
        if val <= 0:
            return 1.0
        return val
    except Exception:
        return 1.0


def _load_asr_model() -> Tuple[WhisperModel, str, str]:
    global _ASR_MODEL, _ASR_DEVICE, _ASR_COMPUTE_TYPE, _ASR_NAME
    if _ASR_MODEL is not None:
        return _ASR_MODEL, _ASR_DEVICE, _ASR_COMPUTE_TYPE  # type: ignore[return-value]

    model_name_or_path = settings.WHISPER_MODEL
    device = _choose_device()
    cpu_threads = int(os.environ.get("ASR_CPU_THREADS", "4")) if device == "cpu" else 0

    last_err = None
    for ct in _candidate_compute_types(settings.WHISPER_COMPUTE_TYPE):
        try:
            m = WhisperModel(
                model_name_or_path,
                device=device,
                compute_type=ct,
                cpu_threads=cpu_threads if device == "cpu" else 0,
                num_workers=1,
                download_root=os.environ.get("CT2_CACHE_DIR") or None,
                local_files_only=False,
            )
            _ASR_MODEL = m
            _ASR_DEVICE = device
            _ASR_COMPUTE_TYPE = ct
            _ASR_NAME = model_name_or_path
            print(f"[ASR] Loaded Faster-Whisper model='{model_name_or_path}' device={device} compute_type={ct}")
            return m, device, ct
        except Exception as e:
            last_err = e
            print(f"[ASR] Failed loading compute_type={ct}: {e}")

    raise RuntimeError(
        f"Gagal memuat Faster-Whisper '{model_name_or_path}' pada device='{device}'. Terakhir error: {last_err}"
    )


def transcribe(wav_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    model, device, compute_type = _load_asr_model()

    # language: auto vs manual dari .env
    language = None
    if not settings.whisper_should_autodetect_lang:
        language = (settings.WHISPER_LANGUAGE or None) or None

    suppress = _parse_suppress_tokens(getattr(settings, "WHISPER_SUPPRESS_TOKENS", None))
    patience = _parse_patience(getattr(settings, "WHISPER_PATIENCE", None))

    # Panggilan utama
    segments_iter, info = model.transcribe(
        wav_path,
        language=language,
        task="transcribe",
        beam_size=max(1, int(settings.WHISPER_BEAM_SIZE)),
        vad_filter=False,
        best_of=1,
        patience=patience,                     # <-- WAJIB > 0
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        temperature=[0.0, 0.2, 0.4, 0.6],
        suppress_tokens=suppress,
    )

    segments: List[Dict[str, Any]] = []
    for seg in segments_iter:
        text = (seg.text or "").strip()
        if not text:
            continue
        segments.append({"start": float(seg.start), "end": float(seg.end), "text": text})

    meta: Dict[str, Any] = {
        "language": getattr(info, "language", None),
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
        "duration": float(getattr(info, "duration", 0.0) or 0.0),
        "model": _ASR_NAME,
        "compute_type": compute_type,
        "device": device,
    }

    # Fallback jika kosong
    if not segments:
        segments_iter, info2 = model.transcribe(
            wav_path,
            language=language,
            task="transcribe",
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            temperature=[0.6, 0.8, 1.0],
            suppress_tokens=suppress,
            patience=patience,                 # tetap valid
        )
        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            segments.append({"start": float(seg.start), "end": float(seg.end), "text": text})
        if getattr(info2, "language", None):
            meta["language"] = info2.language
            meta["language_probability"] = float(getattr(info2, "language_probability", 0.0) or 0.0)
            meta["duration"] = float(getattr(info2, "duration", 0.0) or 0.0)

    return segments, meta
