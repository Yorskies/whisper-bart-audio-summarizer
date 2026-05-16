# app/services/summarizer.py
"""
Summarization service (BART + optional LLM refiner via llama.cpp):
- Pilih model English / Indonesian berdasar language code.
- Lazy-load Hugging Face pipelines agar cepat untuk request berikutnya.
- Chunking teks panjang dan menggabungkan ringkasan per-chunk.
- (Opsional) Memoles hasil BART dengan LLM (Mistral 7B via llama.cpp) untuk
  memperbaiki tata bahasa & mengurangi repetisi tanpa menambah fakta.

API:
    summarize(segments: List[Dict], lang_code: str = "id") -> str
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

from app.config import settings
from app.services.postprocess import (
    compact_whitespace,
    split_text_smart,
)

# Refiner LLM (llama.cpp) — opsional, aman jika tidak terpasang
try:
    from app.services.llm_refiner_llamacpp import (
        llm_available,
        refine_summary_with_llm,
    )

    _HAS_LLM_REFINER = True
except Exception:
    _HAS_LLM_REFINER = False


# --------------------------------------------------------------------
# Global cache of pipelines
# --------------------------------------------------------------------
_SUM_PIPE: Dict[str, Any] = {}  # {"en": pipeline, "id": pipeline}


def _device_index() -> int:
    """Return pipeline device index: 0 for CUDA else -1 (CPU)."""
    if (settings.DEVICE or "").lower() == "cuda" and torch.cuda.is_available():
        return 0
    return -1


def _resolve_model_path(path_or_id: Optional[str], fallback_id: str) -> Tuple[str, bool]:
    """
    Normalisasi input menjadi (resolved, is_local_dir).
    - Jika `path_or_id` adalah folder lokal yang ada → kembalikan path ABS POSIX + True
    - Jika tidak → kembalikan (path_or_id atau fallback_id) + False (dianggap HF repo id)
    """
    if path_or_id:
        p = Path(path_or_id).expanduser().resolve()
        if p.exists() and p.is_dir():
            # gunakan path POSIX agar HF tidak salah mengira ini repo id
            return (p.as_posix(), True)
        else:
            # kemungkinan user memang memberi HF repo id
            return (path_or_id, False)
    return (fallback_id, False)


def _load_pipeline(lang: str) -> Any:
    """
    Load summarization pipeline untuk bahasa tertentu (en/id) dengan fallback.
    Cache di memori untuk panggilan berikutnya.
    """
    if lang in _SUM_PIPE:
        return _SUM_PIPE[lang]

    device = _device_index()

    if lang == "en":
        model_id, is_local = _resolve_model_path(settings.MODEL_EN_PATH, "facebook/bart-large-xsum")
    else:
        # default ke ID; ganti dengan path lokal jika sudah unduh model Indo
        model_id, is_local = _resolve_model_path(
            settings.MODEL_ID_PATH, "cahya/bart-large-xsum-indonesian"
        )

    def build(pipe_device: int):
        local_only = True if is_local else False
        print(f"[SUM] Loading {'local' if is_local else 'hub'} model: {model_id} (device={pipe_device})")
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, local_files_only=local_only)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=local_only)
        return pipeline(
            "summarization",
            model=mdl,
            tokenizer=tok,
            device=pipe_device,
            framework="pt",
        )

    # coba sesuai device preferensi
    try:
        pipe = build(device)
    except Exception as e:
        # fallback CPU
        print(f"[SUM] gagal load di device={device}: {e} -> fallback CPU")
        pipe = build(-1)

    _SUM_PIPE[lang] = pipe
    return pipe


def _choose_lang_key(lang_code: Optional[str]) -> str:
    """
    Map kode bahasa ke 'en' / 'id'.
    """
    if not lang_code:
        return "id"
    lc = lang_code.lower()
    if lc.startswith("en"):
        return "en"
    # Bahasa serumpun bisa diarahkan ke ID model
    if any(lc.startswith(x) for x in ["id", "ms", "in"]):
        return "id"
    # default aman
    return "id"


def _extract_text_from_segment(seg: Any) -> str:
    """
    Ambil teks dari segmen.
    - Mendukung dict {"text": ...} atau object dengan atribut .text
    """
    if isinstance(seg, dict):
        return str(seg.get("text", "") or "").strip()
    return str(getattr(seg, "text", "") or "").strip()


def _flatten_segments(segments: List[Any]) -> str:
    """
    Gabungkan teks dari daftar segmen (abaikan field speaker/timestamp).
    """
    parts: List[str] = []
    for s in segments:
        t = _extract_text_from_segment(s)
        if t:
            parts.append(t)
    return compact_whitespace(" ".join(parts))


def _clean_summary(text: str) -> str:
    """
    Heuristik kecil untuk merapikan output BART yang kadang noisy:
    - collapse spasi
    - potong di akhir kalimat terakhir yang valid jika ada potongan aneh
    - jaga agar tidak terlalu pendek
    """
    s = compact_whitespace(text)
    # potong di akhir kalimat terakhir yang valid jika ada potongan aneh
    for ender in [".", "!", "?", "…"]:
        if s.count(ender) >= 1:
            last = s.rfind(ender)
            if last >= 40 and last >= len(s) * 0.5:
                s = s[: last + 1]
                break
    # hindari ringkasan super pendek tanpa arti
    if len(s) < max(24, int(settings.MIN_SUMMARY_LEN)):
        return text.strip()
    return s.strip()


def _build_transcript_context(segments: List[Any], max_chars: int = 4000) -> str:
    """
    Buat cuplikan transkrip untuk konteks LLM refiner (opsional).
    Dipotong agar pas ke konteks LLM.
    """
    txt = _flatten_segments(segments)
    if len(txt) <= max_chars:
        return txt
    head = txt[: max_chars // 2]
    tail = txt[-max_chars // 2 :]
    return head + "\n...\n" + tail


def summarize(segments: List[Any], lang_code: Optional[str] = "id") -> str:
    """
    Ringkas daftar segmen whisper menjadi satu ringkasan.
    - Pilih model berdasar `lang_code`
    - Chunking teks input sesuai settings.MAX_CHUNK_CHARS
    - Decoding pakai beam search & no_repeat_ngram_size=3 (mengurangi repetisi)
    - (Opsional) Refine dengan LLM (llama.cpp) jika tersedia & diaktifkan
    """
    lang_key = _choose_lang_key(lang_code)
    pipe = _load_pipeline(lang_key)

    # panjang target
    max_len = int(settings.EN_SUMMARY_MAXLEN if lang_key == "en" else settings.ID_SUMMARY_MAXLEN)
    min_len = int(settings.MIN_SUMMARY_LEN)
    beams = int(settings.DECODE_BEAMS)

    # gabungkan segmen → teks panjang
    raw_text = _flatten_segments(segments)
    if not raw_text:
        return ""

    # pecah jadi potongan aman
    chunks = split_text_smart(raw_text, max_chars=int(settings.MAX_CHUNK_CHARS))
    summaries: List[str] = []

    # generate per chunk
    for ch in chunks:
        ch = ch.strip()
        if not ch:
            continue
        try:
            out = pipe(
                ch,
                max_length=max_len,
                min_length=min_len,
                do_sample=False,
                num_beams=max(1, beams),
                no_repeat_ngram_size=3,
                clean_up_tokenization_spaces=True,
                truncation=True,
            )
            txt = out[0]["summary_text"]
            summaries.append(_clean_summary(txt))
        except Exception as e:  # noqa: BLE001
            print(f"[SUM] gagal meringkas chunk (len={len(ch)}): {e}")
            # fallback super ringkas: ambil awal teks chunk
            summaries.append(ch[: max_len * 8])

    draft = compact_whitespace(" ".join(summaries))
    draft = _clean_summary(draft)

    # ====== OPTIONAL: LLM refiner (llama.cpp) ======
    use_llm = (
        _HAS_LLM_REFINER
        and getattr(settings, "LLM_REFINER_ENABLED", True)
        and llm_available()
    )
    if use_llm:
        try:
            transcript_ctx = _build_transcript_context(segments, max_chars=4000)
            refined = refine_summary_with_llm(
                draft_summary=draft,
                transcript_text=transcript_ctx,
                lang=lang_code or "id",
            )
            if refined and len(refined.strip()) >= min_len:
                return _clean_summary(refined)
        except Exception as e:
            print(f"[SUM] Refiner LLM gagal: {e}")

    return draft
