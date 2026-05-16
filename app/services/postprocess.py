# app/services/postprocess.py
"""
Post-processing utilities for transcript and summary:
- whitespace cleanup
- segment joining (optional speakers/timestamps)
- smart text chunking
- summary → bullet points

Semua fungsi ini "pure" (tanpa state/global), jadi aman dipakai di pipeline FastAPI.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Dict, Any


_SENT_SPLIT_RE = re.compile(
    r"(?<=[\.\?\!\u2026])\s+(?=[A-Z0-9\u00C0-\u024F\u1E00-\u1EFF])"
)  # pisah di ., ?, !, … lalu spasi + huruf/angka berikutnya

_WS_RE = re.compile(r"[ \t\u00A0]+")   # collapse spasi/tab
_NL_RE = re.compile(r"\n{3,}")         # collapse newline >2


def compact_whitespace(text: str) -> str:
    """
    Bersihkan spasi ganda, tab, dan newline berlebih.
    """
    if not text:
        return ""
    t = _WS_RE.sub(" ", text)
    t = _NL_RE.sub("\n\n", t)
    return t.strip()


def join_segments(
    segments: Iterable[Dict[str, Any]],
    include_speakers: bool = False,
    include_timestamps: bool = False,
    ts_decimals: int = 2,
) -> str:
    """
    Gabungkan segmen Whisper menjadi satu teks.
    - include_speakers: prefix 'SPK_1:' dsb bila tersedia pada segmen['speaker']
    - include_timestamps: sertakan [start–end] pada tiap segmen
    """
    parts: List[str] = []
    for s in segments:
        text = str(s.get("text", "") or "").strip()
        if not text:
            continue
        prefix = ""
        if include_speakers and s.get("speaker"):
            prefix += f"{s['speaker']}: "
        if include_timestamps:
            st = float(s.get("start", 0.0))
            ed = float(s.get("end", 0.0))
            prefix = f"[{st:.{ts_decimals}f}–{ed:.{ts_decimals}f}] " + prefix
        parts.append(prefix + text)
    return compact_whitespace("\n".join(parts))


def split_text_smart(text: str, max_chars: int) -> List[str]:
    """
    Pecah teks menjadi chunks yang panjangnya <= max_chars.
    Prioritas:
      1) Putus di batas paragraf kosong (dua newline)
      2) Putus di batas kalimat (regex tanda baca)
      3) Putus di spasi terdekat
      4) Jika terpaksa, hard cut

    Cocok untuk memberi input ke summarizer (BART) agar tidak terlalu panjang.
    """
    text = compact_whitespace(text)

    if len(text) <= max_chars:
        return [text]

    # 1) pecah paragraf besar
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buf = ""

    def flush_buf():
        nonlocal buf
        b = buf.strip()
        if b:
            chunks.append(b)
        buf = ""

    for p in paragraphs:
        if len(p) <= max_chars:
            # masih muat di satu chunk → dorong ke buffer
            tentative = (buf + " " + p).strip() if buf else p
            if len(tentative) <= max_chars:
                buf = tentative
                continue
            else:
                flush_buf()
                buf = p
                continue

        # 2) kalimat per kalimat
        sentences = _SENT_SPLIT_RE.split(p)
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            tentative = (buf + " " + s).strip() if buf else s
            if len(tentative) <= max_chars:
                buf = tentative
            else:
                if buf:
                    flush_buf()
                # 3) jika satu kalimat masih > max_chars → pecah di spasi
                if len(s) <= max_chars:
                    buf = s
                else:
                    # cari spasi mundur
                    start = 0
                    while start < len(s):
                        end = min(start + max_chars, len(s))
                        # mundur ke spasi terdekat
                        cut = s.rfind(" ", start, end)
                        if cut == -1 or cut <= start + int(max_chars * 0.6):
                            cut = end
                        chunks.append(s[start:cut].strip())
                        start = cut

    if buf:
        flush_buf()

    return chunks


def _normalize_sentence(s: str) -> str:
    s = s.strip()
    # hapus karakter bullet/garis
    s = re.sub(r"^[\-\*\u2022]+\s*", "", s)
    # collapse spasi
    s = _WS_RE.sub(" ", s)
    # hilangkan spasi sebelum tanda baca
    s = re.sub(r"\s+([,\.\!\?;:])", r"\1", s)
    # kapitalisasi awal kalimat (jika huruf latin)
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def summary_to_bullets(
    summary_text: str,
    max_bullets: int = 8,
    min_chars: int = 10,
) -> str:
    """
    Ubah ringkasan paragraf menjadi bullet points yang ringkas & bebas duplikasi.

    Heuristik:
    - split di batas kalimat
    - bersihkan kalimat kosong/terlalu pendek
    - buang duplikat (case-insensitive, tanpa tanda baca kecil)
    - pangkas sampai max_bullets
    """
    if not summary_text:
        return ""

    # pecah kalimat
    raw_sents = _SENT_SPLIT_RE.split(summary_text)
    # jika pemisah gagal (teks pendek/berantakan), fallback ke pemisah titik
    if len(raw_sents) <= 1:
        raw_sents = re.split(r"[\.!\?]\s+", summary_text)

    bullets: List[str] = []
    seen = set()

    for sent in raw_sents:
        s = _normalize_sentence(sent)
        if len(s) < min_chars:
            continue
        # dedup kasar (lowercase + tanpa spasi ganda)
        key = re.sub(r"[^\w\s]", "", s).lower()
        if key in seen:
            continue
        seen.add(key)
        bullets.append(s)
        if len(bullets) >= max_bullets:
            break

    # jika kosong, pakai satu baris ringkasan mentah yang dirapikan
    if not bullets:
        bullets = [_normalize_sentence(summary_text)]

    return "\n".join(f"- {b}" for b in bullets)


def safe_truncate(text: str, max_chars: int) -> str:
    """
    Potong teks agar tidak melebihi max_chars dengan memprioritaskan putus di spasi.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    if cut == -1 or cut < int(max_chars * 0.6):
        cut = max_chars
    return text[:cut].rstrip() + "…"
