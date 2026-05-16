# app/services/llm_refiner_llamacpp.py
"""
LLM Refiner (llama.cpp backend)
- Memoles ringkasan BART: perbaiki tata bahasa, buang repetisi, rapikan struktur.
- Opsional: gunakan cuplikan transkrip sebagai konteks agar tidak halu.
- Aman dipakai opsional: jika tidak aktif / model tidak ada -> return draft apa adanya.

Cara pakai dari summarizer.py (contoh):
    from app.services.llm_refiner_llamacpp import refine_summary_with_llm, llm_available

    if llm_available():
        summary = refine_summary_with_llm(draft_summary, transcript_text=optional_text, lang="id")
"""

from __future__ import annotations
import os
import threading
from typing import Optional

try:
    # llama-cpp-python >=0.2.x
    from llama_cpp import Llama
    _HAS_LLAMA = True
except Exception:
    _HAS_LLAMA = False

# Coba tarik konfigurasi dari settings jika modul config ada
try:
    from app.config import settings  # type: ignore
except Exception:
    settings = None  # graceful fallback


# ====== Konfigurasi & fallback ======
def _get_env(name: str, default=None):
    return os.getenv(name, default)

def _bool_env(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}

LLM_ENABLED_DEFAULT = True
LLM_MODEL_PATH_DEFAULT = _get_env(
    "LLAMA_CPP_MODEL_PATH",
    # fallback default (silakan ganti sesuai letak file kamu)
    "models/mistral-7b-instruct-v0.2/mistral-7b-instruct-v0.2.Q5_K_M.gguf",
)
LLM_CTX_DEFAULT = int(_get_env("LLM_CTX", "4096"))
LLM_MAX_TOKENS_DEFAULT = int(_get_env("LLM_MAX_TOKENS", "256"))
LLM_TEMP_DEFAULT = float(_get_env("LLM_TEMPERATURE", "0.2"))
LLM_TOP_P_DEFAULT = float(_get_env("LLM_TOP_P", "0.9"))
LLM_TOP_K_DEFAULT = int(_get_env("LLM_TOP_K", "40"))
LLM_SEED_DEFAULT = int(_get_env("LLM_SEED", "42"))
LLM_N_GPU_LAYERS_DEFAULT = int(_get_env("LLM_N_GPU_LAYERS", "-1"))  # -1 = auto GPU penuh
LLM_N_THREADS_DEFAULT = int(_get_env("LLM_N_THREADS", str(max(1, (os.cpu_count() or 4) // 2))))
LLM_LOW_VRAM_DEFAULT = _bool_env("LLM_LOW_VRAM", True)  # aktifkan untuk VRAM 6GB
LLM_MMLOCK_DEFAULT = _bool_env("LLM_MLOCK", False)      # kunci di RAM (opsional)
LLM_MMAP_DEFAULT = _bool_env("LLM_MMAP", True)          # mmap file untuk startup cepat

def _cfg_enabled() -> bool:
    if settings and hasattr(settings, "LLM_REFINER_ENABLED"):
        return bool(getattr(settings, "LLM_REFINER_ENABLED"))
    return _bool_env("LLM_REFINER_ENABLED", LLM_ENABLED_DEFAULT)

def _cfg_model_path() -> str:
    if settings and hasattr(settings, "LLAMA_CPP_MODEL_PATH"):
        return str(getattr(settings, "LLAMA_CPP_MODEL_PATH"))
    return LLM_MODEL_PATH_DEFAULT

def _cfg_ctx() -> int:
    if settings and hasattr(settings, "LLM_CTX"):
        return int(getattr(settings, "LLM_CTX"))
    return LLM_CTX_DEFAULT

def _cfg_max_tokens() -> int:
    if settings and hasattr(settings, "LLM_MAX_TOKENS"):
        return int(getattr(settings, "LLM_MAX_TOKENS"))
    return LLM_MAX_TOKENS_DEFAULT

def _cfg_temp() -> float:
    if settings and hasattr(settings, "LLM_TEMPERATURE"):
        return float(getattr(settings, "LLM_TEMPERATURE"))
    return LLM_TEMP_DEFAULT

def _cfg_top_p() -> float:
    if settings and hasattr(settings, "LLM_TOP_P"):
        return float(getattr(settings, "LLM_TOP_P"))
    return LLM_TOP_P_DEFAULT

def _cfg_top_k() -> int:
    if settings and hasattr(settings, "LLM_TOP_K"):
        return int(getattr(settings, "LLM_TOP_K"))
    return LLM_TOP_K_DEFAULT

def _cfg_seed() -> int:
    if settings and hasattr(settings, "LLM_SEED"):
        return int(getattr(settings, "LLM_SEED"))
    return LLM_SEED_DEFAULT

def _cfg_n_gpu_layers() -> int:
    if settings and hasattr(settings, "LLM_N_GPU_LAYERS"):
        return int(getattr(settings, "LLM_N_GPU_LAYERS"))
    return LLM_N_GPU_LAYERS_DEFAULT

def _cfg_n_threads() -> int:
    if settings and hasattr(settings, "LLM_N_THREADS"):
        return int(getattr(settings, "LLM_N_THREADS"))
    return LLM_N_THREADS_DEFAULT

def _cfg_low_vram() -> bool:
    if settings and hasattr(settings, "LLM_LOW_VRAM"):
        return bool(getattr(settings, "LLM_LOW_VRAM"))
    return LLM_LOW_VRAM_DEFAULT

def _cfg_mlock() -> bool:
    if settings and hasattr(settings, "LLM_MLOCK"):
        return bool(getattr(settings, "LLM_MLOCK"))
    return LLM_MMLOCK_DEFAULT

def _cfg_mmap() -> bool:
    if settings and hasattr(settings, "LLM_MMAP"):
        return bool(getattr(settings, "LLM_MMAP"))
    return LLM_MMAP_DEFAULT


# ====== Singleton Llama instance (thread-safe) ======
_LLM_LOCK = threading.Lock()
_LLM_INSTANCE: Optional["Llama"] = None
_LLM_TRIED_INIT = False

def _init_llm() -> Optional["Llama"]:
    """Lazy init Llama; return None jika gagal."""
    global _LLM_INSTANCE, _LLM_TRIED_INIT

    if not _HAS_LLAMA:
        return None
    if _LLM_INSTANCE is not None:
        return _LLM_INSTANCE
    if _LLM_TRIED_INIT:
        return _LLM_INSTANCE

    with _LLM_LOCK:
        if _LLM_INSTANCE is not None:
            return _LLM_INSTANCE
        _LLM_TRIED_INIT = True

        if not _cfg_enabled():
            return None

        model_path = _cfg_model_path()
        if not os.path.isfile(model_path):
            # tidak ditemukan -> nonaktifkan refiner sampai ada model
            return None

        try:
            _LLM_INSTANCE = Llama(
                model_path=model_path,
                n_ctx=_cfg_ctx(),
                seed=_cfg_seed(),
                n_threads=_cfg_n_threads(),
                n_gpu_layers=_cfg_n_gpu_layers(),  # set -1 untuk auto GPU penuh (butuh VRAM)
                logits_all=False,
                vocab_only=False,
                use_mmap=_cfg_mmap(),
                use_mlock=_cfg_mlock(),
                low_vram=_cfg_low_vram(),
                # kamu bisa tambahkan "flash_attn" jika build mendukung
            )
        except Exception:
            _LLM_INSTANCE = None
        return _LLM_INSTANCE

def llm_available() -> bool:
    """Apakah LLM refiner siap dipakai?"""
    if not _HAS_LLAMA:
        return False
    return _init_llm() is not None


# ====== Prompt builder ======
def _build_system_prompt(lang: str) -> str:
    if (lang or "").lower().startswith(("id", "in")):
        return (
            "Anda adalah editor ringkasan yang sangat teliti. "
            "Tugas Anda: MEMPERBAIKI ringkasan draf agar ringkas, jelas, dan akurat, "
            "tanpa menambahkan fakta baru. Gunakan bahasa Indonesia yang baku namun natural."
        )
    else:
        return (
            "You are a careful summary editor. "
            "Your job is to REFINE the draft summary to be concise, clear, and accurate, "
            "without adding new facts. Use natural, formal English."
        )

def _build_user_prompt(draft: str, transcript_snippet: Optional[str], lang: str) -> str:
    if (lang or "").lower().startswith(("id", "in")):
        instr = (
            "Perbaiki draf ringkasan berikut.\n"
            "- Jaga konsistensi fakta (jangan mengada-ada).\n"
            "- Hilangkan pengulangan/kata tidak wajar.\n"
            "- 3–5 kalimat, fokus inti.\n"
            "- Jika ada cuplikan transkrip, gunakan hanya sebagai referensi kontekstual.\n"
        )
        content = f"{instr}\n"
        if transcript_snippet:
            content += f"=== Cuplikan Transkrip ===\n{transcript_snippet}\n\n"
        content += f"=== Draf Ringkasan ===\n{draft}\n\n=== Ringkasan yang Dipoles ==="
    else:
        instr = (
            "Refine the following draft summary.\n"
            "- Keep facts consistent (no hallucination).\n"
            "- Remove repetition/odd phrasing.\n"
            "- 3–5 sentences, focus on the core.\n"
            "- If a transcript snippet is present, use it only as context.\n"
        )
        content = f"{instr}\n"
        if transcript_snippet:
            content += f"=== Transcript Snippet ===\n{transcript_snippet}\n\n"
        content += f"=== Draft Summary ===\n{draft}\n\n=== Polished Summary ==="
    return content


def _truncate(text: str, max_chars: int = 1400) -> str:
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    # ambil head & tail agar konteks awal/akhir tetap ada
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return head + "\n...\n" + tail


# ====== Public API ======
def refine_summary_with_llm(
    draft_summary: str,
    transcript_text: Optional[str] = None,
    lang: str = "id",
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
) -> str:
    """
    Poles ringkasan draf memakai LLM (llama.cpp). Jika LLM tidak siap, kembalikan draf apa adanya.
    - transcript_text opsional, akan dipotong agar pas konteks.
    """
    # Jika tidak tersedia, fallback
    if not llm_available():
        return draft_summary

    llm = _init_llm()
    if llm is None:
        return draft_summary

    # siapkan argumen generasi
    gen_max_tokens = max_tokens or _cfg_max_tokens()
    gen_temp = _cfg_temp() if temperature is None else float(temperature)
    gen_top_p = _cfg_top_p() if top_p is None else float(top_p)
    gen_top_k = _cfg_top_k() if top_k is None else int(top_k)

    sys_msg = _build_system_prompt(lang)
    usr_msg = _build_user_prompt(
        draft=draft_summary,
        transcript_snippet=_truncate(transcript_text or "", 1400) if transcript_text else None,
        lang=lang,
    )

    # dukung dua API (chat & completion) tergantung versi llama-cpp
    try:
        out = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": usr_msg},
            ],
            temperature=gen_temp,
            top_p=gen_top_p,
            top_k=gen_top_k,
            max_tokens=gen_max_tokens,
            stop=["</s>", "###", "User:", "Assistant:"],
        )
        text = out["choices"][0]["message"]["content"].strip()
        return text if text else draft_summary
    except Exception:
        # fallback ke completion generik
        prompt = f"[SYSTEM]\n{sys_msg}\n\n[USER]\n{usr_msg}\n\n[ASSISTANT]\n"
        try:
            out2 = llm(
                prompt=prompt,
                temperature=gen_temp,
                top_p=gen_top_p,
                top_k=gen_top_k,
                max_tokens=gen_max_tokens,
                stop=["</s>", "###", "User:", "Assistant:"],
            )
            text2 = out2["choices"][0]["text"].strip()
            return text2 if text2 else draft_summary
        except Exception:
            return draft_summary


__all__ = ["llm_available", "refine_summary_with_llm"]
