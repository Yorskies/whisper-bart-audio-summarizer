# app/config.py
from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache
from typing import Optional, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ----------------------------------------------------------------------------------
    # App & runtime
    # ----------------------------------------------------------------------------------
    APP_NAME: str = "TF_Bart_Infer"
    DEVICE: Literal["cuda", "cpu"] = "cuda"

    TEMP_AUDIO_DIR: str = "./temp_audio"
    OUTPUT_DIR: str = "./outputs"

    # FFmpeg absolute path (Windows disarankan absolute)
    FFMPEG_BINARY: Optional[str] = None
    FFPROBE_BINARY: Optional[str] = None

    # Caches (opsional, untuk hemat drive C:)
    HF_HOME: Optional[str] = None
    TRANSFORMERS_CACHE: Optional[str] = None
    TORCH_HOME: Optional[str] = None
    CT2_CACHE_DIR: Optional[str] = None

    # ----------------------------------------------------------------------------------
    # Faster-Whisper (ASR)
    # ----------------------------------------------------------------------------------
    WHISPER_MODEL: str = "medium"  # contoh: "medium", "large-v3", atau path lokal CT2
    WHISPER_COMPUTE_TYPE: Literal["auto", "int8", "int8_float16", "float16"] = "float16"
    WHISPER_BEAM_SIZE: int = 5
    WHISPER_LANGUAGE_AUTO: bool = True
    WHISPER_LANGUAGE: Optional[str] = None  # set manual seperti "id" untuk skip auto-detect

    # ----------------------------------------------------------------------------------
    # VAD (Silero)
    # ----------------------------------------------------------------------------------
    VAD_ENABLED: bool = True
    # dukung dua nama env: VAD_SR atau VAD_SAMPLE_RATE
    VAD_SR: Optional[int] = Field(default=None)
    VAD_SAMPLE_RATE: Optional[int] = Field(default=None)

    # ----------------------------------------------------------------------------------
    # Diarization (fallback SpeechBrain + SpectralCluster)
    # ----------------------------------------------------------------------------------
    DIARIZATION_ENABLED: bool = False
    DIAR_BACKEND: Literal["fallback", "pyannote"] = "fallback"
    DIAR_MAX_SPEAKERS: Optional[int] = 2
    DIAR_FRAME_SEC: float = 1.0
    DIAR_HOP_SEC: float = 0.5
    DIAR_ENERGY_GATE_DB: float = -35.0

    # ----------------------------------------------------------------------------------
    # Summarization (BART)
    # ----------------------------------------------------------------------------------
    MODEL_EN_PATH: str = "./models/bart-large-xsum"
    MODEL_ID_PATH: str = "./models/bart-id-indosum"

    MAX_CHUNK_CHARS: int = 1200
    EN_SUMMARY_MAXLEN: int = 64
    ID_SUMMARY_MAXLEN: int = 96
    MIN_SUMMARY_LEN: int = 24
    DECODE_BEAMS: int = 4

    # ----------------------------------------------------------------------------------
    # LLM Refiner (opsional)
    # ----------------------------------------------------------------------------------
    LLM_REFINE_ENABLED: bool = False
    LLM_BACKEND: Literal["llamacpp", "ollama", "none"] = "llamacpp"

    # llama-cpp backend
    LLM_MODEL_PATH: Optional[str] = None              # path .gguf (Mistral 7B Q4_K_M)
    LLM_CTX: int = 4096
    LLM_MAX_TOKENS: int = 512
    LLM_TEMPERATURE: float = 0.2
    LLM_N_GPU_LAYERS: int = 35

    # ollama backend (kalau dipakai)
    OLLAMA_HOST: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "mistral:instruct"

    # ----------------------------------------------------------------------------------
    # Pydantic Settings
    # ----------------------------------------------------------------------------------
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ----------------------------------------------------------------------------------
    # Hooks
    # ----------------------------------------------------------------------------------
    def model_post_init(self, _ctx) -> None:
        """
        - Normalisasi VAD_SR (support VAD_SAMPLE_RATE)
        - Buat folder runtime & caches
        - Set env var untuk FFmpeg & cache libs
        """
        # -- VAD_SR resolution
        if self.VAD_SR is None:
            if self.VAD_SAMPLE_RATE is not None:
                self.VAD_SR = int(self.VAD_SAMPLE_RATE)
            else:
                self.VAD_SR = 16000  # default 16kHz

        # -- Ensure dirs exist
        for d in [self.TEMP_AUDIO_DIR, self.OUTPUT_DIR, self.HF_HOME,
                  self.TRANSFORMERS_CACHE, self.TORCH_HOME, self.CT2_CACHE_DIR]:
            if d:
                Path(d).mkdir(parents=True, exist_ok=True)

        # -- Export cache envs (optional)
        if self.HF_HOME:
            os.environ["HF_HOME"] = str(Path(self.HF_HOME))
        if self.TRANSFORMERS_CACHE:
            os.environ["TRANSFORMERS_CACHE"] = str(Path(self.TRANSFORMERS_CACHE))
        if self.TORCH_HOME:
            os.environ["TORCH_HOME"] = str(Path(self.TORCH_HOME))
        if self.CT2_CACHE_DIR:
            os.environ["CT2_CACHE_DIR"] = str(Path(self.CT2_CACHE_DIR))

        # -- FFmpeg for Pydub
        if self.FFMPEG_BINARY:
            os.environ["FFMPEG_BINARY"] = self.FFMPEG_BINARY
        if self.FFPROBE_BINARY:
            os.environ["FFPROBE_BINARY"] = self.FFPROBE_BINARY

        # -- Misc quality-of-life on Windows
        # Hindari path quoting issues
        if self.FFMPEG_BINARY and self.FFMPEG_BINARY.startswith('"') and self.FFMPEG_BINARY.endswith('"'):
            os.environ["FFMPEG_BINARY"] = self.FFMPEG_BINARY.strip('"')
        if self.FFPROBE_BINARY and self.FFPROBE_BINARY.startswith('"') and self.FFPROBE_BINARY.endswith('"'):
            os.environ["FFPROBE_BINARY"] = self.FFPROBE_BINARY.strip('"')

        # Optional: matikan paralel thread berlebihan pada CPU kecil
        os.environ.setdefault("OMP_NUM_THREADS", "4")

    # ----------------------------------------------------------------------------------
    # Helpers exposed to other modules
    # ----------------------------------------------------------------------------------
    @property
    def whisper_should_autodetect_lang(self) -> bool:
        return bool(self.WHISPER_LANGUAGE_AUTO and not self.WHISPER_LANGUAGE)

    @property
    def ffmpeg_tuple(self) -> tuple[Optional[str], Optional[str]]:
        """(ffmpeg_path, ffprobe_path)"""
        return (os.getenv("FFMPEG_BINARY"), os.getenv("FFPROBE_BINARY"))

    def ensure_runtime_dirs(self) -> None:
        """Call if you need to re-assert dirs exist."""
        for d in [self.TEMP_AUDIO_DIR, self.OUTPUT_DIR]:
            Path(d).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Gunakan get_settings() di modul lain agar Settings hanya di-load sekali.
    """
    s = Settings()
    # normalisasi path → absolute (opsional)
    s.TEMP_AUDIO_DIR = str(Path(s.TEMP_AUDIO_DIR).resolve())
    s.OUTPUT_DIR = str(Path(s.OUTPUT_DIR).resolve())
    # Model path (jika di-set)
    if s.LLM_MODEL_PATH:
        s.LLM_MODEL_PATH = str(Path(s.LLM_MODEL_PATH).resolve())
    if s.MODEL_EN_PATH:
        s.MODEL_EN_PATH = str(Path(s.MODEL_EN_PATH).resolve())
    if s.MODEL_ID_PATH:
        s.MODEL_ID_PATH = str(Path(s.MODEL_ID_PATH).resolve())
    return s


# instance siap pakai di seluruh app
settings = get_settings()
