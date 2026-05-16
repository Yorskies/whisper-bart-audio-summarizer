# app/services/audio.py
"""
Audio utilities:
- preprocess_audio_to_wav(): ubah sumber audio → WAV mono 16 kHz + normalisasi
- apply_silero_vad(): potong bagian non-speech pakai Silero-VAD (torch.hub)

Catatan:
- Untuk file non-WAV (mp3, m4a, etc) butuh FFmpeg. Pastikan .env berisi FFMPEG_BINARY & FFPROBE_BINARY absolut.
- Untuk file WAV:
    * torchaudio.load → paling cepat dan fleksibel
    * fallback ke soundfile (mendukung PCM & IEEE float)
    * terakhir ke wave (PCM saja) jika dua-duanya gagal
- VAD dijalankan di CPU agar menghindari mismatch device (model & tensor).
"""

from __future__ import annotations

import os
import warnings
from typing import Tuple, List

import torch
import torchaudio
from pydub import AudioSegment
from pydub.effects import normalize as pydub_normalize
from pydub.utils import which

# import optionally; kita cek saat runtime
try:
    import soundfile as sf
    _HAS_SF = True
except Exception:
    _HAS_SF = False

# Silero utils akan diberikan oleh torch.hub (lihat apply_silero_vad)
# import tipis agar linter tenang; fungsi nyata diambil dari utils saat runtime
try:
    from silero_vad import get_speech_timestamps, read_audio, VADIterator  # noqa: F401
except Exception:
    pass


# =====================================================================================
# FFmpeg config (untuk Pydub)
# =====================================================================================
def _configure_ffmpeg() -> None:
    """
    Set jalur ffmpeg/ffprobe untuk Pydub dari ENV atau PATH.
    """
    ffmpeg_bin = os.getenv("FFMPEG_BINARY")
    ffprobe_bin = os.getenv("FFPROBE_BINARY")

    # kalau user set "ffmpeg" saja, coba resolve ke executable sebenarnya
    if not ffmpeg_bin or ffmpeg_bin.lower() == "ffmpeg":
        ffmpeg_bin = which("ffmpeg") or which("ffmpeg.exe") or "ffmpeg"
    if not ffprobe_bin or ffprobe_bin.lower() == "ffprobe":
        ffprobe_bin = which("ffprobe") or which("ffprobe.exe") or "ffprobe"

    # hapus tanda kutip jika ada
    if isinstance(ffmpeg_bin, str) and ffmpeg_bin.startswith('"') and ffmpeg_bin.endswith('"'):
        ffmpeg_bin = ffmpeg_bin.strip('"')
    if isinstance(ffprobe_bin, str) and ffprobe_bin.startswith('"') and ffprobe_bin.endswith('"'):
        ffprobe_bin = ffprobe_bin.strip('"')

    AudioSegment.converter = ffmpeg_bin
    AudioSegment.ffmpeg = ffmpeg_bin
    AudioSegment.ffprobe = ffprobe_bin


def _ffmpeg_available() -> bool:
    """
    Cek apakah ffmpeg tersedia untuk Pydub.
    """
    # pydub menyimpan di AudioSegment.converter
    bin_path = getattr(AudioSegment, "converter", None) or ""
    return (
        bool(bin_path and os.path.exists(bin_path))
        or which("ffmpeg") is not None
        or which("ffmpeg.exe") is not None
    )


_configure_ffmpeg()


# =====================================================================================
# Helper untuk WAV path: loader berlapis
# =====================================================================================
def _load_wav_via_torchaudio(path: str) -> Tuple[torch.Tensor, int]:
    """
    Load WAV via torchaudio.
    Return: (waveform[C, T] float32 in [-1, 1], sample_rate)
    """
    wav, sr = torchaudio.load(path)  # dtype float32/int16 → otomatis dikonversi torchaudio ke float32
    if wav.dtype != torch.float32:
        wav = wav.to(torch.float32)
    return wav, sr


def _load_wav_via_soundfile(path: str) -> Tuple[torch.Tensor, int]:
    """
    Load WAV via soundfile (libsndfile).
    Return: (waveform[1, T] float32 in [-1, 1], sample_rate)
    """
    if not _HAS_SF:
        raise RuntimeError("soundfile belum terpasang. Install: pip install soundfile")
    data, sr = sf.read(path, dtype="float32", always_2d=True)  # (T, C)
    wav = torch.from_numpy(data).t().contiguous()  # (C, T)
    return wav, sr


def _load_wav_via_wave(path: str) -> Tuple[torch.Tensor, int]:
    """
    Loader WAV paling sederhana (PCM only), fallback terakhir.
    Return: (waveform[1, T] float32 in [-1, 1], sample_rate)
    """
    import wave
    import numpy as np

    with wave.open(path, "rb") as w:
        n_channels = w.getnchannels()
        sample_width = w.getsampwidth()
        sr = w.getframerate()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)

    # decode PCM → float32
    if sample_width == 1:
        a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        a = (a - 128.0) / 128.0
    elif sample_width == 2:
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        a = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(
            f"WAV {sample_width * 8}-bit tidak didukung fallback 'wave' (hanya PCM 8/16/32-bit)."
        )

    wav = torch.from_numpy(a).float()  # (T*C,)
    if n_channels > 1:
        wav = wav.view(-1, n_channels).t().contiguous()  # (C, T)
    else:
        wav = wav.unsqueeze(0)  # (1, T)
    return wav, sr


def _peak_normalize_tensor(waveform: torch.Tensor, peak: float = 0.98) -> torch.Tensor:
    """
    Peak normalize ke target 'peak' (default 0.98) untuk mencegah clipping.
    waveform: (C, T) float32
    """
    with torch.no_grad():
        m = waveform.abs().max()
        if m > 0:
            waveform = waveform * (peak / m)
        return waveform


def _safe_resample_tensor(waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return waveform
    resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=target_sr)
    return resampler(waveform)


# =====================================================================================
# API utama
# =====================================================================================
def preprocess_audio_to_wav(src_path: str, dst_dir: str, target_sr: int = 16000) -> str:
    """
    Ubah sumber audio (WAV/non-WAV) → WAV mono 16 kHz + normalisasi.
    - Jika *.wav → load dengan torchaudio/soundfile/wave lalu resample & peak normalize.
    - Jika format lain → pakai FFmpeg (via Pydub), set mono+rate lalu normalize RMS.
    """
    os.makedirs(dst_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(src_path))[0]
    out_path = os.path.join(dst_dir, f"norm_{base}.wav")
    ext = os.path.splitext(src_path)[1].lower()

    # ===== Jalur khusus WAV (tanpa FFmpeg) =====
    if ext in {".wav", ".wave"}:
        # 1) coba torchaudio
        try:
            wav, sr = _load_wav_via_torchaudio(src_path)  # (C, T)
        except Exception:
            # 2) coba soundfile (mendukung IEEE float)
            try:
                wav, sr = _load_wav_via_soundfile(src_path)  # (C, T)
            except Exception:
                # 3) terakhir: modul wave (PCM only)
                wav, sr = _load_wav_via_wave(src_path)

        # pastikan mono
        if wav.ndim == 2 and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)  # (1, T)
        elif wav.ndim == 1:
            wav = wav.unsqueeze(0)

        wav = _safe_resample_tensor(wav, sr, target_sr)
        wav = _peak_normalize_tensor(wav, peak=0.98)
        torchaudio.save(out_path, wav, target_sr)
        return out_path

    # ===== Format non-WAV → butuh FFmpeg =====
    if not _ffmpeg_available():
        raise FileNotFoundError(
            "FFmpeg tidak ditemukan. Instal FFmpeg (mis. via winget/installer) "
            "dan set .env FFMPEG_BINARY & FFPROBE_BINARY ke path absolut."
        )

    # Decode via FFmpeg → Pydub (AudioSegment), atur mono+rate, lalu RMS-normalize
    try:
        seg = AudioSegment.from_file(src_path)
    except Exception as e:
        raise RuntimeError(f"Gagal membaca file audio '{src_path}' via FFmpeg/Pydub: {e}") from e

    seg = seg.set_channels(1).set_frame_rate(target_sr)
    seg = pydub_normalize(seg)
    seg.export(out_path, format="wav")
    return out_path


# cache VAD model & utils agar tidak reload tiap request
_VAD_MODEL = None
_VAD_UTILS = None


def _load_silero_vad():
    """
    Load Silero-VAD via torch.hub sekali.
    Kita pakai CPU untuk menghindari mismatch device.
    """
    global _VAD_MODEL, _VAD_UTILS
    if _VAD_MODEL is not None and _VAD_UTILS is not None:
        return _VAD_MODEL, _VAD_UTILS

    # penting: JANGAN pakai map_location di sini; biarkan default (CPU)
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True,
    )
    try:
        model.to("cpu")  # pastikan CPU
    except Exception:
        pass

    _VAD_MODEL, _VAD_UTILS = model, utils
    return model, utils


def apply_silero_vad(wav_path: str, sr: int = 16000) -> str:
    """
    Potong non-speech memakai Silero-VAD.
    - Input harus berupa WAV mono 16 kHz (hasil preprocess).
    - Output: path file WAV baru dengan suffix *_vad.wav jika terdeteksi speech;
              jika tidak ada speech → kembalikan path input.
    """
    model, utils = _load_silero_vad()
    (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils

    # read_audio dari utils mengembalikan tensor CPU (int16 → float)
    wav = read_audio(wav_path, sampling_rate=sr)
    # deteksi timestamps
    ts = get_speech_timestamps(wav, model, sampling_rate=sr)

    out_path = (
        wav_path[:-4] + "_vad.wav" if wav_path.lower().endswith(".wav") else wav_path + "_vad.wav"
    )

    if ts:
        # simpan hanya segmen speech
        try:
            save_audio(out_path, wav, ts, sampling_rate=sr)
        except TypeError:
            # Beberapa versi utils berubah signature → manual concat
            speech_chunks: List[torch.Tensor] = [wav[t["start"] : t["end"]] for t in ts]
            vad_audio = torch.cat(speech_chunks, dim=0) if speech_chunks else wav
            torchaudio.save(out_path, vad_audio.unsqueeze(0), sr)
        return out_path

    warnings.warn("Silero-VAD: tidak ada speech terdeteksi; pakai file asli.")
    return wav_path


__all__ = [
    "preprocess_audio_to_wav",
    "apply_silero_vad",
]
