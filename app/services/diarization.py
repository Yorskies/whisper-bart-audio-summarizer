# app/services/diarization.py
"""
Fallback diarization:
- Segmentasi energi sederhana (frame/hop + RMS dB gate)
- Ekstraksi embedding speaker dengan SpeechBrain ECAPA-TDNN
- Clustering dengan SpectralCluster
- Alignment hasil clustering ke segmen Whisper (mayoritas overlap)

Kebutuhan:
    pip install "speechbrain==0.5.16" "spectralcluster==0.2.4"
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
from spectralcluster import SpectralClusterer
from speechbrain.pretrained import EncoderClassifier

from app.config import settings


# --------------------------------------------------------------------------------------
# Util
# --------------------------------------------------------------------------------------
def _to_mono(wav: torch.Tensor) -> torch.Tensor:
    """
    wav: (C, T) or (T,)
    return: (1, T) float32
    """
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav.to(torch.float32)


def _rms_db(x: torch.Tensor) -> float:
    # x: (T,) or (1, T)
    if x.ndim == 2:
        x = x[0]
    eps = 1e-9
    rms = torch.sqrt(torch.mean(x * x) + eps)
    return 20.0 * torch.log10(rms + eps).item()


def _merge_intervals(intervals: List[Tuple[float, float]], pad: float = 0.0, min_dur: float = 0.5) -> List[Tuple[float, float]]:
    """Gabungkan interval bertetangga dan filter durasi pendek."""
    if not intervals:
        return []
    intervals.sort()
    merged: List[Tuple[float, float]] = []
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e + pad:
            cur_e = max(cur_e, e)
        else:
            if (cur_e - cur_s) >= min_dur:
                merged.append((max(0.0, cur_s - pad), cur_e + pad))
            cur_s, cur_e = s, e
    if (cur_e - cur_s) >= min_dur:
        merged.append((max(0.0, cur_s - pad), cur_e + pad))
    return merged


def _overlap(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Durasi overlap dua interval [s, e]."""
    s = max(a[0], b[0])
    e = min(a[1], b[1])
    return max(0.0, e - s)


# --------------------------------------------------------------------------------------
# Diarizer
# --------------------------------------------------------------------------------------
@dataclass
class FallbackDiarizer:
    sample_rate: int = 16000
    max_speakers: Optional[int] = 2          # None → auto (1..min(8, n_segments))
    frame_sec: float = 1.0
    hop_sec: float = 0.5
    energy_gate_db: float = -35.0
    device: str = "cpu"                      # "cpu" | "cuda" (jika VRAM cukup)

    _sb: Optional[EncoderClassifier] = None  # lazy speechbrain model

    def _ensure_model(self) -> EncoderClassifier:
        if self._sb is not None:
            return self._sb
        run_opts = {"device": self.device}
        # cache dir sb (optional)
        savedir = None
        if settings.HF_HOME:
            savedir = f"{settings.HF_HOME}/speechbrain"
        try:
            self._sb = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts=run_opts,
                savedir=savedir,
            )
        except Exception:
            # fallback tanpa savedir
            self._sb = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts=run_opts,
            )
        return self._sb

    # ------------------- segmentation -------------------
    def _energy_segmentation(self, wav: torch.Tensor, sr: int) -> List[Tuple[float, float]]:
        """
        Segmentasi sederhana berdasarkan RMS dB.
        wav: (1, T)
        return daftar (start_sec, end_sec)
        """
        frame = int(self.frame_sec * sr)
        hop = int(self.hop_sec * sr)
        T = wav.shape[-1]
        acc: List[Tuple[float, float]] = []
        i = 0
        while i + frame <= T:
            chunk = wav[:, i:i + frame]
            db = _rms_db(chunk)
            if db >= self.energy_gate_db:
                s = i / sr
                e = (i + frame) / sr
                acc.append((s, e))
            i += hop
        # gabungkan, beri bantalan kecil
        segs = _merge_intervals(acc, pad=0.05, min_dur=max(0.5, self.frame_sec * 0.4))
        return segs if segs else [(0.0, T / sr)]

    # ------------------- embeddings -------------------
    def _embed_segments(self, wav: torch.Tensor, sr: int, segs: List[Tuple[float, float]]) -> np.ndarray:
        """
        Hitung embedding per segment (ECAPA-TDNN).
        return: (N, D) np.float32
        """
        sb = self._ensure_model()
        embeds: List[np.ndarray] = []
        for s, e in segs:
            a = max(0, int(round(s * sr)))
            b = min(wav.shape[-1], int(round(e * sr)))
            if b - a < int(0.5 * sr):  # minimal 0.5s
                continue
            seg = wav[:, a:b]  # (1, t)
            with torch.no_grad():
                emb = sb.encode_batch(seg.to(self.device)).squeeze(0).squeeze(0)  # (D,)
            embeds.append(emb.detach().cpu().numpy().astype(np.float32))
        if not embeds:
            # jika semua terlalu pendek, paksa satu embedding keseluruhan
            with torch.no_grad():
                emb = sb.encode_batch(wav.to(self.device)).squeeze(0).squeeze(0)
            embeds = [emb.detach().cpu().numpy().astype(np.float32)]
        return np.stack(embeds, axis=0)

    # ------------------- clustering -------------------
    def _cluster(self, X: np.ndarray, n_hint: Optional[int]) -> np.ndarray:
        """
        Spectral clustering pada embedding.
        n_hint: jika tidak None → pakai jumlah cluster tetap (min=max=n_hint)
        return labels shape (N,)
        """
        n_frames = X.shape[0]
        if n_frames == 1:
            return np.array([0], dtype=np.int32)

        if n_hint is not None:
            min_c = max(1, int(n_hint))
            max_c = min_c
        else:
            min_c = 1
            max_c = min(8, n_frames) if self.max_speakers is None else min(self.max_speakers, n_frames)

        clusterer = SpectralClusterer(
            min_clusters=min_c,
            max_clusters=max_c,
            p_percentile=0.95,
            gaussian_blur_sigma=1,
            stop_eigenvalue=1e-2,
            # assign_labels="kmeans",  # default OK
        )
        labels = clusterer.predict(X)
        return labels.astype(np.int32)

    # ------------------- public API -------------------
    def diarize(self, wav_path: str) -> List[Dict[str, Any]]:
        """
        Jalankan diarization pada file WAV (16 kHz mono).
        return list of {start, end, speaker}
        """
        wav, sr = torchaudio.load(wav_path)  # (C, T)
        wav = _to_mono(wav)
        if sr != self.sample_rate:
            wav = torchaudio.transforms.Resample(sr, self.sample_rate)(wav)
            sr = self.sample_rate

        # segmentasi energi
        segs = self._energy_segmentation(wav, sr)  # [(s, e), ...]
        # embedding
        X = self._embed_segments(wav, sr, segs)
        # clustering
        k_hint = self.max_speakers
        labels = self._cluster(X, k_hint)

        # mapping label -> SPK_n (urut kemunculan)
        spk_map: Dict[int, str] = {}
        spk_count = 0
        diar: List[Dict[str, Any]] = []
        # Note: jumlah embeddings bisa < jumlah segs (karena short seg dibuang).
        # Kita selaraskan dengan memotong segs ke yang dipakai saat embed.
        valid_segs: List[Tuple[float, float]] = []
        # rebuild valid_segs berdasarkan durasi > 0.5s (sesuai filter embed)
        for (s, e) in segs:
            if (e - s) >= 0.5:
                valid_segs.append((s, e))
        if not valid_segs:
            valid_segs = [segs[0]]

        for (s, e), lab in zip(valid_segs, labels.tolist()):
            if lab not in spk_map:
                spk_count += 1
                spk_map[lab] = f"SPK_{spk_count}"
            diar.append({"start": float(s), "end": float(e), "speaker": spk_map[lab]})

        # gabungkan segmen berturut-turut dengan speaker sama
        diar_merged: List[Dict[str, Any]] = []
        for d in sorted(diar, key=lambda x: (x["start"], x["end"])):
            if not diar_merged:
                diar_merged.append(d.copy())
                continue
            last = diar_merged[-1]
            if d["speaker"] == last["speaker"] and d["start"] <= last["end"] + 0.1:
                last["end"] = max(last["end"], d["end"])
            else:
                diar_merged.append(d.copy())

        return diar_merged


# --------------------------------------------------------------------------------------
# Builders & alignment
# --------------------------------------------------------------------------------------
def build_diarizer(
    sample_rate: int = 16000,
    max_speakers: Optional[int] = settings.DIAR_MAX_SPEAKERS,
    frame_sec: float = settings.DIAR_FRAME_SEC,
    hop_sec: float = settings.DIAR_HOP_SEC,
    energy_gate_db: float = settings.DIAR_ENERGY_GATE_DB,
) -> FallbackDiarizer:
    """
    Buat diarizer fallback. Device diambil dari settings, tetapi aman di-CPU.
    """
    dev = "cuda" if (settings.DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
    return FallbackDiarizer(
        sample_rate=sample_rate,
        max_speakers=max_speakers,
        frame_sec=frame_sec,
        hop_sec=hop_sec,
        energy_gate_db=energy_gate_db,
        device=dev,
    )


def assign_speakers_to_whisper(
    wav_path: str,
    whisper_segments: List[Dict[str, Any]],
    diarizer: Optional[FallbackDiarizer] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Ambil hasil diarization lalu labeli tiap segmen Whisper berdasarkan mayoritas overlap.

    return (diar_table, whisper_with_speakers)
    """
    if diarizer is None:
        diarizer = build_diarizer()

    diar = diarizer.diarize(wav_path)  # [{start, end, speaker}]

    # Jika diar kosong, kembalikan tanpa label
    if not diar:
        return [], whisper_segments

    # untuk setiap segmen whisper, pilih speaker dengan overlap terbesar
    labeled: List[Dict[str, Any]] = []
    for ws in whisper_segments:
        w_iv = (float(ws.get("start", 0.0)), float(ws.get("end", 0.0)))
        best_spk = None
        best_ov = 0.0
        for d in diar:
            ov = _overlap(w_iv, (d["start"], d["end"]))
            if ov > best_ov:
                best_ov = ov
                best_spk = d["speaker"]
        ws2 = dict(ws)
        if best_spk is not None and best_ov > 0.0:
            ws2["speaker"] = best_spk
        labeled.append(ws2)

    return diar, labeled


__all__ = ["build_diarizer", "assign_speakers_to_whisper"]
