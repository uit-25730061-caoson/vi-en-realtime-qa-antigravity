"""Multi-instructor Target-Speaker Verification Bank (Panel Voiceprint Filter).

Supports enrolling multiple instructors (e.g., Thầy 1, Thầy 2, Cô 1) retroactively
from the latest captured utterance, then classifying incoming Microsoft Teams
segments via cosine similarity in < 5 ms on CPU (0 MB extra GPU VRAM).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.fftpack import dct
from scipy.signal import stft


@dataclass
class SpeakerProfile:
    """An enrolled panel member (instructor) represented by a normalized centroid."""

    label: str
    embedding: np.ndarray
    sample_count: int = 1

    def update(self, new_emb: np.ndarray) -> None:
        """Running-mean centroid update for improved robustness across utterances."""
        combined = self.embedding * self.sample_count + new_emb
        norm = float(np.linalg.norm(combined))
        self.embedding = combined / norm if norm > 1e-8 else combined
        self.sample_count += 1


@dataclass
class SpeakerMatchResult:
    """Result of matching an incoming utterance against the enrolled instructor panel."""

    matched: bool
    label: str
    score: float
    latency_ms: float
    panel_size: int


def extract_voiceprint(audio_f32_16k: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Extract a 64-dim L2-normalized acoustic voiceprint (MFCC mean/std + delta mean/std).

    Uses scipy + numpy (< 5 ms CPU, 0 VRAM) as a zero-dependency baseline.
    Automatically delegates to `resemblyzer` neural d-vector if installed.
    """
    if audio_f32_16k.size == 0:
        return np.zeros(64, dtype=np.float32)

    # Optional neural upgrade if resemblyzer is installed
    try:
        from resemblyzer import VoiceEncoder  # type: ignore

        encoder = _get_cached_resemblyzer(VoiceEncoder)
        emb = encoder.embed_utterance(audio_f32_16k.astype(np.float32))
        norm = float(np.linalg.norm(emb))
        return (emb / norm).astype(np.float32) if norm > 1e-8 else emb.astype(np.float32)
    except Exception:
        pass

    # Pre-emphasis to highlight vocal tract formants
    sig = np.append(audio_f32_16k[0], audio_f32_16k[1:] - 0.97 * audio_f32_16k[:-1]).astype(np.float32)
    nperseg = min(512, len(sig))
    if nperseg < 64:
        return np.zeros(64, dtype=np.float32)

    _f, _t, zxx = stft(sig, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
    power = (np.abs(zxx) ** 2).T  # (frames, freq_bins)

    # 32-band triangular mel-like log filterbank
    n_mels = 32
    n_bins = power.shape[1]
    edges = np.linspace(0, n_bins - 1, n_mels + 2)
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = int(edges[i]), int(edges[i + 1]), int(edges[i + 2])
        if center > left:
            fb[i, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False)
        if right > center:
            fb[i, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False)

    mel_spec = np.log(np.maximum(power @ fb.T, 1e-10))
    mfcc = dct(mel_spec, type=2, axis=1, norm="ortho")[:, 1:17]  # 16 cepstral dims (skip c0 energy)

    if mfcc.shape[0] >= 2:
        delta = np.diff(mfcc, axis=0)
    else:
        delta = np.zeros_like(mfcc)

    feat = np.concatenate(
        [
            mfcc.mean(axis=0),
            mfcc.std(axis=0),
            delta.mean(axis=0),
            delta.std(axis=0),
        ]
    ).astype(np.float32)

    norm = float(np.linalg.norm(feat))
    return (feat / norm).astype(np.float32) if norm > 1e-8 else feat


_RESEMBLYZER_CACHE = None


def _get_cached_resemblyzer(cls):
    global _RESEMBLYZER_CACHE
    if _RESEMBLYZER_CACHE is None:
        _RESEMBLYZER_CACHE = cls(device="cpu")
    return _RESEMBLYZER_CACHE


class PanelSpeakerBank:
    """Manages voiceprints for a multi-instructor defense panel (Thầy 1, Thầy 2, Cô 1, ...)."""

    def __init__(self, similarity_threshold: float = 0.80) -> None:
        self.similarity_threshold = similarity_threshold
        self.profiles: dict[str, SpeakerProfile] = {}
        self._last_audio: np.ndarray | None = None

    @property
    def labels(self) -> list[str]:
        return list(self.profiles.keys())

    def remember_audio(self, audio_f32_16k: np.ndarray) -> None:
        """Keep the most recent utterance in memory for retroactive 1-click enrollment."""
        self._last_audio = audio_f32_16k.copy()

    def enroll(self, audio_f32_16k: np.ndarray, label: str | None = None) -> SpeakerProfile:
        """Enroll a new instructor or refine an existing instructor's voiceprint."""
        emb = extract_voiceprint(audio_f32_16k)
        if label is None or not label.strip():
            label = f"GV {len(self.profiles) + 1}"
        label = label.strip()

        if label in self.profiles:
            self.profiles[label].update(emb)
        else:
            self.profiles[label] = SpeakerProfile(label=label, embedding=emb)
        return self.profiles[label]

    def enroll_last_speaker(self, label: str | None = None) -> SpeakerProfile | None:
        """Retroactively enroll whoever just finished speaking into the instructor panel."""
        if self._last_audio is None or self._last_audio.size == 0:
            return None
        return self.enroll(self._last_audio, label=label)

    def clear(self) -> None:
        self.profiles.clear()

    def identify(self, audio_f32_16k: np.ndarray) -> SpeakerMatchResult:
        """Match an utterance against all enrolled instructors in the panel."""
        t0 = time.perf_counter()
        self.remember_audio(audio_f32_16k)

        if not self.profiles:
            return SpeakerMatchResult(
                matched=True,
                label="Mở (chưa lọc GV)",
                score=1.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                panel_size=0,
            )

        emb = extract_voiceprint(audio_f32_16k)
        best_label = "Khác"
        best_score = -1.0
        for label, profile in self.profiles.items():
            if profile.embedding.shape != emb.shape:
                continue
            score = float(np.dot(emb, profile.embedding))
            if score > best_score:
                best_score = score
                best_label = label

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        is_match = best_score >= self.similarity_threshold
        return SpeakerMatchResult(
            matched=is_match,
            label=best_label if is_match else "Khác",
            score=round(best_score, 3),
            latency_ms=latency_ms,
            panel_size=len(self.profiles),
        )

    def save(self, path: str | Path) -> None:
        payload = {
            "similarity_threshold": self.similarity_threshold,
            "profiles": [
                {
                    "label": p.label,
                    "sample_count": p.sample_count,
                    "embedding": p.embedding.tolist(),
                }
                for p in self.profiles.values()
            ],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PanelSpeakerBank:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        bank = cls(similarity_threshold=float(data.get("similarity_threshold", 0.80)))
        for item in data.get("profiles", []):
            bank.profiles[item["label"]] = SpeakerProfile(
                label=item["label"],
                embedding=np.array(item["embedding"], dtype=np.float32),
                sample_count=int(item.get("sample_count", 1)),
            )
        return bank
