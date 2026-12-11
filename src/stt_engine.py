"""Local faster-whisper STT engine tuned for RTX 5060 8GB VRAM and Vi-En AI code-switching."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class TranscriptionResult:
    """Output of a single local STT pass with latency telemetry."""

    text: str
    stt_latency_ms: float
    audio_duration_sec: float


class LocalWhisperEngine:
    """Wraps faster-whisper with INT8/FP16 quantization and slide-extracted hotword biasing."""

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "int8_float16",
        language: str = "vi",
        beam_size: int = 2,
        initial_prompt: str | None = None,
        hotwords: list[str] | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.initial_prompt = initial_prompt
        self.hotwords_str = " ".join(hotwords[:35]) if hotwords else None
        self._model = None

    def load(self) -> None:
        """Lazily load faster-whisper onto RTX 5060 (falls back to CPU int8 if CUDA unavailable)."""
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception:
            if self.device == "cuda":
                self.device = "cpu"
                self.compute_type = "int8"
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                )
            else:
                raise

    def transcribe(self, audio_f32_16k: np.ndarray) -> TranscriptionResult:
        """Transcribe a 16kHz float32 numpy utterance with hotword biasing."""
        if self._model is None:
            self.load()

        t0 = time.perf_counter()
        kwargs: dict = {
            "language": self.language,
            "beam_size": self.beam_size,
            "vad_filter": True,
            "condition_on_previous_text": False,
        }
        if self.initial_prompt:
            kwargs["initial_prompt"] = self.initial_prompt
        if self.hotwords_str:
            kwargs["hotwords"] = self.hotwords_str

        segments, _info = self._model.transcribe(audio_f32_16k, **kwargs)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        duration = round(len(audio_f32_16k) / 16000.0, 2)

        return TranscriptionResult(
            text=text,
            stt_latency_ms=round(latency_ms, 1),
            audio_duration_sec=duration,
        )
