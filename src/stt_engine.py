"""Local faster-whisper STT engine tuned for RTX 5060 8GB VRAM and Vi-En AI code-switching."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _register_windows_cuda_dlls() -> None:
    """Register pip-installed nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL directories on Windows."""
    if sys.platform != "win32":
        return
    try:
        import site

        candidates: list[Path] = []
        for sp in site.getsitepackages():
            nvidia_root = Path(sp) / "nvidia"
            if nvidia_root.is_dir():
                for sub in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
                    bin_dir = nvidia_root / sub / "bin"
                    if bin_dir.is_dir():
                        candidates.append(bin_dir)
        for dll_dir in candidates:
            os.add_dll_directory(str(dll_dir))
            if str(dll_dir) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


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

    def load(self, warmup: bool = True) -> None:
        """Lazily load faster-whisper onto RTX 5060 (falls back to CPU int8 if CUDA unavailable).

        Runs a short warmup forward pass by default to trigger CUDA/cuDNN JIT compilation
        at startup rather than on the first live Q&A utterance (avoids ~22s cold-start on Blackwell).
        """
        if self._model is not None:
            return
        _register_windows_cuda_dlls()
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

        if warmup and self.device == "cuda":
            dummy = np.zeros(16000, dtype=np.float32)
            list(self._model.transcribe(dummy, language=self.language, beam_size=1, vad_filter=False)[0])

    def transcribe(self, audio_f32_16k: np.ndarray, vad_filter: bool = True) -> TranscriptionResult:
        """Transcribe a 16kHz float32 numpy utterance with hotword biasing."""
        if self._model is None:
            self.load()

        t0 = time.perf_counter()
        kwargs: dict = {
            "language": self.language,
            "beam_size": self.beam_size,
            "vad_filter": vad_filter,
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
