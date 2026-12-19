"""Local faster-whisper STT engine tuned for RTX 5060 8GB VRAM and Vi-En AI code-switching."""

from __future__ import annotations

import os
import sys
import re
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


_REPEAT_RUN_RE = re.compile(r"(\w{1,4}?)\1{5,}", re.IGNORECASE)  # "MIMIMIMIMI...", "hahahahaha"
# Whisper's well-known made-up lines on near-silent audio (learned from YouTube outros/subtitles).
_HALLUCINATION_PHRASES = (
    "subscribe", "đăng ký kênh", "đăng kí kênh", "lalaschool", "ghiền mì gõ", "theo dõi kênh",
    "cảm ơn các bạn đã theo dõi", "hẹn gặp lại các bạn trong những video", "like và share",
    "phụ đề được tạo", "amara.org", "không bỏ lỡ những video", "video hấp dẫn", "những video tiếp theo",
)
# Vietnamese and English never need CJK / Arabic / Cyrillic script: such output is made up.
_FOREIGN_SCRIPT_RE = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_TERM_SPLIT_RE = re.compile(r"[\s,;:.]+")


def _collapse_word_runs(text: str) -> str:
    """'à à à à à à' / 'Hướng, Hướng, Hướng' -> one copy (hesitations Whisper loops on)."""
    return re.sub(r"\b(\w+)(?:[\s,]+\1\b){3,}", r"\1", text, flags=re.IGNORECASE)


def looks_like_prompt_echo(text: str, terms: set[str]) -> bool:
    """True when Whisper read back its prompt (a list of course terms) or got stuck repeating.

    On quiet or noisy audio Whisper tends to "hear" the term list it was primed with, e.g.
    "SRAM YOLO, AIY, RAM, ESP32-S3, PDF-S3, ...", or loops on one syllable.
    """
    if not text:
        return False
    low = text.lower()
    if _REPEAT_RUN_RE.search(text) or _FOREIGN_SCRIPT_RE.search(text) or any(p in low for p in _HALLUCINATION_PHRASES):
        return True
    if "thuật ngữ tiếng" in low and "câu hỏi" in low:  # read back the prompt's opening sentence
        return True
    words = [w for w in _TERM_SPLIT_RE.split(text) if w]
    if len(words) < 4:
        return False
    hits = sum(1 for w in words if w.lower() in terms)
    if hits >= 4 and hits / len(words) >= 0.3:
        return True
    # Comma lists of short ALL-CAPS tokens ("BNDH, BNDHQ, NBA-D-SSD, SWIETC-CAM, ...")
    items = [i.strip() for i in text.split(",") if i.strip()]
    if len(items) >= 6:
        caps = sum(1 for i in items if len(i.split()) <= 2 and sum(c.isupper() for c in i) >= max(2, len(i) // 2))
        if caps / len(items) >= 0.5:
            return True
    return False


@dataclass
class TranscriptionResult:
    """Output of a single local STT pass with latency telemetry."""

    text: str
    stt_latency_ms: float
    audio_duration_sec: float
    note: str = ""  # "retried without prompt" / "dropped prompt echo"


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
        # One term list only: initial_prompt and hotwords both become prompt tokens, and a doubled
        # list makes Whisper read the terms back on unclear audio.
        if self.initial_prompt:
            kwargs["initial_prompt"] = self.initial_prompt
        elif self.hotwords_str:
            kwargs["hotwords"] = self.hotwords_str

        duration = round(len(audio_f32_16k) / 16000.0, 2)
        # Speech runs ~3-5 tokens/s; the cap stops a looping decode from costing seconds.
        kwargs["max_new_tokens"] = min(220, int(duration * 14) + 24)

        text = self._decode(audio_f32_16k, kwargs)
        note = ""
        terms = self._prompt_terms()
        if looks_like_prompt_echo(text, terms):
            # Try again unprimed: the course terms are what Whisper made up, so drop them.
            plain = {k: v for k, v in kwargs.items() if k not in ("initial_prompt", "hotwords")}
            text = self._decode(audio_f32_16k, plain)
            note = "retried without prompt"
            if looks_like_prompt_echo(text, terms):
                text, note = "", "dropped prompt echo"
        text = _collapse_word_runs(text)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return TranscriptionResult(
            text=text,
            stt_latency_ms=round(latency_ms, 1),
            audio_duration_sec=duration,
            note=note,
        )

    def _decode(self, audio: np.ndarray, kwargs: dict) -> str:
        segments, _info = self._model.transcribe(audio, **kwargs)
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    def _prompt_terms(self) -> set[str]:
        terms = set()
        if self.initial_prompt:
            body = self.initial_prompt.split(":", 1)[-1]
            terms |= {t.strip(" .").lower() for t in body.split(",")}
        if self.hotwords_str:
            terms |= {t.lower() for t in self.hotwords_str.split()}
        return {t for t in terms if t}
