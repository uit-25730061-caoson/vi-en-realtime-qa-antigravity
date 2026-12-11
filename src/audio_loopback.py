"""Windows WASAPI Loopback audio capture with low-latency energy/hangover VAD."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class AudioSegment:
    """A segmented utterance ready for local faster-whisper transcription."""

    audio_f32_16k: np.ndarray
    duration_sec: float
    capture_end_ts: float


def _resample_to_16k_mono(pcm_bytes: bytes, channels: int, sample_rate: int) -> np.ndarray:
    """Convert raw int16 interleaved PCM bytes to 16kHz mono float32 [-1, 1]."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if sample_rate == 16000:
        return samples
    # Linear interpolation resampling (fast, zero external DSP dependencies)
    ratio = 16000.0 / float(sample_rate)
    target_len = max(1, int(round(len(samples) * ratio)))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class WasapiLoopbackListener:
    """Captures Windows system output audio (e.g., Microsoft Teams speaker) via WASAPI Loopback.

    Segments speech utterances using RMS energy + hangover silence detection,
    and supports manual `flush_now()` when the user triggers the hotkey.
    """

    def __init__(
        self,
        on_segment: Callable[[AudioSegment], None],
        rms_threshold: float = 0.012,
        silence_hangover_sec: float = 0.85,
        min_speech_sec: float = 0.6,
        max_utterance_sec: float = 18.0,
    ) -> None:
        self.on_segment = on_segment
        self.rms_threshold = rms_threshold
        self.silence_hangover_sec = silence_hangover_sec
        self.min_speech_sec = min_speech_sec
        self.max_utterance_sec = max_utterance_sec

        self._stop_event = threading.Event()
        self._flush_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._device_name: str = "Not started"

    @property
    def device_name(self) -> str:
        return self._device_name

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="wasapi-loopback", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def flush_now(self) -> None:
        """Force-emit whatever speech is currently buffered (e.g., on Ctrl+Shift+Q)."""
        self._flush_event.set()

    def _run_loop(self) -> None:
        try:
            import pyaudiowpatch as pyaudio
        except ImportError as exc:
            raise RuntimeError(
                "pyaudiowpatch is required for Windows WASAPI Loopback capture. "
                "Install it with: pip install pyaudiowpatch"
            ) from exc

        with pyaudio.PyAudio() as p:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            if not default_speakers.get("isLoopbackDevice"):
                for loopback in p.get_loopback_device_info_generator():
                    if default_speakers["name"] in loopback["name"]:
                        default_speakers = loopback
                        break

            self._device_name = str(default_speakers["name"])
            channels = int(default_speakers["maxInputChannels"])
            rate = int(default_speakers["defaultSampleRate"])
            chunk_frames = max(256, int(rate * 0.05))  # 50ms chunks

            frame_q: queue.Queue[bytes] = queue.Queue()

            def _callback(in_data, _frame_count, _time_info, _status):
                frame_q.put(in_data)
                return (None, pyaudio.paContinue)

            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                frames_per_buffer=chunk_frames,
                input=True,
                input_device_index=int(default_speakers["index"]),
                stream_callback=_callback,
            )

            speech_chunks: list[np.ndarray] = []
            speech_samples = 0
            silence_acc = 0.0
            in_speech = False

            try:
                while not self._stop_event.is_set():
                    try:
                        raw = frame_q.get(timeout=0.1)
                    except queue.Empty:
                        if self._flush_event.is_set() and speech_chunks:
                            self._emit(speech_chunks)
                            speech_chunks.clear()
                            speech_samples = 0
                            silence_acc = 0.0
                            in_speech = False
                            self._flush_event.clear()
                        continue

                    chunk_16k = _resample_to_16k_mono(raw, channels, rate)
                    chunk_dur = len(chunk_16k) / 16000.0
                    rms = float(np.sqrt(np.mean(chunk_16k**2)))

                    if rms >= self.rms_threshold:
                        in_speech = True
                        silence_acc = 0.0
                        speech_chunks.append(chunk_16k)
                        speech_samples += len(chunk_16k)
                    elif in_speech:
                        speech_chunks.append(chunk_16k)
                        speech_samples += len(chunk_16k)
                        silence_acc += chunk_dur

                    total_dur = speech_samples / 16000.0
                    should_flush = (
                        self._flush_event.is_set()
                        or (in_speech and silence_acc >= self.silence_hangover_sec)
                        or (in_speech and total_dur >= self.max_utterance_sec)
                    )

                    if should_flush:
                        self._flush_event.clear()
                        if total_dur >= self.min_speech_sec and speech_chunks:
                            self._emit(speech_chunks)
                        speech_chunks.clear()
                        speech_samples = 0
                        silence_acc = 0.0
                        in_speech = False
            finally:
                stream.stop_stream()
                stream.close()

    def _emit(self, chunks: list[np.ndarray]) -> None:
        audio = np.concatenate(chunks, axis=0)
        seg = AudioSegment(
            audio_f32_16k=audio,
            duration_sec=round(len(audio) / 16000.0, 2),
            capture_end_ts=time.perf_counter(),
        )
        self.on_segment(seg)
