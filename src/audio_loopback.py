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


class UtteranceSegmenter:
    """RMS-energy + hangover-silence segmenter shared by live capture and offline replay.

    Feed 16 kHz mono float chunks (about 50 ms each); finished utterances come back as arrays.
    """

    def __init__(
        self,
        rms_threshold: float = 0.012,
        silence_hangover_sec: float = 0.85,
        min_speech_sec: float = 0.6,
        max_utterance_sec: float = 18.0,
        partial_interval_sec: float = 1.0,
        partial_pause_sec: float = 0.3,
    ) -> None:
        self.partial_interval_sec = partial_interval_sec
        self.partial_pause_sec = partial_pause_sec
        self._partial_samples = 0  # buffer length at the last preview
        self._pause_previewed = False
        self.rms_threshold = rms_threshold
        self.silence_hangover_sec = silence_hangover_sec
        self.min_speech_sec = min_speech_sec
        self.max_utterance_sec = max_utterance_sec
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._silence = 0.0
        self._in_speech = False

    def _take(self) -> np.ndarray | None:
        audio = None
        if self._chunks and self._samples / 16000.0 >= self.min_speech_sec:
            audio = np.concatenate(self._chunks, axis=0)
        self._chunks = []
        self._samples = 0
        self._silence = 0.0
        self._in_speech = False
        self._partial_samples = 0
        self._pause_previewed = False
        return audio

    def poll_partial(self) -> np.ndarray | None:
        """Return the unfinished utterance when a live preview is due, without consuming it.

        Due every `partial_interval_sec` while someone talks, and once at the start of each pause so
        the last words show before the full silence hangover has passed.
        """
        if not self._in_speech or self._samples / 16000.0 < self.min_speech_sec:
            return None
        if self._silence >= self.partial_pause_sec:
            if self._pause_previewed:
                return None
            self._pause_previewed = True
        elif self._silence > 0 or (self._samples - self._partial_samples) / 16000.0 < self.partial_interval_sec:
            return None
        self._partial_samples = self._samples
        return np.concatenate(self._chunks, axis=0)

    def feed(self, chunk_16k: np.ndarray) -> np.ndarray | None:
        """Add one chunk; return a finished utterance when silence or the length cap ends it."""
        rms = float(np.sqrt(np.mean(chunk_16k**2))) if len(chunk_16k) else 0.0
        if rms >= self.rms_threshold:
            self._in_speech = True
            self._silence = 0.0
            self._pause_previewed = False
        elif self._in_speech:
            self._silence += len(chunk_16k) / 16000.0
        else:
            return None
        self._chunks.append(chunk_16k)
        self._samples += len(chunk_16k)
        if self._silence >= self.silence_hangover_sec or self._samples / 16000.0 >= self.max_utterance_sec:
            return self._take()
        return None

    def idle(self, seconds: float) -> np.ndarray | None:
        """Count time with no audio packets as silence.

        WASAPI loopback sends nothing while no app is playing sound, so without this the last
        utterance would wait in the buffer until the next sound and get glued onto it.
        """
        if not self._in_speech:
            return None
        self._silence += seconds
        if self._silence >= self.silence_hangover_sec:
            return self._take()
        return None

    def flush(self) -> np.ndarray | None:
        """Force out whatever is buffered (hotkey), if it is long enough to be speech."""
        return self._take()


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


def select_loopback_device(
    loopback_devices: list[dict],
    default_output_name: str,
    speaker_device: str | None = None,
) -> dict:
    """Pick the loopback device to capture.

    - `speaker_device` given: case-insensitive substring match on the device name
      (e.g. "AB13X"), so capture no longer follows whatever Windows' default output is.
    - Otherwise: the loopback twin of the Windows default output device.
    Raises ValueError (listing the available devices) when nothing or more than one matches.
    """
    names = [str(d["name"]) for d in loopback_devices]
    available = "\n  - ".join(names) or "(none)"
    if speaker_device:
        wanted = speaker_device.strip().lower()
        matches = [d for d in loopback_devices if wanted in str(d["name"]).lower()]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ValueError(
                f"Không tìm thấy loa khớp '{speaker_device}'. Các loa loopback hiện có:\n  - {available}"
            )
        listed = "\n  - ".join(str(d["name"]) for d in matches)
        raise ValueError(f"'{speaker_device}' khớp nhiều loa, hãy ghi rõ hơn:\n  - {listed}")

    for d in loopback_devices:
        if default_output_name in str(d["name"]):
            return d
    raise ValueError(
        f"Không tìm thấy loopback cho loa mặc định '{default_output_name}'. Các loa hiện có:\n  - {available}"
    )


def list_loopback_devices() -> tuple[list[dict], str]:
    """Return (loopback devices, Windows default output name) via pyaudiowpatch."""
    import pyaudiowpatch as pyaudio

    with pyaudio.PyAudio() as p:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_name = str(p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])["name"])
        return list(p.get_loopback_device_info_generator()), default_name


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
        speaker_device: str | None = None,
        on_partial: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.on_segment = on_segment
        self.on_partial = on_partial
        self.speaker_device = speaker_device
        self.rms_threshold = rms_threshold
        self.silence_hangover_sec = silence_hangover_sec
        self.min_speech_sec = min_speech_sec
        self.max_utterance_sec = max_utterance_sec

        self._stop_event = threading.Event()
        self._flush_event = threading.Event()
        self._flush_done = threading.Event()
        self._flush_done.set()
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
        self._flush_done.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def flush_now(self) -> threading.Event:
        """Force-emit whatever speech is currently buffered (e.g., on Ctrl+Shift+Q).

        Returns an event that is set once the capture thread has handled the flush,
        i.e. the buffered segment (if any) has already been passed to `on_segment`.
        """
        self._flush_done.clear()
        self._flush_event.set()
        if self._thread is None or not self._thread.is_alive():
            self._flush_event.clear()
            self._flush_done.set()
        return self._flush_done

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
            default_output = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            try:
                default_speakers = select_loopback_device(
                    list(p.get_loopback_device_info_generator()),
                    str(default_output["name"]),
                    self.speaker_device,
                )
            except ValueError as exc:
                self._device_name = f"Lỗi chọn loa: {exc}"
                self._flush_done.set()
                return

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

            segmenter = UtteranceSegmenter(
                rms_threshold=self.rms_threshold,
                silence_hangover_sec=self.silence_hangover_sec,
                min_speech_sec=self.min_speech_sec,
                max_utterance_sec=self.max_utterance_sec,
            )

            def _manual_flush() -> None:
                self._flush_event.clear()
                audio = segmenter.flush()
                if audio is not None:
                    self._emit([audio])
                self._flush_done.set()

            def _preview() -> None:
                if self.on_partial is not None:
                    partial = segmenter.poll_partial()
                    if partial is not None:
                        self.on_partial(partial)

            last_packet = time.perf_counter()
            try:
                while not self._stop_event.is_set():
                    try:
                        raw = frame_q.get(timeout=0.1)
                    except queue.Empty:
                        if self._flush_event.is_set():
                            _manual_flush()
                        else:
                            audio = segmenter.idle(time.perf_counter() - last_packet)
                            last_packet = time.perf_counter()
                            if audio is not None:
                                self._emit([audio])
                            else:
                                _preview()
                        continue
                    last_packet = time.perf_counter()

                    audio = segmenter.feed(_resample_to_16k_mono(raw, channels, rate))
                    if audio is not None:
                        self._emit([audio])
                    else:
                        _preview()
                    if self._flush_event.is_set():
                        _manual_flush()
            finally:
                self._flush_done.set()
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
