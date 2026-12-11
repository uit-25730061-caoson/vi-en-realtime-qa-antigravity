"""Experiment 2: Profile RTX 5060 8GB VRAM and faster-whisper inference latency."""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stt_engine import LocalWhisperEngine


def query_vram_mib() -> int | None:
    """Query current GPU memory usage in MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile RTX 5060 VRAM & STT latency")
    parser.add_argument("--model", default="large-v3-turbo", help="faster-whisper model size")
    parser.add_argument("--compute-type", default="int8_float16", help="CTranslate2 compute type")
    parser.add_argument("--duration", type=float, default=6.0, help="Synthetic utterance seconds")
    parser.add_argument("--runs", type=int, default=5, help="Number of timed inference runs")
    args = parser.parse_args()

    vram_before = query_vram_mib()
    t0 = time.perf_counter()
    engine = LocalWhisperEngine(
        model_size=args.model,
        device="cuda",
        compute_type=args.compute_type,
        beam_size=2,
    )
    engine.load()
    load_sec = time.perf_counter() - t0
    vram_loaded = query_vram_mib()

    # Synthetic 16kHz harmonic signal to force full Whisper encoder+decoder pass
    t = np.linspace(0.0, args.duration, int(16000 * args.duration), dtype=np.float32)
    audio = (0.15 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * np.random.randn(len(t))).astype(np.float32)

    latencies_ms: list[float] = []
    peak_vram = vram_loaded or 0
    for i in range(args.runs):
        res = engine.transcribe(audio, vad_filter=False)
        latencies_ms.append(res.stt_latency_ms)
        cur_vram = query_vram_mib() or 0
        peak_vram = max(peak_vram, cur_vram)
        print(f"Run {i + 1}/{args.runs}: {res.stt_latency_ms:.1f} ms | VRAM: {cur_vram} MiB")

    print("=" * 60)
    print(f"Model         : {args.model} ({engine.device} / {engine.compute_type})")
    print(f"Model Load    : {load_sec:.2f} s")
    print(f"VRAM Baseline : {vram_before} MiB -> Loaded: {vram_loaded} MiB -> Peak: {peak_vram} MiB")
    print(f"STT P50 / Max : {statistics.median(latencies_ms):.1f} ms / {max(latencies_ms):.1f} ms")
    print("=" * 60)


if __name__ == "__main__":
    main()
