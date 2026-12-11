# Experiment 2 Report: RTX 5060 8GB VRAM & Full-Decode STT Profiling

## Hardware & Software Environment
- **GPU:** Colorful NVIDIA GeForce RTX 5060 (8,151 MiB VRAM, Blackwell architecture)
- **Driver:** 621.40 (Windows 11)
- **Runtime:** Python 3.12.10, `faster-whisper 1.2.1`, `ctranslate2 4.8.1`, `nvidia-cublas-cu12 12.9.2.10`, `nvidia-cudnn-cu12 9.29.0.40`
- **Model Configuration:** `large-v3-turbo`, `device="cuda"`, `compute_type="int8_float16"`, `beam_size=2`, `vad_filter=False` (forcing full encoder + decoder execution on a 6.0-second 16kHz audio clip).

---

## Measured Results (`scripts/profile_rtx5060.py`)

| Metric | Measured Value | Target Budget | Status |
|---|---:|---:|:---:|
| Cached Model Load Time | `5.11 s` | `< 15 s` | Pass |
| System Baseline VRAM (Windows + Antigravity) | `1,355 MiB` | — | — |
| VRAM After Model Load | `2,508 MiB` | `< 4,500 MiB` | Pass |
| **Peak Active VRAM (During Full Decode)** | **`2,550 MiB` (31.3% of 8GB)** | `< 4,500 MiB` | **Pass** |
| **Net Model VRAM Delta** | **`+1,195 MiB` (~1.17 GB)** | `< 3.0 GB` | **Pass** |
| Run 1 Latency (Cold Blackwell CUDA/cuDNN JIT) | `22,880.9 ms` | — | Mitigated via startup warmup |
| **Warm Steady-State Latency (Runs 2–5, 6s audio)** | **221.2 – 303.9 ms (P50: 253.8 ms)** | `< 1,200 ms` | **Pass (23.6× real-time)** |
| Phonetic + Fuzzy AI Corrector Latency (`rapidfuzz`) | `P50 = 0.026 ms / P95 = 0.082 ms` | `< 15 ms` | **Pass** |

---

## Key Empirical Finding: Blackwell Cold-Start JIT Mitigation

On the first inference pass (`Run 1`), CUDA/cuDNN kernel JIT compilation on RTX 5060 incurred a **22.88-second** one-time stall, whereas all subsequent full-decode passes completed in **221–304 ms**.

**Engineering Fix Applied:** Added an automatic 1-second silent warmup pass inside `LocalWhisperEngine.load(warmup=True)` (`src/stt_engine.py`). This shifts kernel compilation to pre-session startup so the very first live instructor question is transcribed in **~0.25 seconds**.
