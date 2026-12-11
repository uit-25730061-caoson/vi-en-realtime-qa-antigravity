# Code Standards & Engineering Conventions

This repository follows the modular research-engineering standards established across our UIT AI/ML projects:

## 1. Python Style & Typing
- Target **Python 3.12+** with `from __future__ import annotations`.
- All public functions and dataclasses must include explicit type hints and concise docstrings.
- Keep modules single-responsibility and under ~250 lines where practical.

## 2. Hardware & Optional Dependency Safety
- Core logic (`slide_extractor`, `phonetic_corrector`, `antigravity_bridge` payload builder) must remain **CPU-testable** in CI without requiring a physical GPU or Windows audio hardware.
- Hardware-specific packages (`pyaudiowpatch`, `pyautogui`, `pygetwindow`, `keyboard`, `faster-whisper`) are imported lazily inside runtime methods so unit tests and cross-platform CI run cleanly.

## 3. Latency & Privacy Invariants
- `PhoneticAICorrector.correct()` must maintain **P95 latency < 15 ms** on CPU.
- No raw audio files (`*.wav`, `*.mp3`, `*.m4a`) or live meeting transcripts may ever be committed to Git.
