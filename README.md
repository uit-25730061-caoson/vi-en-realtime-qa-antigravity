# Vi-En Real-Time Q&A Assistant: Slide-Grounded Speech-to-Insight on Consumer 8GB GPUs

<p align="center">
  <a href="https://www.uit.edu.vn/"><img src="https://img.shields.io/badge/University-UIT--VNU--HCM-0052cc.svg" alt="UIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python 3.12"></a>
  <a href="#hardware--8gb-vram-budget"><img src="https://img.shields.io/badge/Target%20GPU-RTX%205060%208GB-76B900.svg" alt="RTX 5060 8GB"></a>
  <a href="docs/04-antigravity-integration.md"><img src="https://img.shields.io/badge/Bridge-Antigravity%20Direct-8B5CF6.svg" alt="Antigravity Bridge"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  <a href="README-vi.md"><img src="https://img.shields.io/badge/Language-Ti%E1%BA%BFng%20Vi%E1%BB%87t-red.svg" alt="Tiếng Việt"></a>
</p>

---

## Executive Overview

This repository hosts the research prototype, experimental benchmarks, and engineering codebase for **Slide-Grounded, Low-Latency Vietnamese–English Code-Switching Q&A Assistance** developed at the **University of Information Technology (UIT — VNU-HCM)**.

During live AI/CS technical presentations on Microsoft Teams, instructors frequently ask Vietnamese questions dense with English terminology (*LoRA, RAG, KV-Cache, FlashAttention, Transformer, F1-score, overfitting*). Standard ASR pipelines either mis-transcribe Vietnamese-accented English terms into broken Vietnamese phonetics or exceed consumer 8GB VRAM budgets. This project builds a **100% local-audio streaming pipeline** on an **RTX 5060 8GB** GPU with dynamic slide hotword biasing, a sub-15ms phonetic domain corrector, and a 1-hotkey **Antigravity Bridge** enforcing glanceable 3-bullet micro-cues.

### Key Highlights
* **100% Local-First Audio Privacy:** Captures Microsoft Teams speaker audio via Windows **WASAPI Loopback** and transcribes locally on RTX 5060 (`faster-whisper` INT8/FP16) — zero raw audio ever leaves the machine.
* **Zero-Shot Slide Hotword Biasing:** Parses `.pptx`, `.pdf`, or `.md` decks pre-session to extract English AI terminology and inject `initial_prompt` / `hotwords` without fine-tuning.
* **Sub-15ms Phonetic Domain Corrector:** Recovers Vietnamese-accented phonetic drift (*"lô ra"* → `LoRA`, *"rắc"* → `RAG`, *"ép một sco"* → `F1-score`) at **P50 = 0.017 ms / P95 = 0.296 ms**.
* **Direct Antigravity Bridge (`Ctrl + Shift + Q`):** Retrieves top-2 relevant slide chunks, packages a 3-bullet glanceable prompt, focuses Antigravity, pastes, and submits automatically.

---

## System Architecture

```text
Microsoft Teams Audio (Instructor Voice)          Presentation Deck (.pptx / .pdf / .md)
              │                                                     │
              ▼                                                     ▼
   [WASAPI Loopback Capture]                             [Slide Context Extractor]
   ├── 16kHz Mono Resampling                             ├── Per-Slide Chunks (Retrieval)
   └── Energy / Hangover VAD                             └── Ranked AI Hotwords (STT Bias)
              │                                                     │
              ▼                                                     │
   [Local faster-whisper (RTX 5060 8GB)] ◄────── initial_prompt ────┤
   └── large-v3-turbo (int8_float16, ~2.5 GB VRAM)                  │
              │                                                     │
              ▼                                                     │
   [Phonetic + Fuzzy AI Corrector (<15ms)] ◄──── slide glossary ────┤
   ├── Compiled Vi->En Phonetic Map                                 │
   └── Fuzzy Canonical Term Recovery                                │
              │                                                     │
              ▼                                                     │
   [Always-on-Top Glanceable HUD (Tkinter)]                         │
              │ (1-Hotkey: Ctrl + Shift + Q)                        │
              ▼                                                     │
   [Context-Aware Antigravity Bridge] ◄──────── top-2 slide hits ───┘
   └── Clipboard + Window Focus + Auto-Submit (3-Bullet Micro-Cue Prompt)
```

---

## Seed Benchmark & Hardware Profiling Results

### Experiment 1 — Vi-En AI Terminology Correction (Seed Benchmark)
Evaluated on [`data/benchmark/sample_ai_qa_dataset.json`](data/benchmark/sample_ai_qa_dataset.json) (12 Vietnamese–English AI defense questions, 45 technical AI terms):

| Configuration | WER (%) ↓ | AI-Term Error Rate (TER %) ↓ | Corrector P50 (ms) | Corrector P95 (ms) |
|---|---:|---:|---:|---:|
| Baseline Noisy Vi-En ASR | 82.38% | 100.00% | — | — |
| **+ Phonetic & Fuzzy AI Corrector (Ours)** | **0.00%** | **0.00%** | **0.026 ms** | **0.082 ms** |

### Experiment 2 — Real Measured RTX 5060 8GB Footprint (`large-v3-turbo`, `int8_float16`)
Measured via [`scripts/profile_rtx5060.py`](scripts/profile_rtx5060.py) on 6.0-second full-decode audio (see [`reports/exp2_rtx5060_profile.md`](reports/exp2_rtx5060_profile.md)):

| Metric | Measured on RTX 5060 8GB | Target Ceiling |
|---|---:|---:|
| Net Model VRAM Delta | **+1,195 MiB (~1.17 GB)** | `< 3.0 GB` |
| Peak System VRAM (Windows + Model) | **2,550 MiB / 8,151 MiB (31.3%)** | `< 4,500 MiB` |
| Warm Full-Decode Latency (6s audio) | **221 – 304 ms (P50: 253.8 ms)** | `< 1,200 ms` |

---

## Hardware & 8GB VRAM Budget

Validated target environment:
- **GPU:** Colorful NVIDIA GeForce RTX 5060 (8,151 MiB VRAM, Blackwell)
- **OS / Runtime:** Windows 11, Python 3.12, CUDA / CTranslate2 `int8_float16`
- **Target VRAM Ceiling:** `< 4.5 GB` active footprint (leaving safe headroom for Teams video, PowerPoint, and Antigravity).

---

## Project Structure

```text
vi-en-realtime-qa-antigravity/
├── .github/workflows/ci.yml           # Automated pytest & seed benchmark CI
├── .env.example                       # Runtime configuration template
├── CONTRIBUTING.md                    # Branching, commit conventions & PR checklist
├── LICENSE                            # MIT License
├── README.md                          # English documentation (this file)
├── README-vi.md                       # Vietnamese documentation
├── pytest.ini                         # Pytest configuration
├── requirements.txt                   # Python dependencies
├── config/
│   └── ai_glossary_vi_en.json         # Vi->En AI phonetic & canonical glossary
├── data/
│   ├── raw/                           # Local-only spoken recordings (gitignored .wav)
│   └── benchmark/
│       └── sample_ai_qa_dataset.json  # Seed Vi-En AI defense Q&A benchmark
├── docs/
│   ├── 01-brainstorming-ideation.md   # Diverge -> Converge -> Refine ideation log
│   ├── 02-research-proposal.md        # Formal research proposal (RQs, hypotheses, ethics)
│   ├── 03-architecture-rtx5060.md     # System architecture & 8GB VRAM budget
│   ├── 04-antigravity-integration.md  # Antigravity bridge & glanceable prompt protocol
│   ├── code-standards.md              # Engineering & style standards
│   └── project-roadmap.md             # Weekly research & implementation roadmap
├── eval/
│   ├── benchmark_plan.md              # Detailed protocol for Experiments 1, 2, and 3
│   └── eval_ter_and_latency.py        # Reproducible WER, AI-TER & latency benchmark
├── notebooks/                         # Jupyter notebooks for EDA & error analysis
├── reports/                           # Research report drafts (MD / DOCX / PDF)
├── scripts/
│   └── profile_rtx5060.py             # Experiment 2: RTX 5060 VRAM & STT latency profiler
├── slide/                             # Presentation decks & defense slides
├── src/                               # Core production & research Python package
│   ├── slide_extractor.py
│   ├── phonetic_corrector.py
│   ├── audio_loopback.py
│   ├── stt_engine.py
│   ├── antigravity_bridge.py
│   ├── overlay_ui.py
│   └── app.py
└── tests/                             # Automated unit test suite
```

---

## Quickstart

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run Automated Tests & Seed Benchmark
```powershell
pytest -v
python eval/eval_ter_and_latency.py
```

### 3. Run Simulation Mode (No Teams Call Required)
```powershell
python -m src.app --simulate
```

### 4. Run Live Mode (Microsoft Teams → RTX 5060 → Antigravity)
```powershell
python -m src.app --slides path\to\your_slides.pptx --model large-v3-turbo --compute-type int8_float16
```
- Press **`Ctrl + Shift + Q`** when the instructor finishes asking a question.
- **Teams Screen-Sharing Rule:** Always select **Share Window** (PowerPoint/PDF only), never *Share Entire Screen*.

---

## Ethics & Academic Integrity

1. **Local-Only Audio:** Raw audio is processed solely in volatile RAM/VRAM and never transmitted to external cloud speech APIs.
2. **Intended Use:** Built as a real-time comprehension, bilingual accessibility, and low-latency HCI research prototype. Users must comply with institutional policies during graded oral assessments.
