# Vi-En Real-Time Q&A Assistant for AI Presentations (Antigravity Bridge)

> **Slide-Grounded, Low-Latency Vietnamese–English Code-Switching Speech-to-Insight on Consumer 8GB GPU**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Target GPU](https://img.shields.io/badge/GPU-RTX%205060%208GB-76B900.svg)](#hardware--resource-budget)
[![Local-First Audio](https://img.shields.io/badge/Privacy-100%25%20Local%20Audio-success.svg)](#ethics--privacy-design)

---

## Research Pitch (Two-Sentence Summary)

> **Problem:** Real-time speech recognition systems frequently fail on Vietnamese–English code-switching in AI/CS technical presentations (mis-transcribing terms such as *LoRA*, *RAG*, *KV-Cache*, *F1-score*, *Transformer*) while incurring high latency or exceeding consumer 8GB VRAM budgets.  
> **Insight:** We build a 100% local-audio, slide-grounded streaming pipeline on an 8GB GPU (RTX 5060) combining slide-extracted hotword biasing, a sub-15ms Vietnamese-to-English phonetic domain corrector, and a direct context-aware bridge to **Antigravity**, substantially reducing AI-Term Error Rate (TER) while maintaining conversational latency (<2.5s).

---

## Repository Structure

```text
.
├── README.md                          # Project overview, research pitch & quickstart
├── requirements.txt                   # Python dependencies
├── config/
│   └── ai_glossary_vi_en.json         # Vietnamese-accented phonetic -> English AI terminology map
├── docs/
│   ├── 01-brainstorming-ideation.md   # Structured ideation log (Diverge -> Converge -> Refine)
│   ├── 02-research-proposal.md        # Formal research proposal (RQs, hypotheses, methodology, ethics)
│   ├── 03-architecture-rtx5060.md     # System architecture, latency stages & 8GB VRAM budget
│   └── 04-antigravity-integration.md  # Antigravity window bridge & glanceable micro-cue protocol
├── src/
│   ├── slide_extractor.py             # Extracts slide chunks & AI English hotwords (.pptx/.pdf/.md)
│   ├── phonetic_corrector.py          # Sub-15ms Vi->En AI terminology phonetic & fuzzy corrector
│   ├── audio_loopback.py              # Windows WASAPI loopback capture (Teams speaker) + VAD
│   ├── stt_engine.py                  # Local faster-whisper engine (INT8/FP16) with hotword biasing
│   ├── antigravity_bridge.py          # Context-aware payload builder & Antigravity auto-injection
│   ├── overlay_ui.py                  # Always-on-top glanceable Tkinter HUD + hotkey trigger
│   └── app.py                         # Main CLI entrypoint (live mode & simulation mode)
├── experiments/
│   ├── benchmark_plan.md              # Protocol for 3 core experiments (TER/WER, Latency/VRAM, Glanceability)
│   ├── sample_ai_qa_dataset.json      # Seed benchmark of Vi-En AI defense questions
│   └── eval_ter_and_latency.py        # Reproducible evaluation script for TER, WER & latency
└── tests/
    ├── test_slide_extractor.py
    ├── test_phonetic_corrector.py
    └── test_antigravity_bridge.py
```

---

## Hardware & Resource Budget

Validated target hardware:
- **GPU:** Colorful NVIDIA GeForce RTX 5060 (8 GB VRAM, Blackwell)
- **OS:** Windows 11 (WASAPI Loopback support)
- **Python:** 3.12+
- **Target VRAM Ceiling:** `< 4.5 GB` during live presentation (leaving headroom for Microsoft Teams, PowerPoint/PDF, and Antigravity).

---

## Quickstart

### 1. Install remaining Windows audio/hotkey dependencies
Core ML dependencies (`torch`, `faster-whisper`, `ctranslate2`, `pymupdf`, `python-pptx`, `pyperclip`) are listed in `requirements.txt`. Install everything via:

```powershell
pip install -r requirements.txt
```

### 2. Run the automated benchmark (Experiment 1 — Seed TER/Latency)
```powershell
python experiments/eval_ter_and_latency.py
```

### 3. Run the MVP in Live Mode (Microsoft Teams → Local RTX 5060 STT → Antigravity)
```powershell
python -m src.app --slides path\to\your_slides.pptx --model large-v3-turbo --compute-type int8_float16
```

- When your instructor finishes asking a question on Teams, press **`Ctrl + Shift + Q`** (or click **Send to Antigravity** in the floating HUD).
- The tool cleans AI terminology, attaches the top relevant slide snippet, focuses the **Antigravity** window, pastes the structured prompt, and submits it automatically.
- **Screen-sharing safety:** In Microsoft Teams, always choose **Share Window** (PowerPoint/PDF only) — never *Share Entire Screen*.

### 4. Run in Dry-Run / Simulation Mode (without joining a Teams call)
```powershell
python -m src.app --simulate
```

---

## Ethics & Privacy Design

1. **100% Local Audio Processing:** Raw audio captured via WASAPI loopback is processed strictly in local RAM/VRAM on the RTX 5060 and never uploaded to third-party cloud speech APIs.
2. **Academic Integrity:** This system is designed as a **real-time comprehension & cognitive-support research prototype** (for clarifying misheard technical terms, supporting bilingual/ESL presenters, and studying low-latency HCI). Users must adhere to institutional rules for graded oral examinations.
