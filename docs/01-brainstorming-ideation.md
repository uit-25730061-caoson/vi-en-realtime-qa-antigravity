# 01 — Structured Research Ideation Log

This document records the systematic ideation process conducted using the **Research Idea Brainstorming** framework (`Diverge -> Converge -> Refine`) for building a real-time Vietnamese–English AI presentation Q&A assistant integrated with **Antigravity** on a consumer **RTX 5060 8GB** GPU.

---

## Starting Point & Constraints

- **Origin:** Practical pain point during online technical presentations on Microsoft Teams — instructors ask Vietnamese questions dense with English AI terminology, and the presenter needs real-time comprehension and rapid grounded cues via Antigravity.
- **Goal (Hybrid — Direction C):** Simultaneously deliver a working real-time tool AND a defensible academic research contribution (NCKH / capstone / workshop paper).
- **Hardware Constraint:** Colorful NVIDIA GeForce RTX 5060 (8 GB VRAM, Blackwell), Windows 11, co-executing with Microsoft Teams, PowerPoint/PDF, and Antigravity.
- **Linguistic Constraint:** Vietnamese base speech with frequent English AI/CS code-switching (*LoRA, RAG, KV-Cache, Transformer, Backpropagation, F1-score, Overfitting, Hallucination*).

---

## Phase 1: Diverge (10 Candidate Ideas Across Lenses)

| # | Candidate Idea | Ideation Framework | Core Mechanism |
|---|---|---|---|
| 1 | **Slide-Extracted Hotword Biasing** | Tension Hunting (Latency ↔ Term Accuracy) | Extract English AI terms from slides/PDF and inject them into `faster-whisper` `initial_prompt` / hotwords without fine-tuning. |
| 2 | **Sub-15ms Post-STT Phonetic Domain Corrector** | Failure Analysis & Boundary Probing | Fix Vietnamese-accented phonetic drift (*"lô ra"* → `LoRA`, *"rắc"* → `RAG`, *"ép một sco"* → `F1-score`) using a glossary-backed phonetic + fuzzy matcher. |
| 3 | **8GB VRAM Co-Execution Pipeline** | What Changed? (Blackwell 8GB + Turbo Whisper) | Run WASAPI Loopback + lightweight VAD + `whisper-large-v3-turbo` (INT8/FP16) under `<4.5 GB` VRAM ceiling alongside Teams. |
| 4 | **Semantic Question Endpointing** | Failure Analysis | Combine acoustic pause with lightweight interrogative/completeness cues so mid-sentence hesitation does not trigger premature submission. |
| 5 | **Context-Aware Antigravity Bridge** | Composition | Package `[Relevant Slide Snippet] + [Cleaned Vi-En Question] + [3-Bullet Glanceable Constraint]` and inject directly into Antigravity via global hotkey. |
| 6 | **Speculative Slide Retrieval** | Cross-Pollination (from Speculative Decoding) | Match partial streaming transcript chunks against slide text while the speaker is still talking so context is pre-fetched at utterance end. |
| 7 | **Zero-Fine-Tuning vs. Fine-Tuned Vi-ASR** | The Simplicity Test | Test whether zero-shot `whisper-large-v3-turbo` + slide hotwords + phonetic corrector matches/beats Vietnamese-only fine-tuned ASR on Vi-En AI code-switching. |
| 8 | **5-Stage End-to-End Latency Decomposition** | Decomposition | Measure P50/P95 across Audio Buffer, VAD, STT, Post-Correction, and Antigravity Bridge to identify true bottlenecks. |
| 9 | **Glanceable Micro-Cue Formatting** | Tension Hunting (Depth ↔ Cognitive Load) | Evaluate 3-bullet "anchor cues" vs. paragraph answers for presenter fluency and cognitive load. |
| 10 | **100% Local-Audio Privacy Architecture** | Stakeholder Rotation (Privacy/Ethics) | Process all meeting audio strictly on local RTX 5060; never transmit raw voice to cloud STT APIs. |

---

## Phase 2: Converge (Filtering to Top 3)

All 10 candidates were evaluated against 5 filters: **Explain-It Test**, **Problem-First Check**, **Simplicity Test**, **Stakeholder Check**, and **Feasibility on RTX 5060 8GB**.

1. **Winner (#1 — Selected):** *Slide-Grounded, Low-Latency Vi–En Code-Switching Q&A Assistant on Consumer 8GB GPU (Antigravity Bridge)* — combines #1, #2, #3, #5, #8, #10 into a cohesive system + 3 rigorous experiments.
2. **Runner-up (#2):** *Benchmarking & Fixing Vi–En AI Terminology Drift in Local Streaming ASR* — folded into Winner #1 as **Experiment 1 (TER & WER Ablation)**.
3. **Runner-up (#3):** *Speculative Slide-Grounded Q&A & Cognitive-Load Optimization* — folded into Winner #1 as **Experiment 2 (Latency Profiling)** and **Experiment 3 (Glanceability Evaluation)**.

---

## Phase 3: Refine (Winner Checklist)

- [x] **Two-sentence pitch:** Clear, jargon-bounded, measurable.
- [x] **Core tension resolved:** Real-time conversational latency (`<2.5s`) + strict `8GB` consumer VRAM vs. high Vietnamese–English AI terminology accuracy.
- [x] **Abstraction level:** Applied Systems + Speech/NLP Engineering (instantiated on Vi–En AI Q&A, generalizable to any bilingual technical domain).
- [x] **3 concrete experiments specified:** See [`experiments/benchmark_plan.md`](../experiments/benchmark_plan.md).
- [x] **Strongest objection anticipated:** *"Isn't a phonetic dictionary brittle compared to fine-tuning Whisper?"* → Rebuttal: Fine-tuning requires hundreds of hours of labeled Vi–En AI audio and still fails on *unseen* project-specific acronyms; dynamic slide extraction + phonetic normalization is zero-shot, adapts in <1 second to any new slide deck, and serves as a strong simple baseline (Simplicity Test).
