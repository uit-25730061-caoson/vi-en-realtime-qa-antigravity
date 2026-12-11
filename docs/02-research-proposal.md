# 02 — Research Proposal

## Title
**Slide-Grounded, Low-Latency Vietnamese–English Code-Switching Q&A Assistance on Consumer 8GB GPUs via Local Streaming ASR and Agent Bridging**

---

## 1. Problem Statement & Motivation

In Vietnamese university computer science and AI courses (e.g., Machine Learning, Deep Learning, NLP, Computer Vision), oral presentations and Q&A sessions on Microsoft Teams exhibit intense **intra-sentential Vietnamese–English code-switching**:

> *"Thầy muốn hỏi là khi em dùng **LoRA** để **fine-tune** mô hình **Transformer** thì **F1-score** tăng nhưng có bị **overfitting** hay **hallucination** khi ghép **RAG** không?"*

Existing real-time transcription and meeting assistants suffer from three coupled failure modes in this setting:
1. **Terminology Drift (High AI-Term Error Rate):** General-purpose ASR models frequently transcribe Vietnamese-accented English technical terms into phonetically similar Vietnamese words (*"lô ra"* instead of `LoRA`, *"rắc"* instead of `RAG`, *"ép một sco"* instead of `F1-score`), corrupting downstream LLM reasoning.
2. **Latency & Resource Contention:** Running heavy ASR + LLM pipelines exceeds consumer 8GB GPU VRAM (such as RTX 5060 8GB) when Microsoft Teams, screen sharing, and IDE/agent tools run concurrently.
3. **Cognitive Overload & Context Disconnect:** Raw transcript pasting forces presenters to switch windows, loses slide context, and yields verbose multi-paragraph responses that disrupt natural oral delivery.

---

## 2. Research Questions

- **RQ1 (Terminology Accuracy):** To what extent do *zero-shot slide-extracted hotword biasing* and *sub-15ms phonetic domain correction* reduce **AI-Term Error Rate (TER)** and **Word Error Rate (WER)** on Vietnamese–English AI Q&A speech compared to unadapted local Whisper?
- **RQ2 (Systems Efficiency):** Can a fully local audio-to-text pipeline (`WASAPI Loopback -> VAD -> faster-whisper INT8 -> Phonetic Corrector -> Antigravity Bridge`) consistently achieve **end-to-end trigger latency < 2.5 seconds** while staying strictly under a **4.5 GB VRAM ceiling** on an RTX 5060 8GB?
- **RQ3 (Human-Agent Interaction):** Does injecting **slide-grounded context + a 3-bullet glanceable micro-cue constraint** into Antigravity improve answer grounding and reduce presenter cognitive load compared to raw-question prompting?

---

## 3. Hypotheses

- **H1:** Combining dynamic slide hotword extraction with a Vietnamese-to-English phonetic AI glossary reduces AI-Term Error Rate (TER) by **>= 40% relative** over baseline `faster-whisper` with **< 15 ms** added CPU latency.
- **H2:** Using `faster-whisper` (`large-v3-turbo`, CTranslate2 `int8_float16`) with sliding-window VAD fits comfortably within **2.5–3.8 GB VRAM** on RTX 5060 8GB and achieves **P95 STT inference latency < 1.2s** for 5–12 second questions.
- **H3:** Slide-grounded 3-bullet micro-cue prompts produce higher factual alignment with the presenter's slides and shorter reading time (< 4 seconds to scan) than unconstrained prompts.

---

## 4. Methodology

### 4.1 Slide-Grounded Context & Hotword Extraction (`src/slide_extractor.py`)
- Parse presenter's `.pptx`, `.pdf`, or `.md` files once before the presentation.
- Extract:
  1. **Per-slide text chunks** (for fast keyword/TF-IDF matching against incoming questions).
  2. **Domain hotwords** (English technical terms, CamelCase identifiers, uppercase acronyms like `RAG`, `LoRA`, `CNN`, `LSTM`, `AdamW`, `BLEU`, `mAP`).
- Format top hotwords into an `initial_prompt` / `hotwords` hint for `faster-whisper`.

### 4.2 Local Streaming Audio & ASR (`src/audio_loopback.py`, `src/stt_engine.py`)
- Capture remote instructor audio directly from the Windows Teams output device via **WASAPI Loopback** (`pyaudiowpatch`), isolating the instructor's voice from room noise.
- Segment speech utterances using low-latency RMS/energy + hangover VAD.
- Transcribe locally on RTX 5060 8GB via `faster-whisper` (`int8_float16` quantization).

### 4.3 Sub-15ms Phonetic & Fuzzy AI-Term Corrector (`src/phonetic_corrector.py`)
- Two-stage deterministic + fuzzy normalization:
  1. **Phonetic Pattern Map (`config/ai_glossary_vi_en.json`):** Maps common Vietnamese-accented mis-transcriptions (e.g., `"lô ra"`, `"chăn pho mơ"`, `"bách pro pa gây sần"`, `"ép một sco"`) to canonical English AI terms (`LoRA`, `Transformer`, `backpropagation`, `F1-score`).
  2. **Slide-Guided Fuzzy Recovery (`rapidfuzz`):** Recovers project-specific acronyms and terms extracted from the presenter's own deck when ASR output is within a strict edit-distance threshold.

### 4.4 Context-Aware Antigravity Bridge (`src/antigravity_bridge.py`, `src/overlay_ui.py`)
- Maintain a lightweight always-on-top HUD showing live cleaned transcript + latency metrics.
- On hotkey (`Ctrl + Shift + Q`), automatically retrieve the top-1/top-2 most relevant slide chunks, wrap the cleaned question in a concise **Glanceable 3-Bullet Micro-Cue** prompt template, focus the **Antigravity** window, paste via clipboard, and submit.

---

## 5. Evaluation Plan (Summary)

Full protocol in [`experiments/benchmark_plan.md`](../experiments/benchmark_plan.md):
1. **Experiment 1 (NLP/ASR Ablation):** WER & AI-Term Error Rate (TER) on a Vietnamese–English AI Q&A dataset across 4 configurations (Baseline, +Hotwords, +Phonetic Corrector, Full).
2. **Experiment 2 (Systems Profiling):** 5-stage latency breakdown (P50/P95) and peak VRAM/GPU utilization on RTX 5060 8GB.
3. **Experiment 3 (HCI & Grounding Evaluation):** Blind rubric comparison of Antigravity responses (Raw Question vs. Slide-Grounded Micro-Cue Prompt).

---

## 6. Ethical Considerations & Limitations

- **Privacy:** All raw meeting audio stays strictly local in volatile memory and is discarded immediately after transcription.
- **Academic Integrity:** Intended for real-time technical comprehension, accessibility (ESL / hard-of-hearing presenters), and HCI research on low-latency cognitive support — not for circumventing closed-book exam policies.
- **Scope Limitation:** Initial evaluation focuses on Vietnamese–English AI/CS coursework terminology; generalization to medical or legal bilingual domains is left to future work.
