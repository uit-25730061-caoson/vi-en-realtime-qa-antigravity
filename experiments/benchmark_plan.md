# Experimental Benchmark Plan

This document specifies the 3 core experiments designed to validate our hypotheses (`H1`, `H2`, `H3`) on the **RTX 5060 8GB** target platform.

---

## Experiment 1: AI-Term Error Rate (TER) & WER Ablation (RQ1 / H1)

- **Dataset:**
  - *Seed benchmark (included):* `experiments/sample_ai_qa_dataset.json` (12 realistic Vietnamese–English AI defense questions simulating common ASR phonetic drift).
  - *Full study target (2-week pilot):* 60–100 recorded spoken Vietnamese–English AI questions (recorded from UIT ML/DL/NLP seminar presentations, 16kHz mono `.wav`, local-only).
- **Ablation Configurations:**
  1. **C0 (Baseline):** `faster-whisper-large-v3-turbo` (`int8_float16`), no `initial_prompt`, no post-correction.
  2. **C1 (+Slide Hotwords):** Baseline + slide-extracted `initial_prompt` & `hotwords`.
  3. **C2 (+Phonetic Corrector):** Baseline + `PhoneticAICorrector` (`<15ms`).
  4. **C3 (Full System):** Baseline + Slide Hotwords + `PhoneticAICorrector`.
- **Primary Metrics:**
  - **AI-Term Error Rate (TER %):** Fraction of ground-truth English AI terms missing or mis-transcribed in the output.
  - **Word Error Rate (WER %):** Standard Levenshtein WER on normalized tokens.
  - **Corrector Overhead (ms):** P50 / P95 CPU runtime of `PhoneticAICorrector`.
- **Run Seed Evaluation:**
  ```powershell
  python experiments/eval_ter_and_latency.py
  ```

---

## Experiment 2: 5-Stage Latency & 8GB VRAM Profiling (RQ2 / H2)

- **Hardware:** Colorful NVIDIA GeForce RTX 5060 (8,151 MiB VRAM), Windows 11, running concurrently with Microsoft Teams + PowerPoint + Antigravity.
- **Measurements (across 30 live/replayed 5–12s questions):**
  - `T1`: WASAPI frame capture & resampling
  - `T2`: VAD hangover / hotkey flush
  - `T3`: `faster-whisper` inference (`beam_size=1` vs `beam_size=2`, `int8_float16` vs `float16`)
  - `T4`: `PhoneticAICorrector` + slide chunk retrieval
  - `T5`: `AntigravityBridge` focus + paste + submit
  - **Peak VRAM (MiB)** sampled via `nvidia-smi` every 500ms.
- **Success Criterion:** P95 `(T3 + T4 + T5) < 1.5s`, Total End-to-End `< 2.5s`, Peak VRAM `< 4,600 MiB`.

---

## Experiment 3: Slide-Grounded Glanceability vs. Raw Prompting (RQ3 / H3)

- **Protocol:** Present 15 AI defense questions to Antigravity under two conditions:
  - **Condition A (Raw):** Uncorrected ASR text pasted directly without slide snippet or length constraint.
  - **Condition B (Ours):** Cleaned Vi-En question + top-2 retrieved slide snippets + 3-bullet (`<=18 words/bullet`) glanceable constraint.
- **Rubric (1–5 scale, blind scoring):**
  1. **Slide Grounding Accuracy** (does the answer cite the exact numbers/formulas from the presenter's deck?)
  2. **Glanceability / Scan Time** (seconds required for a presenter to read and begin speaking naturally)
  3. **Terminology Fidelity** (zero hallucinated or mis-interpreted AI terms)
