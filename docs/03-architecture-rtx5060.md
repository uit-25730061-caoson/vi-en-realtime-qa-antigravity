# 03 — System Architecture & RTX 5060 8GB Resource Budget

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    A["Microsoft Teams<br/>(Instructor Voice)"] -->|"WASAPI Loopback<br/>(16kHz Mono)"| B["Energy/Hangover VAD<br/>(Local CPU)"]
    S["Slides / Report<br/>(.pptx / .pdf / .md)"] -->|"Pre-Session Parse"| E["Slide Extractor<br/>(Chunks + AI Hotwords)"]
    B -->|"Utterance Chunk"| C["faster-whisper<br/>(RTX 5060 INT8/FP16)"]
    E -->|"Hotwords / initial_prompt"| C
    C -->|"Raw Vi-En Text"| D["Phonetic + Fuzzy<br/>AI Corrector (<15ms)"]
    E -->|"Dynamic Glossary"| D
    D -->|"Cleaned Question"| H["Always-on-Top HUD<br/>(Tkinter + Ctrl+Shift+Q)"]
    E -->|"Top-K Slide Context"| G["Antigravity Bridge<br/>(Payload + Auto-Submit)"]
    H -->|"1-Hotkey Trigger"| G
    G -->|"Glanceable 3-Bullet Prompt"| AG["Antigravity Window"]
```

---

## 2. RTX 5060 8GB VRAM Co-Execution Budget

Because the system runs **concurrently** with Microsoft Teams (video/screen share), PowerPoint/Browser, and Antigravity on a single **8,151 MiB** GPU, VRAM must be strictly bounded:

| Component | Device | Estimated VRAM | Notes |
|---|---|---:|---|
| Windows DWM + Teams Video + Screen Share | GPU | ~1.2 – 1.8 GB | Hardware video decode/encode |
| Antigravity / Electron UI | GPU | ~0.4 – 0.7 GB | Chromium compositor |
| `faster-whisper` (`large-v3-turbo`, `int8_float16`) | GPU (CUDA) | **~2.2 – 2.8 GB** | Best accuracy/speed trade-off for Vi-En |
| *Alternative:* `faster-whisper` (`medium`, `int8_float16`) | GPU (CUDA) | **~1.4 – 1.8 GB** | Ultra-safe fallback if running local demos |
| Phonetic Corrector + Slide Retrieval + HUD | CPU | 0 GB | `< 15 ms` latency, `< 150 MB` RAM |
| **Total Peak Footprint** | **RTX 5060 8GB** | **~3.8 – 5.3 GB** | **~2.8+ GB safety headroom** |

---

## 3. 5-Stage Latency Budget (Target: `< 2.5s` Trigger-to-First-Token)

| Stage | Component | Target Latency | Optimization Lever |
|---|---|---:|---|
| Stage 1 | WASAPI Loopback Frame Capture | 30–60 ms | 16kHz resampling via `numpy` |
| Stage 2 | VAD Hangover / Manual Hotkey Cut | 300–600 ms | Pressing `Ctrl+Shift+Q` immediately flushes current buffer |
| Stage 3 | `faster-whisper` Inference (`beam_size=1..2`) | 400–900 ms | CTranslate2 `int8_float16` on Blackwell Tensor Cores |
| Stage 4 | Phonetic + Slide Context Matching | < 15 ms | Compiled regex + `rapidfuzz` |
| Stage 5 | Antigravity Focus + Paste + Enter | 150–250 ms | Clipboard injection (`pyperclip` + `pyautogui`) |
| **Total** | **Voice End → Antigravity Generating** | **~0.9 – 1.8 s** | Leaves room for ~0.5–1.0s LLM TTFT |
