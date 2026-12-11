# Project Roadmap (4-Week Research & Engineering Plan)

| Phase | Timeline | Deliverables | Verification Gate |
|---|---|---|---|
| **Phase 1: Ideation & MVP Baseline** | Week 1 *(Done)* | Structured ideation log, Research Proposal, RTX 5060 architecture, core MVP (`src/`), Seed Benchmark (Exp 1), CI & unit tests. | `pytest` 100% pass; Seed TER `100% -> 0%`; P95 `< 1 ms`. |
| **Phase 2: Real Spoken Vi-En Benchmark** | Week 2 | Record 60–100 spoken Vi-En AI defense questions (local-only `.wav`), run full 4-way ablation (`C0..C3`) with `faster-whisper-large-v3-turbo` on RTX 5060. | Quantified WER & AI-TER table across `C0..C3` saved in `reports/`. |
| **Phase 3: Latency & VRAM Profiling** | Week 3 | Run `scripts/profile_rtx5060.py` concurrently with Microsoft Teams + PowerPoint + Antigravity; tune VAD hangover & `beam_size`. | Peak VRAM `< 4.5 GB`; End-to-End trigger `< 2.5s`. |
| **Phase 4: HCI Glanceability & Report** | Week 4 | Evaluate 3-bullet micro-cue vs. raw prompting (Exp 3), draft final UIT academic report (`reports/`) and defense deck (`slide/`). | Complete reproducible report + live demo video. |
