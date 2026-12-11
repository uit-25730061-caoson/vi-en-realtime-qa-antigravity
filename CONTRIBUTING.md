# Contributing Guidelines

Thank you for collaborating on **Vi-En Real-Time Q&A Assistant (Antigravity Bridge)**!

## Branching Strategy
- `main`: Stable, verified research & MVP baseline (all tests & seed benchmark passing).
- `feat/<topic>`: New pipeline features or Antigravity bridge enhancements (e.g., `feat/speculative-retrieval`).
- `exp/<experiment>`: New benchmark datasets, ablation runs, or RTX 5060 profiling scripts.
- `docs/<topic>`: Proposal updates, paper drafts, or architecture diagrams.

## Conventional Commits
Use clear prefixes:
- `feat:` new functionality
- `fix:` bug fix
- `exp:` experiment scripts, datasets, or profiling results
- `docs:` documentation or research proposal updates
- `test:` unit/integration tests
- `chore:` CI, config, or housekeeping

## Pre-PR Verification Checklist
1. Run `pytest -v` and confirm all tests pass.
2. Run `python eval/eval_ter_and_latency.py` and verify corrector P95 latency stays `< 15 ms`.
3. Never commit raw `.wav`/`.mp3` meeting recordings or private transcripts (enforced by `.gitignore`).
