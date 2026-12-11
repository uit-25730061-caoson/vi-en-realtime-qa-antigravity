"""Experiment 1 (Seed): Evaluate WER, AI-Term Error Rate (TER), and Corrector Latency."""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phonetic_corrector import PhoneticAICorrector


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[0-9A-Za-zÀ-ỹ_-]+", text.lower())


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = _norm_tokens(reference)
    hyp = _norm_tokens(hypothesis)
    if not ref:
        return 0.0
    # Standard Levenshtein DP
    dp = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h in enumerate(hyp, start=1):
            temp = dp[j]
            cost = 0 if r == h else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[-1] / len(ref)


def compute_ter(hypothesis: str, ai_terms: list[str]) -> tuple[int, int]:
    """Return (missed_terms, total_terms) checking case-insensitive term presence."""
    hyp_low = hypothesis.lower()
    missed = 0
    for term in ai_terms:
        if term.lower() not in hyp_low:
            missed += 1
    return missed, len(ai_terms)


def main() -> None:
    dataset_path = Path(__file__).resolve().parent / "sample_ai_qa_dataset.json"
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))
    corrector = PhoneticAICorrector()

    base_wers: list[float] = []
    fixed_wers: list[float] = []
    base_missed = 0
    fixed_missed = 0
    total_terms = 0
    latencies_ms: list[float] = []

    for item in samples:
        raw = item["noisy_asr"]
        gt = item["ground_truth"]
        terms = item["ai_terms"]

        res = corrector.correct(raw)
        latencies_ms.append(res.latency_ms)

        base_wers.append(compute_wer(gt, raw))
        fixed_wers.append(compute_wer(gt, res.corrected_text))

        bm, tt = compute_ter(raw, terms)
        fm, _ = compute_ter(res.corrected_text, terms)
        base_missed += bm
        fixed_missed += fm
        total_terms += tt

    avg_base_wer = statistics.mean(base_wers) * 100.0
    avg_fixed_wer = statistics.mean(fixed_wers) * 100.0
    base_ter = (base_missed / total_terms) * 100.0
    fixed_ter = (fixed_missed / total_terms) * 100.0
    p50_ms = statistics.median(latencies_ms)
    p95_ms = sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))]

    print("=" * 64)
    print("Experiment 1 (Seed Benchmark): Vi-En AI Terminology Correction")
    print("=" * 64)
    print(f"Samples evaluated : {len(samples)} questions ({total_terms} AI terms)")
    print(f"Baseline WER      : {avg_base_wer:6.2f}%  ->  +Corrector WER : {avg_fixed_wer:6.2f}%")
    print(f"Baseline AI-TER   : {base_ter:6.2f}%  ->  +Corrector TER : {fixed_ter:6.2f}%")
    print(f"Corrector Latency : P50 = {p50_ms:.3f} ms | P95 = {p95_ms:.3f} ms (budget < 15 ms)")
    print("=" * 64)


if __name__ == "__main__":
    main()
