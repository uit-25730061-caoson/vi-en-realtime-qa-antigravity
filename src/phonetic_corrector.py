"""Sub-15ms Vietnamese-to-English phonetic & fuzzy AI terminology corrector."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

try:
    from rapidfuzz import fuzz as _rapidfuzz
except ImportError:  # pragma: no cover - optional speedup
    _rapidfuzz = None


DEFAULT_GLOSSARY_PATH = Path(__file__).resolve().parent.parent / "config" / "ai_glossary_vi_en.json"


@dataclass
class CorrectionResult:
    """Result of normalizing a raw Vi-En transcript."""

    raw_text: str
    corrected_text: str
    replacements: list[tuple[str, str]] = field(default_factory=list)
    latency_ms: float = 0.0


class PhoneticAICorrector:
    """Fast two-stage domain corrector:
    1. Compiled longest-match-first Vietnamese phonetic regex mapping.
    2. Optional fuzzy casing/spelling normalization against canonical + slide terms.
    """

    def __init__(
        self,
        glossary_path: str | Path | None = None,
        extra_terms: Iterable[str] | None = None,
        fuzzy_threshold: float = 88.0,
    ) -> None:
        path = Path(glossary_path) if glossary_path else DEFAULT_GLOSSARY_PATH
        data = json.loads(path.read_text(encoding="utf-8"))

        self.phonetic_map: dict[str, str] = {
            k.lower(): v for k, v in data.get("phonetic_map", {}).items()
        }
        canonical = list(data.get("canonical_terms", []))
        if extra_terms:
            canonical.extend(extra_terms)

        # Deduplicate canonical terms preserving order
        seen: set[str] = set()
        self.canonical_terms: list[str] = []
        for term in canonical:
            key = term.lower()
            if key not in seen and len(term) >= 2:
                seen.add(key)
                self.canonical_terms.append(term)

        self.canonical_lookup: dict[str, str] = {t.lower(): t for t in self.canonical_terms}
        # Everyday Vietnamese phrases ("rắc rối", "bãi rác", ...) whose syllables must not be
        # rewritten into AI terms even though a short phonetic key ("rắc", "rác") matches them.
        self._protected_regex = self._compile_phrase_regex(data.get("protected_phrases", []))
        self.fuzzy_threshold = fuzzy_threshold
        self._phonetic_regex = self._compile_phonetic_regex(self.phonetic_map)

    @staticmethod
    def _compile_phonetic_regex(phonetic_map: dict[str, str]) -> re.Pattern[str] | None:
        if not phonetic_map:
            return None
        # Longest phrases first so "phai tun ning" matches before "phai tun"
        sorted_keys = sorted(phonetic_map.keys(), key=len, reverse=True)
        escaped = [re.escape(k) for k in sorted_keys]
        pattern = r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)"
        return re.compile(pattern, flags=re.IGNORECASE)

    @staticmethod
    def _compile_phrase_regex(phrases: Iterable[str]) -> re.Pattern[str] | None:
        keys = sorted({p.strip().lower() for p in phrases if p and p.strip()}, key=len, reverse=True)
        if not keys:
            return None
        pattern = r"(?<!\w)(" + "|".join(re.escape(k) for k in keys) + r")(?!\w)"
        return re.compile(pattern, flags=re.IGNORECASE)

    def correct(self, text: str) -> CorrectionResult:
        """Apply phonetic replacement + fuzzy canonical restoration and measure latency."""
        t0 = time.perf_counter()
        if not text or not text.strip():
            return CorrectionResult(raw_text=text, corrected_text=text, latency_ms=0.0)

        replacements: list[tuple[str, str]] = []
        working = text

        # Stage 1: Exact Vietnamese-accented phonetic phrase mapping
        if self._phonetic_regex is not None:
            protected_spans = self._protected_spans(working)

            def _replace_match(m: re.Match[str]) -> str:
                matched = m.group(0)
                start, end = m.span()
                if self._in_spans(start, end, protected_spans):
                    return matched
                target = self.phonetic_map[matched.lower()]
                if matched != target:
                    replacements.append((matched, target))
                return target

            working = self._phonetic_regex.sub(_replace_match, working)

        # Stage 2: ASCII token casing & close fuzzy recovery against canonical + slide terms
        stage2_protected = self._protected_spans(working)

        def _fix_ascii_token(m: re.Match[str]) -> str:
            tok = m.group(0)
            if self._in_spans(m.start(), m.end(), stage2_protected):
                return tok
            low = tok.lower()
            if low in self.canonical_lookup:
                canonical = self.canonical_lookup[low]
                if tok != canonical:
                    replacements.append((tok, canonical))
                return canonical

            # Only fuzzy-match longer ASCII tokens (>=5 chars) to avoid false positives on Vietnamese words
            if len(tok) >= 5 and tok.isascii():
                best_term, best_score = self._best_fuzzy_match(low)
                if best_term and best_score >= self.fuzzy_threshold:
                    replacements.append((tok, best_term))
                    return best_term
            return tok

        working = re.sub(r"\b[A-Za-z][A-Za-z0-9_-]{1,}\b", _fix_ascii_token, working)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return CorrectionResult(
            raw_text=text,
            corrected_text=working,
            replacements=replacements,
            latency_ms=round(latency_ms, 3),
        )

    def _protected_spans(self, text: str) -> list[tuple[int, int]]:
        if self._protected_regex is None:
            return []
        return [pm.span() for pm in self._protected_regex.finditer(text)]

    @staticmethod
    def _in_spans(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
        return any(ps <= start and end <= pe for ps, pe in spans)

    def _best_fuzzy_match(self, token_lower: str) -> tuple[str | None, float]:
        best_term: str | None = None
        best_score = 0.0
        for term in self.canonical_terms:
            if " " in term or len(term) < 4:
                continue
            cand = term.lower()
            if abs(len(cand) - len(token_lower)) > 2:
                continue
            if _rapidfuzz is not None:
                score = float(_rapidfuzz.ratio(token_lower, cand))
            else:
                score = SequenceMatcher(None, token_lower, cand).ratio() * 100.0
            if score > best_score:
                best_score = score
                best_term = term
        return best_term, best_score
