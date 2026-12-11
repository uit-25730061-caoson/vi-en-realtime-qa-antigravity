"""Extract per-slide text chunks and English AI hotwords from .pptx, .pdf, or .md files."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Matches English technical terms, acronyms (RAG, LoRA, F1-score, KV-Cache, AdamW, etc.)
_TECH_TERM_RE = re.compile(
    r"\b(?:[A-Z]{2,}(?:-[A-Za-z0-9]+)?|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+-[A-Za-z0-9]+)\b"
)
_ENGLISH_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "into", "using", "used",
    "based", "model", "models", "data", "slide", "page", "figure", "table",
    "chapter", "section", "http", "https", "www", "com", "org", "pdf", "pptx",
}


@dataclass
class SlideChunk:
    """A single slide or section extracted from a presentation/report."""

    index: int
    title: str
    content: str

    def compact_summary(self, max_chars: int = 240) -> str:
        text = " ".join(self.content.split())
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."


@dataclass
class SlideDeckContext:
    """Parsed presentation context: chunks for retrieval + hotwords for STT biasing."""

    source_path: str
    chunks: list[SlideChunk] = field(default_factory=list)
    hotwords: list[str] = field(default_factory=list)

    def build_whisper_prompt(self, max_terms: int = 40) -> str:
        """Build an initial_prompt string biasing faster-whisper toward AI terms."""
        terms = self.hotwords[:max_terms]
        if not terms:
            return "Câu hỏi vấn đáp môn Trí tuệ nhân tạo bằng tiếng Việt pha thuật ngữ tiếng Anh."
        return (
            "Câu hỏi vấn đáp Trí tuệ nhân tạo bằng tiếng Việt có các thuật ngữ: "
            + ", ".join(terms)
            + "."
        )

    def retrieve_relevant(self, question: str, top_k: int = 2) -> list[SlideChunk]:
        """Lightweight sub-millisecond lexical overlap retrieval over slide chunks."""
        if not self.chunks or not question.strip():
            return []
        q_tokens = _tokenize_for_match(question)
        if not q_tokens:
            return self.chunks[:top_k]

        scored: list[tuple[float, SlideChunk]] = []
        for chunk in self.chunks:
            c_tokens = _tokenize_for_match(f"{chunk.title} {chunk.content}")
            if not c_tokens:
                continue
            overlap = q_tokens & c_tokens
            # Boost matches on uppercase/technical terms
            tech_bonus = sum(1.5 for tok in overlap if tok.isascii() and len(tok) >= 3)
            score = len(overlap) + tech_bonus
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]


def _tokenize_for_match(text: str) -> set[str]:
    tokens = re.findall(r"[0-9A-Za-zÀ-ỹ_-]{2,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def extract_hotwords_from_texts(texts: Iterable[str], max_terms: int = 60) -> list[str]:
    """Extract ranked English technical terms and acronyms from slide/report text."""
    counts: Counter[str] = Counter()
    for text in texts:
        for match in _TECH_TERM_RE.findall(text):
            if match.lower() not in _STOPWORDS and not match.isdigit():
                counts[match] += 3  # Strong weight for acronyms / CamelCase / hyphenated terms
        for word in _ENGLISH_WORD_RE.findall(text):
            low = word.lower()
            if low not in _STOPWORDS and not word.isdigit() and len(word) >= 4:
                counts[word] += 1

    # Deduplicate case-insensitively while preserving highest-weighted casing
    seen_lower: set[str] = set()
    ranked: list[str] = []
    for term, _ in counts.most_common():
        key = term.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            ranked.append(term)
        if len(ranked) >= max_terms:
            break
    return ranked


def extract_slide_context(file_path: str | Path) -> SlideDeckContext:
    """Extract slide chunks and AI hotwords from a .pptx, .pdf, .md, or .txt file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Slide/document file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pptx":
        chunks = _parse_pptx(path)
    elif suffix == ".pdf":
        chunks = _parse_pdf(path)
    elif suffix in {".md", ".txt"}:
        chunks = _parse_markdown(path)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Supported: .pptx, .pdf, .md, .txt")

    hotwords = extract_hotwords_from_texts(f"{c.title}\n{c.content}" for c in chunks)
    return SlideDeckContext(source_path=str(path), chunks=chunks, hotwords=hotwords)


def _parse_pptx(path: Path) -> list[SlideChunk]:
    from pptx import Presentation

    prs = Presentation(str(path))
    chunks: list[SlideChunk] = []
    for idx, slide in enumerate(prs.slides, start=1):
        lines: list[str] = []
        title = f"Slide {idx}"
        if slide.shapes.title and slide.shapes.title.text.strip():
            title = slide.shapes.title.text.strip()
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text and shape.text.strip():
                lines.append(shape.text.strip())
        content = "\n".join(lines)
        chunks.append(SlideChunk(index=idx, title=title, content=content))
    return chunks


def _parse_pdf(path: Path) -> list[SlideChunk]:
    import fitz  # PyMuPDF

    doc = fitz.open(str(path))
    chunks: list[SlideChunk] = []
    for idx, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        first_line = text.splitlines()[0].strip() if text else f"Page {idx}"
        title = first_line[:80] if first_line else f"Page {idx}"
        chunks.append(SlideChunk(index=idx, title=title, content=text))
    doc.close()
    return chunks


def _parse_markdown(path: Path) -> list[SlideChunk]:
    raw = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^(?=#{1,3}\s+)", raw)
    chunks: list[SlideChunk] = []
    for idx, sec in enumerate(sections, start=1):
        sec = sec.strip()
        if not sec:
            continue
        first_line = sec.splitlines()[0].lstrip("#").strip()
        chunks.append(SlideChunk(index=idx, title=first_line[:80] or f"Section {idx}", content=sec))
    return chunks
