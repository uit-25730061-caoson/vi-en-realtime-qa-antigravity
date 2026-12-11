"""Unit tests for SlideDeckContext extraction and lexical retrieval."""

from pathlib import Path

from src.slide_extractor import extract_slide_context


def test_extract_markdown_slides_and_hotwords(tmp_path: Path) -> None:
    md = tmp_path / "demo_slides.md"
    md.write_text(
        "# Slide 1: LoRA Fine-Tuning\n"
        "Sử dụng LoRA với rank r=8 cho Transformer giúp tăng F1-score lên 0.91.\n\n"
        "# Slide 2: RAG Pipeline\n"
        "Kết hợp RAG và FlashAttention giúp giảm hallucination và tiết kiệm VRAM.\n",
        encoding="utf-8",
    )

    ctx = extract_slide_context(md)
    assert len(ctx.chunks) == 2
    assert "LoRA" in ctx.hotwords
    assert "RAG" in ctx.hotwords
    assert "FlashAttention" in ctx.hotwords

    prompt = ctx.build_whisper_prompt()
    assert "LoRA" in prompt

    hits = ctx.retrieve_relevant("Tại sao RAG giúp giảm hallucination?", top_k=1)
    assert len(hits) == 1
    assert "RAG" in hits[0].title
