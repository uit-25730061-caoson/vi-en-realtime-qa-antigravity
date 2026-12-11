"""Unit tests for AntigravityBridge payload formatting and dry-run dispatch."""

from src.antigravity_bridge import AntigravityBridge
from src.slide_extractor import SlideChunk, SlideDeckContext


def test_build_payload_includes_slide_context_and_layered_defense_mode() -> None:
    deck = SlideDeckContext(
        source_path="demo.pptx",
        chunks=[
            SlideChunk(index=1, title="LoRA Results", content="LoRA r=8 đạt F1-score 91.4% với 3.2GB VRAM."),
            SlideChunk(index=2, title="Dataset", content="Tập dữ liệu gồm 5000 mẫu câu tiếng Việt."),
        ],
        hotwords=["LoRA", "F1-score", "VRAM"],
    )
    bridge = AntigravityBridge(deck_context=deck, auto_focus=False)
    payload = bridge.build_payload("LoRA đạt F1-score bao nhiêu và tốn bao nhiêu VRAM?")

    assert "[LIVE Q&A - CHỐT Ý NHANH + GIẢI THÍCH SÂU ĐỂ BẢO VỆ VỚI THẦY]" in payload
    assert "Slide 1 (LoRA Results)" in payload
    assert "Mở lời chốt ý" in payload
    assert "Giải thích sâu" in payload
    assert "Phòng thủ câu hỏi xoáy" in payload

    quick_payload = bridge.build_payload("LoRA đạt F1-score bao nhiêu?", answer_mode="quick")
    assert "[LIVE Q&A - TRẢ LỜI SIÊU NGẮN ĐỂ NHÌN LƯỚT]" in quick_payload


def test_dry_run_dispatch_does_not_focus_window() -> None:
    bridge = AntigravityBridge(auto_focus=True)
    res = bridge.send("RAG khác gì fine-tuning?", dry_run=True)

    assert res.copied_to_clipboard is True
    assert res.focused_window_title is None
    assert res.auto_submitted is False
