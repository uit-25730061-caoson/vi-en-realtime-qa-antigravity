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


def test_focus_prefers_antigravity_process_over_title_match(monkeypatch) -> None:
    """The Web UI tab is titled '... Antigravity Bridge - Google Chrome'; it must never be picked."""
    import src.antigravity_bridge as ab

    titles = {1: "Vi-En Real-Time Q&A — Antigravity Bridge - Google Chrome", 2: "Antigravity"}
    monkeypatch.setattr(ab, "_top_level_windows", lambda: [1, 2])
    monkeypatch.setattr(ab, "_window_title", lambda h: titles[h])
    monkeypatch.setattr(ab, "find_window_of_process", lambda exe: None)  # process lookup unavailable
    assert ab._find_window_by_title_suffix(("Antigravity",)) == 2

    focused: list[int] = []
    monkeypatch.setattr(ab, "find_window_of_process", lambda exe: 2 if exe == "antigravity.exe" else None)
    monkeypatch.setattr(ab, "_force_foreground", lambda h: focused.append(h) or True)
    bridge = ab.AntigravityBridge()
    assert bridge._focus_antigravity_window() == "Antigravity"
    assert focused == [2]


def test_payload_asks_for_a_direct_answer_and_prime_only_for_ready() -> None:
    bridge = AntigravityBridge(auto_focus=False)
    assert "không gọi công cụ" in bridge.build_payload("Vì sao chọn ESP32-S3?")
    prime = bridge.build_prime_payload()
    assert "Sẵn sàng" in prime and "Câu hỏi vừa nghe" not in prime


def test_not_submitted_when_the_paste_misses_the_message_box(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    import src.antigravity_bridge as ab

    pressed: list[str] = []
    fake = SimpleNamespace(hotkey=lambda *k: None, press=pressed.append)
    monkeypatch.setitem(sys.modules, "pyautogui", fake)
    monkeypatch.setattr(ab.pyperclip, "copy", lambda t: None)
    monkeypatch.setattr(ab, "_wait_modifiers_released", lambda: None)
    bridge = ab.AntigravityBridge()
    clicks: list[int] = []
    monkeypatch.setattr(bridge, "_click_message_box", lambda: clicks.append(1))
    monkeypatch.setattr(bridge, "_message_box_holds", lambda p: False)
    assert bridge._paste_and_submit("câu hỏi")[0] is False
    assert pressed == [] and clicks == [1]

    monkeypatch.setattr(bridge, "_message_box_holds", lambda p: True)
    assert bridge._paste_and_submit("câu hỏi")[0] is True
    assert pressed == ["enter"]
