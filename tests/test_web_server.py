"""Unit tests for the local Starlette Web UI controller and endpoints."""

from pathlib import Path

from src.web_server import RealtimeQAController, create_web_app


def test_controller_simulate_slide_upload_and_send(tmp_path: Path) -> None:
    ctrl = RealtimeQAController(auto_focus=False, default_mode="defense")
    md = tmp_path / "ai_slides.md"
    md.write_text("# Slide 1: LoRA & RAG\nLoRA r=8 đạt F1-score 91.4% và RAG giảm hallucination.\n", encoding="utf-8")

    state_after_slides = ctrl.load_slides_file(md)
    assert state_after_slides["slides"]["chunk_count"] == 1
    assert "LoRA" in state_after_slides["slides"]["hotwords"]

    sim_state = ctrl.simulate_question()
    assert "LoRA" in sim_state["current_transcript"]
    assert "Transformer" in sim_state["current_transcript"]
    assert "RAG" in sim_state["current_transcript"]

    sent = ctrl.send_to_antigravity(dry_run=True)
    assert sent["ok"] is True
    assert "Slide 1 (Slide 1: LoRA & RAG)" in sent["payload"]
    assert "Mở lời chốt ý" in sent["payload"]
    assert len(sent["state"]["history"]) == 1


def test_web_app_routes_registered() -> None:
    app = create_web_app(RealtimeQAController(auto_focus=False))
    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/" in paths
    assert "/api/state" in paths
    assert "/api/send" in paths
    assert "/api/slides/upload" in paths
    assert "/api/speaker/enroll" in paths
    assert "/ws" in paths
