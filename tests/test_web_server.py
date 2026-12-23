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


def test_send_clears_transcript_but_dry_run_keeps_it() -> None:
    ctrl = RealtimeQAController(auto_focus=False)
    ctrl.simulate_question()
    ctrl.send_to_antigravity(dry_run=True)
    assert ctrl.current_transcript != ""

    ctrl.bridge.send = lambda text, dry_run=False, answer_mode=None, **_kw: ctrl.bridge.build_payload(text) and type(
        "R", (), {"payload": "p", "dispatch_latency_ms": 0.0, "note": "ok"}
    )()
    sent = ctrl.send_to_antigravity()
    assert sent["ok"] is True
    assert ctrl.current_transcript == ""
    assert sent["state"]["current_transcript"] == ""


def test_hotkey_send_waits_for_last_segment_transcription() -> None:
    """The segment flushed by the hotkey must be in the question that gets sent."""
    import queue as _q
    import threading
    import time

    from src.audio_loopback import AudioSegment

    ctrl = RealtimeQAController(auto_focus=False)
    sent_texts: list[str] = []
    ctrl.bridge.send = lambda text, dry_run=False, answer_mode=None, **_kw: (
        sent_texts.append(text) or type("R", (), {"payload": text, "dispatch_latency_ms": 0.0, "note": "ok"})()
    )

    class FakeListener:
        def flush_now(self) -> threading.Event:
            # Emit the buffered utterance, like the real capture thread does.
            ctrl._seg_queue.put(AudioSegment(audio_f32_16k=None, duration_sec=1.0, capture_end_ts=time.perf_counter()))
            done = threading.Event()
            done.set()
            return done

    def slow_process(_seg) -> None:
        time.sleep(0.4)  # slower than the old fixed 0.15 s wait
        ctrl.current_transcript = (ctrl.current_transcript + " câu cuối của thầy").strip()

    ctrl._process_segment = slow_process
    ctrl._listener = FakeListener()
    ctrl.is_listening = True
    ctrl.current_transcript = "Phần đầu câu hỏi"

    def worker() -> None:
        while True:
            item = ctrl._seg_queue.get()
            if item is None:
                break
            if isinstance(item, threading.Event):
                item.set()
                continue
            ctrl._process_segment(item)

    ctrl._worker_thread = threading.Thread(target=worker, daemon=True)
    ctrl._worker_thread.start()
    try:
        ctrl.send_to_antigravity()
    finally:
        ctrl._seg_queue.put(None)

    assert sent_texts == ["Phần đầu câu hỏi câu cuối của thầy"]


def _course_folder(root: Path) -> Path:
    course = root / "Tri tue nhan tao"
    (course / "Lectures").mkdir(parents=True)
    (course / "Lectures" / "week5_rag.md").write_text(
        "# Tuần 5: RAG và BM25\nRAG kết hợp BM25 retrieval với LLM để giảm hallucination.\n", encoding="utf-8"
    )
    return course


def test_load_context_folder_replaces_project_and_remembers_recent(tmp_path: Path) -> None:
    recent = tmp_path / "recent.json"
    ctrl = RealtimeQAController(auto_focus=False, recent_context_file=recent)
    course = _course_folder(tmp_path)

    res = ctrl.load_context_folder(str(course), background=False)
    assert res["ok"] is True
    state = ctrl.snapshot()
    assert state["project"]["files"] == 1
    assert state["context"]["dirs"] == [str(course)]
    assert state["context"]["is_indexing"] is False
    assert state["context"]["recent"][0]["path"] == str(course)
    assert ctrl.bridge.project_context is ctrl.project
    assert "BM25" in ctrl.project.hotwords

    # Recent folders survive a restart.
    again = RealtimeQAController(auto_focus=False, recent_context_file=recent)
    assert again.recent_context_dirs == [str(course)]

    ctrl.clear_context()
    assert ctrl.project is None and ctrl.bridge.project_context is None
    assert ctrl.snapshot()["context"]["recent"][0]["path"] == str(course)

    ctrl.forget_recent(str(course))
    assert ctrl.recent_context_dirs == []


def test_load_context_folder_rejects_missing_path(tmp_path: Path) -> None:
    ctrl = RealtimeQAController(auto_focus=False, recent_context_file=tmp_path / "recent.json")
    res = ctrl.load_context_folder(str(tmp_path / "khong_co"), background=False)
    assert res["ok"] is False
    assert ctrl.project is None


def test_context_load_endpoint(tmp_path: Path) -> None:
    import time

    from starlette.testclient import TestClient

    ctrl = RealtimeQAController(auto_focus=False, recent_context_file=tmp_path / "recent.json")
    course = _course_folder(tmp_path)
    with TestClient(create_web_app(ctrl)) as client:
        assert client.post("/api/context/load", json={"path": ""}).status_code == 400
        assert client.post("/api/context/load", json={"path": f'"{course}"'}).json()["ok"] is True
        for _ in range(100):
            if not ctrl.is_indexing:
                break
            time.sleep(0.05)
        state = client.get("/api/state").json()
        assert state["project"]["files"] == 1
        assert client.post("/api/context/clear").json()["project"] is None


def test_process_segment_appends_to_session_log(tmp_path):
    import types

    import numpy as np

    from src.audio_loopback import AudioSegment

    ctrl = RealtimeQAController(recent_context_file=None, session_log_dir=tmp_path)
    ctrl._stt = types.SimpleNamespace(
        transcribe=lambda _audio: types.SimpleNamespace(text="Tập train bao nhiêu mẫu?", stt_latency_ms=1.0)
    )
    for _ in range(2):
        ctrl._process_segment(AudioSegment(np.zeros(16000, dtype=np.float32), 1.0, 0.0))

    logs = list(tmp_path.glob("live_*.md"))
    assert len(logs) == 1
    lines = logs[0].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "bao nhiêu mẫu" in lines[0]


def test_partial_preview_never_changes_the_question(tmp_path):
    import types

    import numpy as np

    from src.audio_loopback import AudioSegment
    from src.web_server import PartialAudio

    ctrl = RealtimeQAController(recent_context_file=None, session_log_dir=tmp_path)
    ctrl._stt = types.SimpleNamespace(transcribe=lambda _a: types.SimpleNamespace(text="Tập train", stt_latency_ms=1.0))
    shown = []
    ctrl._broadcast_partial = shown.append
    audio = np.zeros(16000, dtype=np.float32)

    ctrl._process_partial(PartialAudio(audio))
    assert len(shown) == 1 and "train" in shown[0]
    assert ctrl.current_transcript == "" and not list(tmp_path.iterdir())

    # A finished utterance is waiting: previews give way and do not pile up behind it.
    ctrl._seg_queue.put(AudioSegment(audio, 1.0, 0.0))
    ctrl._process_partial(PartialAudio(audio))
    ctrl._queue_partial(audio)
    assert len(shown) == 1 and ctrl._seg_queue.qsize() == 1
