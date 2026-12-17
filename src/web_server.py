"""Local Starlette + WebSocket backend for the Vi-En Real-Time Q&A Web UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import queue
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from src.antigravity_bridge import AntigravityBridge
from src.audio_loopback import AudioSegment, WasapiLoopbackListener
from src.phonetic_corrector import PhoneticAICorrector
from src.slide_extractor import SlideDeckContext, extract_slide_context
from src.speaker_bank import PanelSpeakerBank
from src.stt_engine import LocalWhisperEngine

WEB_DIR = Path(__file__).resolve().parent / "web"


@dataclass
class QAHistoryItem:
    timestamp: str
    question: str
    mode: str
    payload: str
    dispatch_ms: float
    note: str


class RealtimeQAController:
    """Thread-safe controller coordinating local STT, phonetic corrector, speaker bank, and Antigravity."""

    def __init__(
        self,
        slides_path: str | None = None,
        model_size: str = "large-v3-turbo",
        compute_type: str = "int8_float16",
        auto_focus: bool = True,
        default_mode: str = "defense",
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.auto_focus = auto_focus
        self.answer_mode = default_mode
        self.panel_filter_enabled = False

        self.deck: SlideDeckContext | None = extract_slide_context(slides_path) if slides_path else None
        self.corrector = PhoneticAICorrector(extra_terms=self.deck.hotwords if self.deck else None)
        self.bridge = AntigravityBridge(
            deck_context=self.deck,
            auto_focus=auto_focus,
            answer_mode=default_mode,
        )
        self.speaker_bank = PanelSpeakerBank(similarity_threshold=0.80)

        self.status_text = "Sẵn sàng (nhấn 'Bắt đầu nghe Teams' hoặc thử 'Mô phỏng câu hỏi')"
        self.is_listening = False
        self.is_loading_model = False
        self.device_label = "RTX 5060 (chưa khởi động)"
        self.current_transcript = ""
        self.last_latency: dict[str, Any] = {"stt_ms": None, "fix_ms": None, "total_ms": None, "speaker": None}
        self.history: list[QAHistoryItem] = []

        self._stt: LocalWhisperEngine | None = None
        self._listener: WasapiLoopbackListener | None = None
        self._seg_queue: queue.Queue[AudioSegment | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def snapshot(self) -> dict[str, Any]:
        return {
            "status": self.status_text,
            "is_listening": self.is_listening,
            "is_loading_model": self.is_loading_model,
            "device": self.device_label,
            "model_size": self.model_size,
            "compute_type": self.compute_type,
            "answer_mode": self.answer_mode,
            "panel_filter_enabled": self.panel_filter_enabled,
            "panel_labels": self.speaker_bank.labels,
            "slides": {
                "filename": Path(self.deck.source_path).name if self.deck else None,
                "chunk_count": len(self.deck.chunks) if self.deck else 0,
                "hotwords": self.deck.hotwords[:30] if self.deck else [],
            },
            "current_transcript": self.current_transcript,
            "last_latency": self.last_latency,
            "history": [
                {
                    "timestamp": h.timestamp,
                    "question": h.question,
                    "mode": h.mode,
                    "payload": h.payload,
                    "dispatch_ms": h.dispatch_ms,
                    "note": h.note,
                }
                for h in self.history[:15]
            ],
        }

    def broadcast_sync(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        if self._loop is None or not self._clients:
            return
        msg = json.dumps({"type": event_type, "state": self.snapshot(), "data": data or {}}, ensure_ascii=False)
        asyncio.run_coroutine_threadsafe(self._broadcast_raw(msg), self._loop)

    async def _broadcast_raw(self, msg: str) -> None:
        stale: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(msg)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self._clients.discard(ws)

    def load_slides_file(self, path: str | Path) -> dict[str, Any]:
        self.deck = extract_slide_context(path)
        self.corrector = PhoneticAICorrector(extra_terms=self.deck.hotwords)
        self.bridge.deck_context = self.deck
        if self._stt is not None:
            self._stt.initial_prompt = self.deck.build_whisper_prompt()
            self._stt.hotwords_str = " ".join(self.deck.hotwords[:35])
        self.status_text = (
            f"Đã nạp {len(self.deck.chunks)} slide & {len(self.deck.hotwords)} thuật ngữ AI "
            f"từ {Path(path).name}"
        )
        self.broadcast_sync("state_update")
        return self.snapshot()

    def start_listening(self) -> dict[str, Any]:
        if self.is_listening or self.is_loading_model:
            return self.snapshot()

        self.is_loading_model = True
        self.status_text = f"Đang nạp {self.model_size} ({self.compute_type}) & warmup RTX 5060..."
        self.broadcast_sync("state_update")

        def _boot_and_listen() -> None:
            try:
                if self._stt is None:
                    self._stt = LocalWhisperEngine(
                        model_size=self.model_size,
                        device="cuda",
                        compute_type=self.compute_type,
                        initial_prompt=self.deck.build_whisper_prompt() if self.deck else None,
                        hotwords=self.deck.hotwords if self.deck else None,
                    )
                    self._stt.load(warmup=True)

                self._listener = WasapiLoopbackListener(on_segment=lambda seg: self._seg_queue.put(seg))
                self._listener.start()
                time.sleep(0.25)

                self.is_loading_model = False
                self.is_listening = True
                self.device_label = f"{self._listener.device_name} | {self._stt.device}/{self._stt.compute_type}"
                self.status_text = "Đang lắng nghe âm thanh Teams (WASAPI Loopback)"
                self.broadcast_sync("state_update")

                while self.is_listening:
                    seg = self._seg_queue.get()
                    if seg is None:
                        break
                    self._process_segment(seg)
            except Exception as exc:
                self.is_loading_model = False
                self.is_listening = False
                self.status_text = f"Lỗi khởi động âm thanh/STT: {exc}"
                self.broadcast_sync("state_update")

        self._worker_thread = threading.Thread(target=_boot_and_listen, name="web-stt-worker", daemon=True)
        self._worker_thread.start()
        return self.snapshot()

    def stop_listening(self) -> dict[str, Any]:
        self.is_listening = False
        self.is_loading_model = False
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._seg_queue.put(None)
        self.status_text = "Đã dừng nghe Teams"
        self.broadcast_sync("state_update")
        return self.snapshot()

    def _process_segment(self, seg: AudioSegment) -> None:
        if self._stt is None:
            return
        spk = self.speaker_bank.identify(seg.audio_f32_16k)
        if self.panel_filter_enabled and spk.panel_size > 0 and not spk.matched:
            self.status_text = (
                f"Bỏ qua giọng [Khác] (score={spk.score}) — nhấn '+ Lưu GV vừa nói' nếu là GV mới"
            )
            self.broadcast_sync("state_update")
            return

        stt_res = self._stt.transcribe(seg.audio_f32_16k)
        if not stt_res.text:
            return

        corr = self.corrector.correct(stt_res.text)
        total_ms = round((time.perf_counter() - seg.capture_end_ts) * 1000.0, 1)
        prefix = f"[{spk.label}] " if spk.panel_size > 0 else ""
        addition = prefix + corr.corrected_text
        self.current_transcript = (
            (self.current_transcript + " " + addition).strip() if self.current_transcript else addition
        )
        self.last_latency = {
            "stt_ms": stt_res.stt_latency_ms,
            "fix_ms": corr.latency_ms,
            "total_ms": total_ms,
            "speaker": f"{spk.label} ({spk.score})",
            "replacements": corr.replacements,
        }
        self.status_text = f"Đã nhận giọng [{spk.label}] ({total_ms} ms)"
        self.broadcast_sync("transcript", {"text": addition, "replacements": corr.replacements})

    def enroll_last_speaker(self, label: str | None = None) -> dict[str, Any]:
        profile = self.speaker_bank.enroll_last_speaker(label=label)
        if profile is None:
            self.status_text = "Chưa có đoạn giọng nói nào từ loa Teams để lưu mẫu!"
        else:
            self.status_text = f"Đã lưu giọng '{profile.label}' vào Hội đồng!"
        self.broadcast_sync("state_update")
        return self.snapshot()

    def clear_panel(self) -> dict[str, Any]:
        self.speaker_bank.clear()
        self.status_text = "Đã xóa danh sách giọng Hội đồng (về chế độ Mở)"
        self.broadcast_sync("state_update")
        return self.snapshot()

    def send_to_antigravity(
        self,
        question: str | None = None,
        mode: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if self._listener is not None:
            self._listener.flush_now()
        text = (question if question is not None else self.current_transcript).strip()
        if not text:
            self.status_text = "Chưa có nội dung câu hỏi để gửi sang Antigravity."
            self.broadcast_sync("state_update")
            return {"ok": False, "state": self.snapshot()}

        selected_mode = (mode or self.answer_mode).lower()
        self.answer_mode = selected_mode
        res = self.bridge.send(text, dry_run=dry_run, answer_mode=selected_mode)
        self.history.insert(
            0,
            QAHistoryItem(
                timestamp=time.strftime("%H:%M:%S"),
                question=text,
                mode=selected_mode,
                payload=res.payload,
                dispatch_ms=res.dispatch_latency_ms,
                note=res.note,
            ),
        )
        self.status_text = f"Đã gửi [{selected_mode}] sang Antigravity ({res.dispatch_latency_ms} ms) — {res.note}"
        self.broadcast_sync("dispatched", {"payload": res.payload, "note": res.note})
        return {"ok": True, "payload": res.payload, "note": res.note, "state": self.snapshot()}

    def simulate_question(self) -> dict[str, Any]:
        raw = (
            "Khi em dùng lô ra để phai tun mô hình chăn pho mơ thì ép một sco tăng "
            "nhưng có bị ô vơ phít tinh hay ha lu xi nây sần khi ghép rắc không?"
        )
        corr = self.corrector.correct(raw)
        self.current_transcript = corr.corrected_text
        self.last_latency = {
            "stt_ms": 253.8,
            "fix_ms": corr.latency_ms,
            "total_ms": round(253.8 + corr.latency_ms, 2),
            "speaker": "Mô phỏng (GV 1)",
            "replacements": corr.replacements,
        }
        self.status_text = f"Mô phỏng xong: sửa {len(corr.replacements)} thuật ngữ AI trong {corr.latency_ms} ms"
        self.broadcast_sync("transcript", {"text": corr.corrected_text, "replacements": corr.replacements})
        return self.snapshot()


def create_web_app(controller: RealtimeQAController | None = None) -> Starlette:
    ctrl = controller or RealtimeQAController()

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        ctrl.bind_loop(asyncio.get_running_loop())
        yield

    async def index(_request: Request) -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    async def api_state(_request: Request) -> JSONResponse:
        return JSONResponse(ctrl.snapshot())

    async def api_start(_request: Request) -> JSONResponse:
        return JSONResponse(ctrl.start_listening())

    async def api_stop(_request: Request) -> JSONResponse:
        return JSONResponse(ctrl.stop_listening())

    async def api_clear_transcript(_request: Request) -> JSONResponse:
        ctrl.current_transcript = ""
        ctrl.status_text = "Đã xóa khung câu hỏi"
        ctrl.broadcast_sync("state_update")
        return JSONResponse(ctrl.snapshot())

    async def api_simulate(_request: Request) -> JSONResponse:
        return JSONResponse(ctrl.simulate_question())

    async def api_send(request: Request) -> JSONResponse:
        body = await request.json()
        res = ctrl.send_to_antigravity(
            question=body.get("question"),
            mode=body.get("mode"),
            dry_run=bool(body.get("dry_run", False)),
        )
        return JSONResponse(res)

    async def api_mode(request: Request) -> JSONResponse:
        body = await request.json()
        mode = str(body.get("mode", "defense")).lower()
        if mode in {"defense", "deep", "quick"}:
            ctrl.answer_mode = mode
            ctrl.bridge.answer_mode = mode
        ctrl.broadcast_sync("state_update")
        return JSONResponse(ctrl.snapshot())

    async def api_speaker_enroll(request: Request) -> JSONResponse:
        body = await request.json()
        return JSONResponse(ctrl.enroll_last_speaker(label=body.get("label")))

    async def api_speaker_clear(_request: Request) -> JSONResponse:
        return JSONResponse(ctrl.clear_panel())

    async def api_speaker_filter(request: Request) -> JSONResponse:
        body = await request.json()
        ctrl.panel_filter_enabled = bool(body.get("enabled", False))
        ctrl.broadcast_sync("state_update")
        return JSONResponse(ctrl.snapshot())

    async def api_slides_upload(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            return JSONResponse({"error": "Missing file"}, status_code=400)
        filename = getattr(upload, "filename", "slides.md") or "slides.md"
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pptx", ".pdf", ".md", ".txt"}:
            return JSONResponse({"error": f"Định dạng '{suffix}' chưa hỗ trợ (.pptx, .pdf, .md, .txt)"}, status_code=400)

        tmp_dir = Path(tempfile.mkdtemp(prefix="vien_slides_"))
        saved = tmp_dir / Path(filename).name
        saved.write_bytes(await upload.read())
        return JSONResponse(ctrl.load_slides_file(saved))

    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        ctrl._clients.add(websocket)
        await websocket.send_text(json.dumps({"type": "init", "state": ctrl.snapshot()}, ensure_ascii=False))
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            ctrl._clients.discard(websocket)

    app = Starlette(
        routes=[
            Route("/", index),
            Route("/api/state", api_state, methods=["GET"]),
            Route("/api/listening/start", api_start, methods=["POST"]),
            Route("/api/listening/stop", api_stop, methods=["POST"]),
            Route("/api/transcript/clear", api_clear_transcript, methods=["POST"]),
            Route("/api/simulate", api_simulate, methods=["POST"]),
            Route("/api/send", api_send, methods=["POST"]),
            Route("/api/mode", api_mode, methods=["POST"]),
            Route("/api/speaker/enroll", api_speaker_enroll, methods=["POST"]),
            Route("/api/speaker/clear", api_speaker_clear, methods=["POST"]),
            Route("/api/speaker/filter", api_speaker_filter, methods=["POST"]),
            Route("/api/slides/upload", api_slides_upload, methods=["POST"]),
            WebSocketRoute("/ws", ws_endpoint),
        ],
        lifespan=lifespan,
    )
    app.state.controller = ctrl
    return app


def run_web_ui(
    slides_path: str | None = None,
    model_size: str = "large-v3-turbo",
    compute_type: str = "int8_float16",
    host: str = "127.0.0.1",
    port: int = 8765,
    hotkey: str = "ctrl+shift+q",
    auto_focus: bool = True,
    mode: str = "defense",
    open_browser: bool = True,
) -> None:
    """Start the local Web UI server and register optional global hotkey."""
    import uvicorn
    import webbrowser

    ctrl = RealtimeQAController(
        slides_path=slides_path,
        model_size=model_size,
        compute_type=compute_type,
        auto_focus=auto_focus,
        default_mode=mode,
    )
    app = create_web_app(ctrl)

    try:
        import keyboard

        keyboard.add_hotkey(hotkey, lambda: ctrl.send_to_antigravity())
    except Exception:
        pass

    url = f"http://{host}:{port}"
    print(f"[Web UI] Running at {url}  (Hotkey: {hotkey.upper()})")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run_web_ui()
