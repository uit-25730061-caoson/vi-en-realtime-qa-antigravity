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

import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from src.antigravity_bridge import AntigravityBridge
from src.audio_loopback import AudioSegment, WasapiLoopbackListener
from src.evidence_launcher import EvidenceCatalog, find_evidence_folder
from src.phonetic_corrector import PhoneticAICorrector
from src.project_context import (
    DEFAULT_CACHE_DIR,
    ProjectContext,
    build_multi_context,
    merged_hotwords,
    whisper_prompt,
)
from src.slide_extractor import SlideDeckContext, extract_slide_context
from src.speaker_bank import PanelSpeakerBank
from src.stt_engine import LocalWhisperEngine

WEB_DIR = Path(__file__).resolve().parent / "web"
RECENT_CONTEXT_FILE = DEFAULT_CACHE_DIR.parent / "recent_context_dirs.json"
MAX_RECENT_CONTEXT = 8
SESSION_LOG_DIR = Path(__file__).resolve().parent.parent / "session_logs"  # gitignored


@dataclass
class PartialAudio:
    """Audio of an utterance that is still being spoken; only used for the live preview line."""

    audio_f32_16k: np.ndarray


def pick_folder_dialog(initial_dir: str | None = None) -> str | None:
    """Open the native folder picker (runs on the local machine that hosts the Web UI)."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        chosen = filedialog.askdirectory(
            parent=root,
            title="Chọn folder môn học (slide, bài giảng, đồ án)",
            initialdir=initial_dir or str(Path.home()),
            mustexist=True,
        )
    finally:
        root.destroy()
    return str(Path(chosen)) if chosen else None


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
        speaker_device: str | None = None,
        context_dir: str | list[str] | None = None,
        context_brief: str | None = None,
        recent_context_file: str | Path | None = RECENT_CONTEXT_FILE,
        evidence_dir: str | None = None,
        auto_open_evidence: bool = True,
        session_log_dir: str | Path | None = None,
    ) -> None:
        self.session_log_dir = Path(session_log_dir) if session_log_dir else None
        self.model_size = model_size
        self.speaker_device = speaker_device
        self.compute_type = compute_type
        self.auto_focus = auto_focus
        self.answer_mode = default_mode
        self.panel_filter_enabled = False

        self.deck: SlideDeckContext | None = extract_slide_context(slides_path) if slides_path else None
        self.context_dirs: list[str] = (
            [context_dir] if isinstance(context_dir, str) else list(context_dir or [])
        )
        self.context_brief = context_brief
        self.is_indexing = False
        self.index_progress = ""
        self._index_lock = threading.Lock()
        self._recent_file = Path(recent_context_file) if recent_context_file else None
        self.recent_context_dirs: list[str] = self._load_recent()
        self.project: ProjectContext | None = (
            build_multi_context(self.context_dirs, brief_path=context_brief) if self.context_dirs else None
        )
        if self.project is not None:
            self._remember_recent(self.context_dirs)
        self.corrector = PhoneticAICorrector(extra_terms=merged_hotwords(self.deck, self.project))
        self.bridge = AntigravityBridge(
            deck_context=self.deck,
            auto_focus=auto_focus,
            answer_mode=default_mode,
            project_context=self.project,
        )
        self.speaker_bank = PanelSpeakerBank(similarity_threshold=0.80)

        # "Mở nhanh khi thầy hỏi" folder: open the matching evidence item while Antigravity answers.
        self.evidence: EvidenceCatalog | None = None
        self.evidence_pinned = evidence_dir is not None
        self.auto_open_evidence = auto_open_evidence
        self.evidence_suggestions: list[dict[str, Any]] = []
        self.last_evidence_opened: str | None = None
        self._load_evidence(evidence_dir)

        self.status_text = "Sẵn sàng (nhấn 'Bắt đầu nghe Teams' hoặc thử 'Mô phỏng câu hỏi')"
        self.is_listening = False
        self.is_loading_model = False
        self.device_label = "RTX 5060 (chưa khởi động)"
        self.current_transcript = ""
        self.last_latency: dict[str, Any] = {"stt_ms": None, "fix_ms": None, "total_ms": None, "speaker": None}
        self.history: list[QAHistoryItem] = []

        self._stt: LocalWhisperEngine | None = None
        self._listener: WasapiLoopbackListener | None = None
        # Audio segments, threading.Event barriers (see _drain_pending_segments), or None to stop.
        self._seg_queue: queue.Queue[AudioSegment | PartialAudio | threading.Event | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def _load_evidence(self, evidence_dir: str | None = None) -> None:
        folder = Path(evidence_dir) if evidence_dir else find_evidence_folder(self.context_dirs)
        if folder is None:
            if not self.evidence_pinned:
                self.evidence = None
            return
        try:
            self.evidence = EvidenceCatalog.load(folder)
        except Exception as exc:
            self.evidence = None
            self.status_text = f"Không đọc được folder bằng chứng {folder}: {exc}"

    def open_evidence(self, code: str) -> dict[str, Any]:
        if self.evidence is None:
            self.status_text = "Chưa có folder bằng chứng (folder chứa _he_thong/mo.py)."
        else:
            try:
                self.last_evidence_opened = self.evidence.open(code)
                self.status_text = f"Đã mở bằng chứng {self.last_evidence_opened}"
            except Exception as exc:
                self.status_text = f"Không mở được bằng chứng {code}: {exc}"
        self.broadcast_sync("state_update")
        return self.snapshot()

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
            "project": (
                {
                    "root": "; ".join(Path(r).name for r in self.project.root.split("; ")),
                    "hotwords": self.project.hotwords[:30],
                    **self.project.stats(),
                }
                if self.project
                else None
            ),
            "context": {
                "dirs": self.context_dirs,
                "is_indexing": self.is_indexing,
                "progress": self.index_progress,
                "recent": [
                    {"path": d, "name": Path(d).name or d, "exists": Path(d).is_dir()}
                    for d in self.recent_context_dirs
                ],
            },
            "evidence": {
                "root": str(self.evidence.root) if self.evidence else None,
                "count": len(self.evidence.items) if self.evidence else 0,
                "auto_open": self.auto_open_evidence,
                "last_opened": self.last_evidence_opened,
                "suggestions": self.evidence_suggestions,
                "items": [{"code": i.code, "title": i.title} for i in self.evidence.items] if self.evidence else [],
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

    def _refresh_terms(self) -> None:
        """Push slide + folder terms into the corrector, the bridge and the running STT engine."""
        self.corrector = PhoneticAICorrector(extra_terms=merged_hotwords(self.deck, self.project))
        self.bridge.deck_context = self.deck
        self.bridge.project_context = self.project
        if self._stt is not None:
            self._stt.initial_prompt = whisper_prompt(self.deck, self.project)
            self._stt.hotwords_str = " ".join((merged_hotwords(self.deck, self.project) or [])[:35])

    def _load_recent(self) -> list[str]:
        if self._recent_file is None or not self._recent_file.exists():
            return []
        try:
            data = json.loads(self._recent_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        return [str(d) for d in data if isinstance(d, str)][:MAX_RECENT_CONTEXT]

    def _remember_recent(self, dirs: list[str]) -> None:
        merged = list(dirs) + [d for d in self.recent_context_dirs if d not in dirs]
        self.recent_context_dirs = merged[:MAX_RECENT_CONTEXT]
        if self._recent_file is None:
            return
        try:
            self._recent_file.parent.mkdir(parents=True, exist_ok=True)
            self._recent_file.write_text(json.dumps(self.recent_context_dirs, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass

    def load_context_folder(self, path: str, background: bool = True) -> dict[str, Any]:
        """Index one course folder and make it the active context (replaces the previous one)."""
        folder = Path(str(path).strip().strip('"')).expanduser()
        if not folder.is_dir():
            self.status_text = f"Không tìm thấy folder: {folder}"
            self.broadcast_sync("state_update")
            return {"ok": False, "error": self.status_text, "state": self.snapshot()}
        if not self._index_lock.acquire(blocking=False):
            return {"ok": False, "error": "Đang index một folder khác, đợi xong rồi nạp tiếp.", "state": self.snapshot()}

        self.is_indexing = True
        self.index_progress = f"Bắt đầu đọc {folder.name}..."
        self.status_text = f"Đang index folder môn học: {folder.name}"
        self.broadcast_sync("state_update")

        last_push = [0.0]

        def _progress(msg: str) -> None:
            self.index_progress = msg
            now = time.perf_counter()
            if now - last_push[0] > 0.3 or not msg.startswith("Đang đọc"):
                last_push[0] = now
                self.broadcast_sync("state_update")

        def _run() -> None:
            t0 = time.perf_counter()
            try:
                project = build_multi_context([str(folder)], brief_path=self.context_brief, progress=_progress)
                self.project = project
                self.context_dirs = [str(folder)]
                self._refresh_terms()
                self._remember_recent(self.context_dirs)
                if not self.evidence_pinned:
                    self._load_evidence()
                s = project.stats()
                self.status_text = (
                    f"Đã nạp folder '{folder.name}': {s['files']} file, {s['chunks']} đoạn, "
                    f"{len(project.hotwords)} thuật ngữ ({time.perf_counter() - t0:.1f}s)"
                )
                self.index_progress = ""
            except Exception as exc:
                self.status_text = f"Lỗi khi index folder {folder.name}: {exc}"
                self.index_progress = ""
            finally:
                self.is_indexing = False
                self._index_lock.release()
                self.broadcast_sync("state_update")

        if background:
            threading.Thread(target=_run, name="context-indexer", daemon=True).start()
        else:
            _run()
        return {"ok": True, "state": self.snapshot()}

    def clear_context(self) -> dict[str, Any]:
        self.project = None
        self.context_dirs = []
        self._refresh_terms()
        self.status_text = "Đã bỏ folder môn học (chỉ còn slide nếu có)"
        self.broadcast_sync("state_update")
        return self.snapshot()

    def forget_recent(self, path: str) -> dict[str, Any]:
        self.recent_context_dirs = [d for d in self.recent_context_dirs if d != path]
        self._remember_recent([])
        self.broadcast_sync("state_update")
        return self.snapshot()

    def load_slides_file(self, path: str | Path) -> dict[str, Any]:
        self.deck = extract_slide_context(path)
        self._refresh_terms()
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
                        initial_prompt=whisper_prompt(self.deck, self.project),
                        hotwords=merged_hotwords(self.deck, self.project),
                    )
                    self._stt.load(warmup=True)

                self._listener = WasapiLoopbackListener(
                    on_segment=lambda seg: self._seg_queue.put(seg),
                    speaker_device=self.speaker_device,
                    on_partial=self._queue_partial,
                )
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
                    if isinstance(seg, threading.Event):
                        seg.set()
                        continue
                    if isinstance(seg, PartialAudio):
                        self._process_partial(seg)
                        continue
                    self._process_segment(seg)
                    self._broadcast_partial("")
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
        self._broadcast_partial("")
        self.broadcast_sync("state_update")
        return self.snapshot()

    def _log_line(self, speaker: str, text: str) -> None:
        """Append one utterance to today's local transcript, readable while the class is running."""
        if self.session_log_dir is None:
            return
        try:
            self.session_log_dir.mkdir(parents=True, exist_ok=True)
            path = self.session_log_dir / f"live_{time.strftime('%Y%m%d')}.md"
            with path.open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} [{speaker}] {text}\n")
        except OSError as exc:
            print(f"[Log] Không ghi được transcript: {exc}")

    def _queue_partial(self, audio: np.ndarray) -> None:
        """Previews are optional: skip one whenever the STT worker already has work waiting."""
        if self._seg_queue.empty():
            self._seg_queue.put(PartialAudio(audio))

    def _process_partial(self, part: PartialAudio) -> None:
        """Show what has been heard so far; never touches the transcript, the log or the history."""
        if self._stt is None or not self._seg_queue.empty():
            return  # a finished utterance or a send is waiting: do that first
        if self.panel_filter_enabled:
            spk = self.speaker_bank.identify(part.audio_f32_16k)
            if spk.panel_size > 0 and not spk.matched:
                return
        text = self._stt.transcribe(part.audio_f32_16k).text
        if text:
            self._broadcast_partial(self.corrector.correct(text).corrected_text)

    def _broadcast_partial(self, text: str) -> None:
        # No full state here: it would rebuild the whole page (open dropdowns included) every second.
        if self._loop is None or not self._clients:
            return
        msg = json.dumps({"type": "partial", "text": text}, ensure_ascii=False)
        asyncio.run_coroutine_threadsafe(self._broadcast_raw(msg), self._loop)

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
        self._log_line(spk.label if spk.panel_size > 0 else "?", corr.corrected_text)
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

    def _drain_pending_segments(self, timeout_sec: float = 8.0) -> None:
        """Flush the buffered utterance and wait until the STT worker has transcribed it."""
        listener = self._listener
        worker = self._worker_thread
        if listener is None or not self.is_listening or worker is None or not worker.is_alive():
            return
        listener.flush_now().wait(timeout=1.0)
        barrier = threading.Event()
        self._seg_queue.put(barrier)
        barrier.wait(timeout=timeout_sec)

    def send_to_antigravity(
        self,
        question: str | None = None,
        mode: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if question is None:
            # Hotkey path: include the teacher's last sentence before sending.
            self._drain_pending_segments()
        elif self._listener is not None:
            self._listener.flush_now()
        text = (question if question is not None else self.current_transcript).strip()
        if not text:
            self.status_text = "Chưa có nội dung câu hỏi để gửi sang Antigravity."
            self.broadcast_sync("state_update")
            return {"ok": False, "state": self.snapshot()}

        selected_mode = (mode or self.answer_mode).lower()
        self.answer_mode = selected_mode
        to_open = None
        if self.evidence is not None:
            self.evidence_suggestions = [
                {"code": m.item.code, "title": m.item.title, "score": m.score} for m in self.evidence.match(text)
            ]
            best = self.evidence.best(text)
            if best is not None and self.auto_open_evidence and not dry_run:
                to_open = best.item
        res = self.bridge.send(
            text,
            dry_run=dry_run,
            answer_mode=selected_mode,
            evidence_title=f"mục {to_open.code} - {to_open.title}" if to_open else None,
        )
        if to_open is not None:
            # After the paste+Enter: VS Code/images taking focus earlier would break the paste.
            try:
                self.last_evidence_opened = self.evidence.open(to_open.code)
                res.note = f"{res.note} | Mở bằng chứng {to_open.code}".strip(" |")
            except Exception as exc:
                res.note = f"{res.note} | Lỗi mở bằng chứng {to_open.code}: {exc}".strip(" |")
        if not dry_run:
            # Start the next question from an empty box instead of piling up the whole session.
            self.current_transcript = ""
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

    def prime_antigravity(self) -> dict[str, Any]:
        """Before class: load the project and answer rules into the open Antigravity conversation."""
        res = self.bridge.prime()
        self.status_text = f"Chuẩn bị Antigravity: {res.note}"
        self.broadcast_sync("state_update")
        return {"ok": res.auto_submitted, "note": res.note, "state": self.snapshot()}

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
        # no-store: a stale cached page would call API routes the running server no longer matches.
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})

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
        # In a thread: sending may wait for the last sentence's STT and must not freeze the page.
        res = await asyncio.to_thread(
            ctrl.send_to_antigravity,
            question=body.get("question"),
            mode=body.get("mode"),
            dry_run=bool(body.get("dry_run", False)),
        )
        return JSONResponse(res)

    async def api_prime(_request: Request) -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(ctrl.prime_antigravity))

    async def api_evidence_open(request: Request) -> JSONResponse:
        body = await request.json()
        return JSONResponse(ctrl.open_evidence(str(body.get("code", ""))))

    async def api_evidence_auto(request: Request) -> JSONResponse:
        body = await request.json()
        ctrl.auto_open_evidence = bool(body.get("enabled", True))
        ctrl.broadcast_sync("state_update")
        return JSONResponse(ctrl.snapshot())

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

    async def api_context_pick(_request: Request) -> JSONResponse:
        start = ctrl.context_dirs[0] if ctrl.context_dirs else (ctrl.recent_context_dirs or [None])[0]
        try:
            chosen = await asyncio.to_thread(pick_folder_dialog, start)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": f"Không mở được hộp chọn folder: {exc}", "state": ctrl.snapshot()})
        if not chosen:
            return JSONResponse({"ok": False, "cancelled": True, "state": ctrl.snapshot()})
        return JSONResponse(ctrl.load_context_folder(chosen))

    async def api_context_load(request: Request) -> JSONResponse:
        body = await request.json()
        path = str(body.get("path") or "").strip()
        if not path:
            return JSONResponse({"ok": False, "error": "Thiếu đường dẫn folder", "state": ctrl.snapshot()}, status_code=400)
        return JSONResponse(ctrl.load_context_folder(path))

    async def api_context_clear(_request: Request) -> JSONResponse:
        return JSONResponse(ctrl.clear_context())

    async def api_context_forget(request: Request) -> JSONResponse:
        body = await request.json()
        return JSONResponse(ctrl.forget_recent(str(body.get("path") or "")))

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
            Route("/api/prime", api_prime, methods=["POST"]),
            Route("/api/mode", api_mode, methods=["POST"]),
            Route("/api/evidence/open", api_evidence_open, methods=["POST"]),
            Route("/api/evidence/auto", api_evidence_auto, methods=["POST"]),
            Route("/api/speaker/enroll", api_speaker_enroll, methods=["POST"]),
            Route("/api/speaker/clear", api_speaker_clear, methods=["POST"]),
            Route("/api/speaker/filter", api_speaker_filter, methods=["POST"]),
            Route("/api/slides/upload", api_slides_upload, methods=["POST"]),
            Route("/api/context/pick", api_context_pick, methods=["POST"]),
            Route("/api/context/load", api_context_load, methods=["POST"]),
            Route("/api/context/clear", api_context_clear, methods=["POST"]),
            Route("/api/context/forget", api_context_forget, methods=["POST"]),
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
    speaker_device: str | None = None,
    context_dir: str | list[str] | None = None,
    context_brief: str | None = None,
    evidence_dir: str | None = None,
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
        speaker_device=speaker_device,
        context_dir=context_dir,
        context_brief=context_brief,
        evidence_dir=evidence_dir,
        session_log_dir=SESSION_LOG_DIR,
    )
    if ctrl.evidence is not None:
        print(f"[Bằng chứng] {len(ctrl.evidence.items)} mục ở {ctrl.evidence.root}")
    if ctrl.project is not None:
        s = ctrl.project.stats()
        print(f"[Context] {s['files']} file, {s['chunks']} đoạn (đồ án {s['project_chunks']}, môn {s['course_chunks']})")
    app = create_web_app(ctrl)

    try:
        import keyboard

        # Run in a thread: sending may wait for STT, which must not block the keyboard hook.
        keyboard.add_hotkey(
            hotkey,
            lambda: threading.Thread(target=ctrl.send_to_antigravity, name="hotkey-send", daemon=True).start(),
            # The combo must not also reach the focused app: Ctrl+Shift+Q is "Quit" in Antigravity.
            suppress=True,
        )
    except Exception:
        pass

    url = f"http://{host}:{port}"
    print(f"[Web UI] Running at {url}  (Hotkey: {hotkey.upper()})")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run_web_ui()
