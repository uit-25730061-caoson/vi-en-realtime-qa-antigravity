"""Context-aware bridge that formats glanceable prompts and injects them directly into Antigravity."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pyperclip

from src.project_context import ProjectContext
from src.slide_extractor import SlideDeckContext


def _short_source(rel_path: str) -> str:
    parts = Path(rel_path).parts
    return "/".join(parts[-2:]) if len(parts) > 2 else rel_path


@dataclass
class BridgeDispatchResult:
    """Result of dispatching a cleaned Q&A payload to Antigravity."""

    payload: str
    copied_to_clipboard: bool
    focused_window_title: str | None
    auto_submitted: bool
    dispatch_latency_ms: float
    note: str = ""


class AntigravityBridge:
    """Formats slide-grounded, 3-bullet glanceable prompts and injects them into Antigravity."""

    def __init__(
        self,
        deck_context: SlideDeckContext | None = None,
        window_keywords: tuple[str, ...] = ("Antigravity",),
        auto_focus: bool = True,
        auto_submit: bool = True,
        max_bullets: int = 3,
        answer_mode: str = "defense",
        project_context: ProjectContext | None = None,
        process_name: str = "antigravity.exe",
    ) -> None:
        self.process_name = process_name
        self.deck_context = deck_context
        self.project_context = project_context
        self.window_keywords = window_keywords
        self.auto_focus = auto_focus
        self.auto_submit = auto_submit
        self.max_bullets = max_bullets
        self.answer_mode = answer_mode

    def build_payload(
        self,
        cleaned_question: str,
        top_k_slides: int = 2,
        answer_mode: str | None = None,
        evidence_title: str | None = None,
    ) -> str:
        """Build a slide-grounded prompt using progressive-disclosure formatting.

        Supported modes:
        - 'defense' (default): 1-line headline + 3 one-sentence reasons + 1 follow-up cue, about
          120 words, so the headline appears early and the rest can be read while speaking.
        - 'quick': 3 ultra-short bullets (<=18 words each) for rapid keyword recall.
        - 'deep': Detailed academic explanation (Mechanism -> Trade-off -> Slide grounding).
        """
        mode = (answer_mode or self.answer_mode).lower()
        header_map = {
            "defense": "[LIVE Q&A - CHỐT Ý NHANH + GIẢI THÍCH SÂU ĐỂ BẢO VỆ VỚI THẦY]",
            "quick": "[LIVE Q&A - TRẢ LỜI SIÊU NGẮN ĐỂ NHÌN LƯỚT]",
            "deep": "[LIVE Q&A - GIẢI THÍCH HỌC THUẬT CHI TIẾT]",
        }
        lines = [header_map.get(mode, header_map["defense"])]

        pc = self.project_context
        if pc is not None:
            if pc.brief:
                lines.extend(["Tóm tắt đồ án của nhóm:", pc.brief.strip(), ""])
            done, course = pc.retrieve(cleaned_question, k_project=8, k_course=2)
            if done:
                lines.append("Nhóm đã làm (trích tài liệu/code đồ án):")
                for c in done:
                    lines.append(f"- [{_short_source(c.source)}] {c.snippet(1100, cleaned_question)}")
            if course:
                lines.append("Kiến thức môn học (bài giảng/transcript của thầy):")
                for c in course:
                    lines.append(f"- [{_short_source(c.source)}] {c.snippet(400, cleaned_question)}")

        if self.deck_context is not None:
            relevant = self.deck_context.retrieve_relevant(cleaned_question, top_k=top_k_slides)
            if relevant:
                lines.append("Ngữ cảnh slide liên quan:")
                for chunk in relevant:
                    lines.append(f"- Slide {chunk.index} ({chunk.title}): {chunk.compact_summary(200)}")

        if evidence_title:
            lines.extend(
                [
                    "",
                    f"Bằng chứng đang được mở trên màn hình cho thầy xem: {evidence_title}.",
                    "Câu chốt nhắc ngắn \"em mở ... trên màn hình cho thầy xem\" rồi đọc đúng số liệu trong đó.",
                ]
            )

        lines.extend(
            [
                "",
                "Câu hỏi vừa nghe:",
                f'"{cleaned_question.strip()}"',
                "",
                "Yêu cầu định dạng trả lời (không chào hỏi, đi thẳng vào nội dung):",
            ]
        )

        if mode == "quick":
            lines.extend(
                [
                    f"- Tối đa {self.max_bullets} gạch đầu dòng, mỗi ý <= 18 từ.",
                    "- Đi thẳng vào ý chính + dẫn số liệu/công thức từ slide nếu có.",
                ]
            )
        elif mode == "deep":
            lines.extend(
                [
                    "1. **Câu chốt trực diện** (1 câu trả lời thẳng vào câu hỏi).",
                    "2. **Giải thích cơ chế & bản chất kỹ thuật** (trình bày rõ vì sao, có công thức/số liệu từ slide).",
                    "3. **Trade-off & Hạn chế** (chỉ rõ điểm đánh đổi nếu thầy hỏi mở rộng).",
                ]
            )
        else:
            lines.extend(
                [
                    "1. **Mở lời chốt ý (1 câu ngắn):** Trả lời thẳng câu hỏi, nói ra được ngay.",
                    f"2. **Giải thích sâu ({self.max_bullets} ý):** Mỗi ý in đậm từ khóa chính + đúng 1 câu nêu cơ chế hoặc số liệu, kèm tên file nguồn trong ngoặc nếu có số.",
                    "3. **Phòng thủ câu hỏi xoáy (1 dòng):** Dự đoán 1 ý thầy dễ hỏi tiếp và hướng trả lời nhanh.",
                    "Cả câu trả lời khoảng 120 từ.",
                ]
            )
        lines.append("Viết câu trả lời ngay trong khung chat, không gọi công cụ, không mở file, không lập kế hoạch.")
        if pc is not None:
            lines.extend(
                [
                    "",
                    "Lưu ý: trả lời với vai thành viên nhóm, ưu tiên những gì nhóm đã thực sự làm ở phần trích đồ án; "
                    "chỉ dùng số liệu có trong ngữ cảnh trên, nếu không có thì nói rõ là tài liệu nhóm chưa ghi, không bịa.",
                ]
            )
        return "\n".join(lines)

    def build_prime_payload(self) -> str:
        """First message of the session: caches Antigravity's long system prompt before class."""
        lines = [
            "[LIVE Q&A - CHUẨN BỊ]",
            "Sắp tới mình sẽ gửi các câu hỏi thầy vừa hỏi trong buổi vấn đáp, mỗi câu kèm trích đoạn tài liệu.",
            "Với mỗi câu: trả lời ngay từ trích đoạn, dòng đầu là câu chốt, không gọi công cụ, không bịa số liệu.",
        ]
        if self.project_context is not None and self.project_context.brief:
            lines.extend(["", "Tóm tắt đồ án của nhóm:", self.project_context.brief.strip()])
        lines.extend(["", 'Bây giờ chỉ trả lời đúng hai chữ: "Sẵn sàng".'])
        return "\n".join(lines)

    def prime(self) -> BridgeDispatchResult:
        return self._dispatch(self.build_prime_payload(), dry_run=False)

    def send(
        self,
        cleaned_question: str,
        dry_run: bool = False,
        answer_mode: str | None = None,
        evidence_title: str | None = None,
    ) -> BridgeDispatchResult:
        """Copy formatted payload to clipboard and (optionally) focus Antigravity + paste + Enter."""
        payload = self.build_payload(cleaned_question, answer_mode=answer_mode, evidence_title=evidence_title)
        return self._dispatch(payload, dry_run)

    def _dispatch(self, payload: str, dry_run: bool) -> BridgeDispatchResult:
        t0 = time.perf_counter()
        copied = False
        try:
            pyperclip.copy(payload)
            copied = True
        except Exception as exc:
            return BridgeDispatchResult(
                payload=payload,
                copied_to_clipboard=False,
                focused_window_title=None,
                auto_submitted=False,
                dispatch_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                note=f"Clipboard error: {exc}",
            )

        if dry_run or not self.auto_focus:
            return BridgeDispatchResult(
                payload=payload,
                copied_to_clipboard=copied,
                focused_window_title=None,
                auto_submitted=False,
                dispatch_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                note="Copied to clipboard (dry-run / no-focus mode).",
            )

        focused_title = self._focus_antigravity_window()
        submitted = False
        note = ""
        if focused_title:
            submitted, note = self._paste_and_submit(payload)
        else:
            note = "Antigravity window not found; payload is ready on clipboard (press Ctrl+V)."

        return BridgeDispatchResult(
            payload=payload,
            copied_to_clipboard=copied,
            focused_window_title=focused_title,
            auto_submitted=submitted,
            dispatch_latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            note=note,
        )

    def _focus_antigravity_window(self) -> str | None:
        """Bring the Antigravity window to the front; return its title, or None if not found.

        Windows are found by process (Antigravity.exe), not by title: the Web UI's own browser
        tab is called "... Antigravity Bridge", and a title match would paste into it.
        """
        hwnd = find_window_of_process(self.process_name)
        if hwnd is None:
            hwnd = _find_window_by_title_suffix(self.window_keywords)
        if hwnd is None:
            return None
        if not _force_foreground(hwnd):
            return None
        time.sleep(0.15)
        return _window_title(hwnd)

    def _paste_and_submit(self, payload: str) -> tuple[bool, str]:
        try:
            import pyautogui
        except ImportError:
            return False, "pyautogui not installed; payload is on clipboard (press Ctrl+V)."

        # Still holding Ctrl+Shift from the hotkey would turn Ctrl+V / Enter into other shortcuts.
        _wait_modifiers_released()
        # A paste can miss the message box, so read it back before claiming the question was sent.
        for attempt in range(2):
            if attempt:
                self._click_message_box()
            pyperclip.copy(payload)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.12)
            if self._message_box_holds(payload):
                break
        else:
            pyperclip.copy(payload)
            return False, "Chưa dán được vào ô chat Antigravity: bấm vào ô chat rồi Ctrl+V, Enter."
        if self.auto_submit:
            pyautogui.press("enter")
            return True, "Injected & submitted to Antigravity."
        return False, "Pasted into Antigravity (auto-submit disabled)."


    def _message_box_holds(self, payload: str) -> bool:
        """Select all + copy in the focused box; leaves the payload on the clipboard on success."""
        import pyautogui

        want = "".join(payload.split())[-60:]
        pyperclip.copy("")
        pyautogui.hotkey("ctrl", "a")
        pyautogui.hotkey("ctrl", "c")
        for _ in range(10):
            time.sleep(0.03)
            got = pyperclip.paste()
            if got:
                break
        # The whole page may be selected instead of the box: then the text goes on after the payload.
        ok = "".join(got.split()).endswith(want)
        if ok:
            pyautogui.hotkey("ctrl", "end")
            pyperclip.copy(payload)
        return ok

    def _click_message_box(self) -> None:
        """Click where Antigravity keeps its message box (bottom, right of the sidebar)."""
        import ctypes
        from ctypes import wintypes

        import pyautogui

        hwnd = find_window_of_process(self.process_name)
        if hwnd is None or _user32().GetForegroundWindow() != hwnd:
            return
        rect = wintypes.RECT()
        _user32().GetWindowRect(hwnd, ctypes.byref(rect))
        back = pyautogui.position()
        pyautogui.click(
            rect.left + int((rect.right - rect.left) * 0.6), rect.top + int((rect.bottom - rect.top) * 0.935)
        )
        pyautogui.moveTo(back)


# --- Win32 window helpers (ctypes only, no extra dependency) ---------------------------------


def _user32():
    import ctypes

    return ctypes.windll.user32


def _window_title(hwnd: int) -> str:
    import ctypes

    u = _user32()
    n = u.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    u.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def _process_exe(pid: int) -> str:
    import ctypes
    from ctypes import wintypes

    k = ctypes.windll.kernel32
    handle = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(1024)
        if k.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.replace("/", "\\").rsplit("\\", 1)[-1].lower()
        return ""
    finally:
        k.CloseHandle(handle)


def _top_level_windows() -> list[int]:
    """Visible, titled top-level windows in z-order (front-most first)."""
    import ctypes
    from ctypes import wintypes

    if sys.platform != "win32":
        return []
    u = _user32()
    out: list[int] = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        if u.IsWindowVisible(hwnd) and u.GetWindowTextLengthW(hwnd) > 0 and not u.GetWindow(hwnd, 4):  # GW_OWNER
            out.append(hwnd)
        return True

    u.EnumWindows(proc(_cb), 0)
    return out


def find_window_of_process(exe_name: str) -> int | None:
    """Front-most visible window owned by exe_name (e.g. 'antigravity.exe')."""
    import ctypes
    from ctypes import wintypes

    exe_name = exe_name.lower()
    for hwnd in _top_level_windows():
        pid = wintypes.DWORD()
        _user32().GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if _process_exe(pid.value) == exe_name:
            return hwnd
    return None


def _find_window_by_title_suffix(keywords: tuple[str, ...]) -> int | None:
    """Fallback: a title that IS the app name or ends with ' - <app>' (VS Code-style titles)."""
    for hwnd in _top_level_windows():
        title = _window_title(hwnd)
        if any(title == kw or title.endswith(f" - {kw}") for kw in keywords):
            return hwnd
    return None


def _force_foreground(hwnd: int) -> bool:
    """SetForegroundWindow from a background process (the Web UI server / hotkey thread).

    Windows only lets the foreground app hand over focus; a synthetic Alt press lifts that lock.
    """
    u = _user32()
    if u.IsIconic(hwnd):
        u.ShowWindow(hwnd, 9)  # SW_RESTORE
    if u.GetForegroundWindow() == hwnd:
        return True
    u.keybd_event(0x12, 0, 0, 0)  # Alt down
    u.keybd_event(0x12, 0, 2, 0)  # Alt up
    u.SetForegroundWindow(hwnd)
    for _ in range(10):
        if u.GetForegroundWindow() == hwnd:
            return True
        time.sleep(0.03)
    return False


def _wait_modifiers_released(timeout_sec: float = 1.5) -> None:
    """Wait until Ctrl, Shift, Alt and Win are all up (the user may still hold the hotkey)."""
    if sys.platform != "win32":
        return
    u = _user32()
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        if not any(u.GetAsyncKeyState(vk) & 0x8000 for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return
        time.sleep(0.02)
