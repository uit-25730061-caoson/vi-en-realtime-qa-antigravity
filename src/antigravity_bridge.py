"""Context-aware bridge that formats glanceable prompts and injects them directly into Antigravity."""

from __future__ import annotations

import time
from dataclasses import dataclass

import pyperclip

from src.slide_extractor import SlideDeckContext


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
    ) -> None:
        self.deck_context = deck_context
        self.window_keywords = window_keywords
        self.auto_focus = auto_focus
        self.auto_submit = auto_submit
        self.max_bullets = max_bullets

    def build_payload(self, cleaned_question: str, top_k_slides: int = 2) -> str:
        """Build a concise, slide-grounded prompt enforcing glanceable 3-bullet micro-cues."""
        lines = ["[LIVE Q&A - TRẢ LỜI SIÊU NGẮN ĐỂ NHÌN LƯỚT]"]

        if self.deck_context is not None:
            relevant = self.deck_context.retrieve_relevant(cleaned_question, top_k=top_k_slides)
            if relevant:
                lines.append("Ngữ cảnh slide liên quan:")
                for chunk in relevant:
                    lines.append(f"- Slide {chunk.index} ({chunk.title}): {chunk.compact_summary(200)}")

        lines.extend(
            [
                "",
                "Câu hỏi vừa nghe:",
                f'"{cleaned_question.strip()}"',
                "",
                "Yêu cầu trả lời:",
                f"- Tối đa {self.max_bullets} gạch đầu dòng, mỗi ý <= 18 từ.",
                "- Đi thẳng vào ý chính + dẫn số liệu/công thức từ slide nếu có.",
                "- Không chào hỏi, không giải thích dài dòng.",
            ]
        )
        return "\n".join(lines)

    def send(self, cleaned_question: str, dry_run: bool = False) -> BridgeDispatchResult:
        """Copy formatted payload to clipboard and (optionally) focus Antigravity + paste + Enter."""
        t0 = time.perf_counter()
        payload = self.build_payload(cleaned_question)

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
            submitted, note = self._paste_and_submit()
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
        try:
            import pygetwindow as gw
        except ImportError:
            return None

        for kw in self.window_keywords:
            matches = [w for w in gw.getWindowsWithTitle(kw) if w.title]
            if matches:
                win = matches[0]
                try:
                    if win.isMinimized:
                        win.restore()
                    win.activate()
                    time.sleep(0.12)
                    return str(win.title)
                except Exception:
                    return None
        return None

    def _paste_and_submit(self) -> tuple[bool, str]:
        try:
            import pyautogui
        except ImportError:
            return False, "pyautogui not installed; payload is on clipboard (press Ctrl+V)."

        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.08)
        if self.auto_submit:
            pyautogui.press("enter")
            return True, "Injected & submitted to Antigravity."
        return False, "Pasted into Antigravity (auto-submit disabled)."
