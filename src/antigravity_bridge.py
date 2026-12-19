"""Context-aware bridge that formats glanceable prompts and injects them directly into Antigravity."""

from __future__ import annotations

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
    ) -> None:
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
    ) -> str:
        """Build a slide-grounded prompt using progressive-disclosure formatting.

        Supported modes:
        - 'defense' (default): 2-tier layered answer (1-line headline + 2-3 technical explanations
          with mechanisms/numbers + 1 anticipated follow-up cue).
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
            done, course = pc.retrieve(cleaned_question, k_project=3, k_course=2)
            if done:
                lines.append("Nhóm đã làm (trích tài liệu/code đồ án):")
                for c in done:
                    lines.append(f"- [{_short_source(c.source)}] {c.snippet(550, cleaned_question)}")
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
                    "1. **Mở lời chốt ý (1 câu ngắn):** Để nhìn lướt 2 giây nói ngay, không bị khựng.",
                    f"2. **Giải thích sâu ({self.max_bullets} ý):** Mỗi ý in đậm từ khóa chính + giải thích 1–2 câu rõ bản chất/cơ chế + dẫn số liệu/công thức từ slide nếu có.",
                    "3. **Phòng thủ câu hỏi xoáy (1 dòng):** Dự đoán 1 ý thầy dễ hỏi tiếp và hướng trả lời nhanh.",
                ]
            )
        if pc is not None:
            lines.extend(
                [
                    "",
                    "Lưu ý: trả lời với vai thành viên nhóm, ưu tiên những gì nhóm đã thực sự làm ở phần trích đồ án; "
                    "chỉ dùng số liệu có trong ngữ cảnh trên, nếu không có thì nói rõ là tài liệu nhóm chưa ghi, không bịa.",
                ]
            )
        return "\n".join(lines)

    def send(
        self,
        cleaned_question: str,
        dry_run: bool = False,
        answer_mode: str | None = None,
    ) -> BridgeDispatchResult:
        """Copy formatted payload to clipboard and (optionally) focus Antigravity + paste + Enter."""
        t0 = time.perf_counter()
        payload = self.build_payload(cleaned_question, answer_mode=answer_mode)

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
