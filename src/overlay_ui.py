"""Minimal always-on-top Tkinter HUD for real-time Q&A monitoring & 1-click Antigravity push."""

from __future__ import annotations

import tkinter as tk
from typing import Callable


class GlanceableHUD:
    """Compact dark overlay positioned at top-center (near webcam) for low cognitive load."""

    def __init__(
        self,
        on_send_clicked: Callable[[str, str], None],
        on_clear_clicked: Callable[[], None] | None = None,
        on_enroll_clicked: Callable[[], None] | None = None,
        hotkey_label: str = "Ctrl+Shift+Q",
        default_mode: str = "defense",
    ) -> None:
        self.on_send_clicked = on_send_clicked
        self.on_clear_clicked = on_clear_clicked
        self.on_enroll_clicked = on_enroll_clicked
        self.mode_var: tk.StringVar | None = None
        self.filter_panel_var: tk.BooleanVar | None = None

        self.root = tk.Tk()
        self.root.title("Vi-En Real-Time Q&A HUD")
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.92)
        self.root.configure(bg="#12141a")
        self.root.geometry("760x240+280+24")

        # Status bar
        top_bar = tk.Frame(self.root, bg="#1b1f29", padx=10, pady=6)
        top_bar.pack(fill=tk.X)

        self.status_var = tk.StringVar(value="Ready | Local RTX 5060 STT")
        tk.Label(
            top_bar,
            textvariable=self.status_var,
            fg="#7dd3fc",
            bg="#1b1f29",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        self.latency_var = tk.StringVar(value="Latency: -- ms")
        tk.Label(
            top_bar,
            textvariable=self.latency_var,
            fg="#a7f3d0",
            bg="#1b1f29",
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT)

        # Transcript box
        self.text_box = tk.Text(
            self.root,
            height=5,
            wrap=tk.WORD,
            bg="#12141a",
            fg="#f8fafc",
            insertbackground="#f8fafc",
            font=("Segoe UI", 11),
            relief=tk.FLAT,
            padx=12,
            pady=8,
        )
        self.text_box.pack(fill=tk.BOTH, expand=True)

        # Controls
        btn_bar = tk.Frame(self.root, bg="#1b1f29", padx=10, pady=6)
        btn_bar.pack(fill=tk.X)

        tk.Button(
            btn_bar,
            text=f"Send to Antigravity ({hotkey_label})",
            command=self._handle_send,
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        tk.Button(
            btn_bar,
            text="Clear",
            command=self._handle_clear,
            bg="#334155",
            fg="#e2e8f0",
            relief=tk.FLAT,
            padx=10,
            pady=4,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(6, 6))

        tk.Button(
            btn_bar,
            text="+ Lưu GV mới",
            command=self._handle_enroll,
            bg="#0f766e",
            fg="#ffffff",
            activebackground="#115e59",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=10,
            pady=4,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.filter_panel_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            btn_bar,
            text="Chỉ lọc GV",
            variable=self.filter_panel_var,
            bg="#1b1f29",
            fg="#fbbf24",
            selectcolor="#0f172a",
            activebackground="#1b1f29",
            activeforeground="#fbbf24",
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 10))

        self.mode_var = tk.StringVar(value=default_mode)
        for mode_val, label in (("defense", "Bảo vệ (2 tầng)"), ("deep", "Sâu"), ("quick", "Nhanh")):
            tk.Radiobutton(
                btn_bar,
                text=label,
                variable=self.mode_var,
                value=mode_val,
                bg="#1b1f29",
                fg="#e2e8f0",
                selectcolor="#0f172a",
                activebackground="#1b1f29",
                activeforeground="#ffffff",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=2)

        self.note_var = tk.StringVar(value="Hội đồng: 0 GV (Mở)")
        tk.Label(
            btn_bar,
            textvariable=self.note_var,
            fg="#94a3b8",
            bg="#1b1f29",
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT)

    def get_current_text(self) -> str:
        return self.text_box.get("1.0", tk.END).strip()

    def append_transcript(self, text: str, latency_summary: str) -> None:
        """Thread-safe UI update."""
        def _update():
            existing = self.get_current_text()
            if existing:
                self.text_box.insert(tk.END, " " + text)
            else:
                self.text_box.insert(tk.END, text)
            self.text_box.see(tk.END)
            self.latency_var.set(latency_summary)

        self.root.after(0, _update)

    def set_status(self, status: str, note: str | None = None) -> None:
        def _update():
            self.status_var.set(status)
            if note is not None:
                self.note_var.set(note)

        self.root.after(0, _update)

    def is_panel_filter_enabled(self) -> bool:
        return bool(self.filter_panel_var and self.filter_panel_var.get())

    def _handle_enroll(self) -> None:
        if self.on_enroll_clicked:
            self.on_enroll_clicked()

    def _handle_send(self) -> None:
        q = self.get_current_text()
        if q:
            mode = self.mode_var.get() if self.mode_var else "defense"
            self.on_send_clicked(q, mode)
            # Start the next question from an empty box (payload stays on the clipboard).
            self.text_box.delete("1.0", tk.END)

    def _handle_clear(self) -> None:
        self.text_box.delete("1.0", tk.END)
        if self.on_clear_clicked:
            self.on_clear_clicked()

    def trigger_send_from_thread(self) -> None:
        self.root.after(0, self._handle_send)

    def run(self) -> None:
        self.root.mainloop()
