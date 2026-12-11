# 04 — Antigravity Integration & Glanceable Micro-Cue Protocol

## 1. How the Antigravity Bridge Works

Rather than replacing Antigravity with a separate LLM API key, this project integrates **directly** with your active Antigravity conversation (which already has full access to your workspace, code, reports, and slides):

1. **Pre-Session Setup (30 seconds before presenting):**
   - Open an Antigravity conversation inside your presentation project workspace.
   - Optionally attach or reference your slide deck / report once.
   - Launch the local listener:
     ```powershell
     python -m src.app --slides path\to\slides.pptx
     ```
2. **During Q&A:**
   - The floating HUD displays the instructor's live cleaned question in real time.
   - Press **`Ctrl + Shift + Q`** (or click **Send to Antigravity**) as soon as the instructor finishes speaking.
   - `AntigravityBridge` finds the open Antigravity window by title, copies the structured prompt to clipboard, focuses the window, pastes (`Ctrl+V`), and presses `Enter`.
   - If the Antigravity window is not found (or `--no-focus` is enabled), the structured prompt is still placed on your clipboard so you can paste manually with zero data loss.

---

## 2. Glanceable Micro-Cue Prompt Format

To prevent cognitive overload while speaking live, every injected message enforces a strict **3-bullet glanceable format**:

```text
[LIVE Q&A - TRẢ LỜI SIÊU NGẮN ĐỂ NHÌN LƯỚT]
Ngữ cảnh slide liên quan:
- Slide 7: LoRA Fine-Tuning & F1-score comparison (rank r=8, alpha=16)...

Câu hỏi vừa nghe:
"Khi em dùng LoRA để fine-tune Transformer thì F1-score tăng nhưng có bị overfitting không?"

Yêu cầu trả lời:
- Tối đa 3 gạch đầu dòng, mỗi ý <= 18 từ.
- Đi thẳng vào ý chính + dẫn số liệu/công thức từ slide nếu có.
- Không chào hỏi, không giải thích dài dòng.
```

---

## 3. Screen-Sharing Safety Checklist (Microsoft Teams)

- Always use **Share Window** (select only PowerPoint, PDF viewer, or browser demo tab).
- **Never** use *Share Entire Screen* while the HUD or Antigravity is open on the same monitor.
- Place the floating HUD at the top-center of your screen (near your webcam) so glancing at the question/cues maintains natural eye contact.
