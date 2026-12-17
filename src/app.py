"""Main CLI entrypoint for the Vi-En Real-Time Q&A Assistant (Antigravity Bridge)."""

from __future__ import annotations

import argparse
import queue
import threading
import time
from pathlib import Path

from src.antigravity_bridge import AntigravityBridge
from src.audio_loopback import AudioSegment, WasapiLoopbackListener
from src.phonetic_corrector import PhoneticAICorrector
from src.slide_extractor import SlideDeckContext, extract_slide_context
from src.speaker_bank import PanelSpeakerBank
from src.stt_engine import LocalWhisperEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Slide-Grounded Vi-En Real-Time Q&A Assistant with Antigravity Bridge"
    )
    parser.add_argument(
        "--slides",
        type=str,
        default=None,
        help="Path to presentation slides or report (.pptx, .pdf, .md, .txt)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="large-v3-turbo",
        help="faster-whisper model name (default: large-v3-turbo for RTX 5060 8GB)",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default="int8_float16",
        help="CTranslate2 quantization (default: int8_float16)",
    )
    parser.add_argument(
        "--hotkey",
        type=str,
        default="ctrl+shift+q",
        help="Global hotkey to push current question to Antigravity (default: ctrl+shift+q)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["defense", "quick", "deep"],
        default="defense",
        help="Answer depth mode: 'defense' (headline + deep explanation + follow-up), 'quick', or 'deep'",
    )
    parser.add_argument(
        "--no-focus",
        action="store_true",
        help="Only copy structured prompt to clipboard without focusing Antigravity window",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the modern local Web UI dashboard (http://127.0.0.1:8765)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for the local Web UI server (default: 8765)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run a local end-to-end simulation without joining Microsoft Teams",
    )
    return parser.parse_args()


def run_simulation(slides_path: str | None, mode: str = "defense") -> None:
    """Dry-run demonstration of Slide Extraction -> Phonetic Correction -> Antigravity Payload."""
    deck: SlideDeckContext | None = extract_slide_context(slides_path) if slides_path else None
    corrector = PhoneticAICorrector(extra_terms=deck.hotwords if deck else None)
    bridge = AntigravityBridge(deck_context=deck, auto_focus=False, answer_mode=mode)

    sample_raw = (
        "Thầy muốn hỏi là khi em dùng lô ra để phai tun mô hình chăn pho mơ "
        "thì ép một sco tăng nhưng có bị ô vơ phít tinh hay ha lu xi nây sần khi ghép rắc không?"
    )
    corr = corrector.correct(sample_raw)
    res = bridge.send(corr.corrected_text, dry_run=True)

    print("=== SIMULATION MODE (No Teams audio required) ===")
    print(f"Raw ASR      : {sample_raw}")
    print(f"Cleaned Q&A  : {corr.corrected_text}")
    print(f"Corrections  : {corr.replacements}")
    print(f"Corrector ms : {corr.latency_ms} ms")
    print("\n--- Payload Ready for Antigravity ---")
    print(res.payload)
    print(f"\n[Status] {res.note} ({res.dispatch_latency_ms} ms)")


def run_live(args: argparse.Namespace) -> None:
    """Launch live WASAPI Loopback -> RTX 5060 STT -> Phonetic Corrector -> HUD -> Antigravity."""
    from src.overlay_ui import GlanceableHUD

    deck: SlideDeckContext | None = None
    if args.slides:
        deck = extract_slide_context(args.slides)
        print(f"[Slides] Loaded {len(deck.chunks)} chunks & {len(deck.hotwords)} AI hotwords from {Path(args.slides).name}")

    corrector = PhoneticAICorrector(extra_terms=deck.hotwords if deck else None)
    bridge = AntigravityBridge(deck_context=deck, auto_focus=not args.no_focus, answer_mode=args.mode)
    speaker_bank = PanelSpeakerBank(similarity_threshold=0.80)
    stt = LocalWhisperEngine(
        model_size=args.model,
        device="cuda",
        compute_type=args.compute_type,
        initial_prompt=deck.build_whisper_prompt() if deck else None,
        hotwords=deck.hotwords if deck else None,
    )

    seg_queue: queue.Queue[AudioSegment] = queue.Queue()

    def _on_send(question_text: str, selected_mode: str) -> None:
        res = bridge.send(question_text, answer_mode=selected_mode)
        hud.set_status(
            f"Sent [{selected_mode}] ({res.dispatch_latency_ms} ms)",
            note=res.note,
        )

    def _on_enroll() -> None:
        profile = speaker_bank.enroll_last_speaker()
        if profile is None:
            hud.set_status("Chưa có đoạn giọng nói nào để lưu mẫu GV!")
        else:
            hud.set_status(
                f"Đã lưu giọng {profile.label} vào Hội đồng!",
                note=f"Hội đồng: {', '.join(speaker_bank.labels)}",
            )

    hud = GlanceableHUD(
        on_send_clicked=_on_send,
        on_enroll_clicked=_on_enroll,
        hotkey_label=args.hotkey.upper(),
        default_mode=args.mode,
    )
    listener = WasapiLoopbackListener(on_segment=lambda seg: seg_queue.put(seg))

    def _worker() -> None:
        hud.set_status(f"Loading {args.model} ({args.compute_type}) on RTX 5060...")
        stt.load()
        listener.start()
        hud.set_status(f"Listening: {listener.device_name} ({stt.device}/{stt.compute_type})")

        while True:
            seg = seg_queue.get()
            spk = speaker_bank.identify(seg.audio_f32_16k)
            if hud.is_panel_filter_enabled() and spk.panel_size > 0 and not spk.matched:
                hud.set_status(
                    f"Bỏ qua giọng [Khác] (score={spk.score}) — bấm '+ Lưu GV mới' nếu đây là GV mới",
                )
                continue

            stt_res = stt.transcribe(seg.audio_f32_16k)
            if not stt_res.text:
                continue
            corr = corrector.correct(stt_res.text)
            total_ms = round((time.perf_counter() - seg.capture_end_ts) * 1000.0, 1)
            prefix = f"[{spk.label}] " if spk.panel_size > 0 else ""
            hud.append_transcript(
                prefix + corr.corrected_text,
                f"Spk: {spk.label} ({spk.score}) | STT: {stt_res.stt_latency_ms}ms | Total: {total_ms}ms",
            )

    threading.Thread(target=_worker, name="stt-worker", daemon=True).start()

    try:
        import keyboard

        def _on_hotkey() -> None:
            listener.flush_now()
            time.sleep(0.15)
            hud.trigger_send_from_thread()

        keyboard.add_hotkey(args.hotkey, _on_hotkey)
    except Exception:
        hud.set_status("Listening (install 'keyboard' for global hotkey; click button to send)")

    try:
        hud.run()
    finally:
        listener.stop()


def main() -> None:
    args = parse_args()
    if args.simulate:
        run_simulation(args.slides, mode=args.mode)
    elif args.web:
        from src.web_server import run_web_ui

        run_web_ui(
            slides_path=args.slides,
            model_size=args.model,
            compute_type=args.compute_type,
            port=args.port,
            hotkey=args.hotkey,
            auto_focus=not args.no_focus,
            mode=args.mode,
        )
    else:
        run_live(args)


if __name__ == "__main__":
    main()
