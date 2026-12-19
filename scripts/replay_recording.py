"""Replay a recorded Teams meeting through the live pipeline (segmenter -> Whisper -> corrector).

Use it to check how the tool would have heard a real class, without joining Teams:

    python -X utf8 scripts/replay_recording.py "Buổi 8.mp4" --start 01:05:00 --end 01:17:30 \
        --context-dir "C:/.../Trí tuệ nhân tạo cho hệ thống nhúng" --reference "Transcript/Buổi 8.txt"

Each utterance is cut by the same UtteranceSegmenter the WASAPI listener uses, so segment
boundaries and lengths match what the Web UI would get. A Markdown report is written to reports/.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio_loopback import UtteranceSegmenter  # noqa: E402
from src.phonetic_corrector import PhoneticAICorrector  # noqa: E402
from src.project_context import build_multi_context, merged_hotwords, whisper_prompt  # noqa: E402
from src.stt_engine import LocalWhisperEngine  # noqa: E402

CHUNK_SAMPLES = 800  # 50 ms at 16 kHz, like the live capture loop


def parse_hms(value: str) -> float:
    parts = [float(p) for p in value.split(":")]
    secs = 0.0
    for p in parts:
        secs = secs * 60 + p
    return secs


def fmt_hms(secs: float) -> str:
    secs = int(secs)
    return f"{secs // 3600:02d}:{secs % 3600 // 60:02d}:{secs % 60:02d}"


@dataclass
class ReplayLine:
    start: float
    end: float
    raw: str
    corrected: str
    replacements: list[tuple[str, str]]
    stt_ms: float
    fix_ms: float


def iter_audio_chunks(path: Path, start: float, end: float):
    """Yield (time_sec, 50 ms float32 chunk) of 16 kHz mono audio between start and end."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        if start > 0:
            container.seek(int(start * 1_000_000))  # container-level seek, microseconds
        buf = np.zeros(0, dtype=np.float32)
        buf_t: float | None = None
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            for out in resampler.resample(frame):
                pcm = out.to_ndarray().reshape(-1).astype(np.float32)
                t = float(out.time) if out.time is not None else frame.time
                if t + len(pcm) / 16000 < start:
                    continue
                if t < start:  # trim the part before the requested start after a keyframe seek
                    pcm = pcm[int((start - t) * 16000) :]
                    t = start
                if buf_t is None:
                    buf_t = t
                buf = np.concatenate([buf, pcm])
                while len(buf) >= CHUNK_SAMPLES:
                    yield buf_t, buf[:CHUNK_SAMPLES]
                    buf = buf[CHUNK_SAMPLES:]
                    buf_t += CHUNK_SAMPLES / 16000
                    if buf_t >= end:
                        return


def load_reference(path: Path | None, start: float, end: float) -> list[tuple[float, str]]:
    if path is None or not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\[(\d{1,2}:\d{2}:\d{2})\]\s*(.*)", line)
        if m:
            t = parse_hms(m.group(1))
            if start <= t <= end:
                out.append((t, m.group(2)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", help="Video/audio file (.mp4, .m4a, .wav ...)")
    ap.add_argument("--start", default="00:00:00", help="Start time hh:mm:ss")
    ap.add_argument("--end", default=None, help="End time hh:mm:ss (default: start + 5 minutes)")
    ap.add_argument("--context-dir", action="append", default=None, help="Course folder(s) for hotwords")
    ap.add_argument("--reference", default=None, help="Existing [hh:mm:ss] transcript to compare with")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--compute-type", default="int8_float16")
    ap.add_argument("--out", default=None, help="Markdown report path (default: reports/replay_<name>.md)")
    args = ap.parse_args()

    rec = Path(args.recording)
    start = parse_hms(args.start)
    end = parse_hms(args.end) if args.end else start + 300

    project = build_multi_context(args.context_dir) if args.context_dir else None
    hot = merged_hotwords(None, project)
    corrector = PhoneticAICorrector(extra_terms=hot)
    stt = LocalWhisperEngine(
        model_size=args.model,
        device="cuda",
        compute_type=args.compute_type,
        initial_prompt=whisper_prompt(None, project),
        hotwords=hot,
    )
    t_load = time.perf_counter()
    stt.load(warmup=True)
    print(f"[Model] {args.model} ({stt.device}/{stt.compute_type}) nạp trong {time.perf_counter() - t_load:.1f}s")
    if project:
        print(f"[Context] {len(project.hotwords)} thuật ngữ từ folder môn: {', '.join(project.hotwords[:15])}...")

    segmenter = UtteranceSegmenter()
    lines: list[ReplayLine] = []
    seg_start: float | None = None
    stt_total = 0.0

    def handle(audio: np.ndarray, t_end: float) -> None:
        nonlocal stt_total
        res = stt.transcribe(audio)
        stt_total += res.stt_latency_ms / 1000
        if not res.text:
            return
        corr = corrector.correct(res.text)
        t0 = t_end - len(audio) / 16000
        line = ReplayLine(t0, t_end, res.text, corr.corrected_text, corr.replacements, res.stt_latency_ms, corr.latency_ms)
        lines.append(line)
        fixes = f"  ⟵ sửa {corr.replacements}" if corr.replacements else ""
        print(f"[{fmt_hms(t0)}] ({len(audio) / 16000:4.1f}s, STT {res.stt_latency_ms:5.0f} ms) {corr.corrected_text}{fixes}")

    t_wall = time.perf_counter()
    last_t = start
    for t, chunk in iter_audio_chunks(rec, start, end):
        last_t = t + len(chunk) / 16000
        audio = segmenter.feed(chunk)
        if audio is not None:
            handle(audio, last_t)
    tail = segmenter.flush()
    if tail is not None:
        handle(tail, last_t)
    wall = time.perf_counter() - t_wall
    audio_sec = max(1e-6, last_t - start)

    stt_ms = sorted(l.stt_ms for l in lines) or [0.0]
    p50 = stt_ms[len(stt_ms) // 2]
    p95 = stt_ms[min(len(stt_ms) - 1, int(len(stt_ms) * 0.95))]
    n_fix = sum(len(l.replacements) for l in lines)
    summary = (
        f"{len(lines)} câu trong {audio_sec / 60:.1f} phút audio | STT P50 {p50:.0f} ms, P95 {p95:.0f} ms | "
        f"tổng thời gian STT {stt_total:.1f}s = {stt_total / audio_sec * 100:.1f}% thời lượng audio | "
        f"{n_fix} lần sửa thuật ngữ"
    )
    print("\n" + summary)

    ref = load_reference(Path(args.reference) if args.reference else None, start, end)
    out = Path(args.out) if args.out else ROOT / "reports" / f"replay_{re.sub(r'\W+', '_', rec.stem).strip('_')[:40]}_{args.start.replace(':', '')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    md = [
        f"# Replay: {rec.name} ({fmt_hms(start)} → {fmt_hms(end)})",
        "",
        f"- Model: `{args.model}` / `{stt.compute_type}` trên `{stt.device}`; xử lý xong trong {wall:.0f}s",
        f"- {summary}",
        f"- Ngữ cảnh: {project.root if project else 'không'}",
        "",
        "| Thời điểm | Dài | STT ms | Tool nghe được (sau sửa) | Sửa thuật ngữ | Transcript Teams cùng lúc |",
        "|---|---:|---:|---|---|---|",
    ]
    for l in lines:
        teams = " ".join(txt for t, txt in ref if l.start - 1.5 <= t <= l.end + 0.5)
        fixes = ", ".join(f"{a}→{b}" for a, b in l.replacements)
        md.append(
            f"| {fmt_hms(l.start)} | {l.end - l.start:.1f}s | {l.stt_ms:.0f} | {l.corrected.replace('|', '/')} | "
            f"{fixes} | {teams.replace('|', '/')} |"
        )
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Report] {out}")


if __name__ == "__main__":
    main()
