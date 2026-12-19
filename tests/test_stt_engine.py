"""Tests for the Whisper prompt-echo guard (no GPU / model needed)."""

import numpy as np

from src.stt_engine import LocalWhisperEngine, looks_like_prompt_echo

TERMS = {"sram", "yolo", "ram", "esp32-s3", "psram", "int8", "fp32", "ssd", "oled"}


def test_prompt_echo_detected_on_real_garbage_from_buoi_8() -> None:
    assert looks_like_prompt_echo(
        "thứ 4K schnell cổ tư, SRAM YOLO, AIY, RAM, Saturday, URL UX, INSS-CAM, PSRAM YOLO, ESP32-S3, PDF-S3", TERMS
    )
    assert looks_like_prompt_echo("Hãy cho kết ẩn, TSNG, ESP32-S3-CAM, BNDH, BNDHQ, NBA-D-SSD, SWIETC-CAM, BNDHQ", TERMS)
    assert looks_like_prompt_echo("ESP32-S3, SNIEM 1 MIMIMIMIMIMIMIMIMIMIMI", TERMS)


def test_real_questions_with_terms_are_kept() -> None:
    assert not looks_like_prompt_echo("Tại sao lại lấy cái ngưỡng là 50dB?", TERMS)
    assert not looks_like_prompt_echo(
        "Nhóm em lượng tử hóa INT8 trên ESP32-S3 thay vì FP32 vì SRAM chỉ có 512KB và PSRAM chậm hơn", TERMS
    )
    assert not looks_like_prompt_echo("", TERMS)


class _FakeSeg:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModel:
    def __init__(self, primed: str, plain: str) -> None:
        self.primed, self.plain, self.calls = primed, plain, []

    def transcribe(self, _audio, **kwargs):
        self.calls.append(kwargs)
        text = self.primed if "initial_prompt" in kwargs else self.plain
        return [_FakeSeg(text)], None


def _engine(model: _FakeModel) -> LocalWhisperEngine:
    eng = LocalWhisperEngine(
        initial_prompt="Câu hỏi vấn đáp: SRAM, YOLO, RAM, ESP32-S3, PSRAM", hotwords=["SRAM", "YOLO"]
    )
    eng._model = model
    return eng


def test_echo_is_retried_without_prompt_and_term_list_sent_once() -> None:
    model = _FakeModel("SRAM, YOLO, RAM, ESP32-S3, PSRAM, YOLO, SRAM", "Nó ghép giữa 2 chữ gì?")
    res = _engine(model).transcribe(np.zeros(16000, dtype=np.float32))
    assert res.text == "Nó ghép giữa 2 chữ gì?"
    assert res.note == "retried without prompt"
    assert "hotwords" not in model.calls[0]  # prompt already carries the terms
    assert "initial_prompt" not in model.calls[1]
    assert model.calls[0]["max_new_tokens"] <= 40


def test_echo_twice_is_dropped() -> None:
    model = _FakeModel("SRAM, YOLO, RAM, ESP32-S3, PSRAM, YOLO", "MIMIMIMIMIMIMIMIMI")
    res = _engine(model).transcribe(np.zeros(16000, dtype=np.float32))
    assert res.text == "" and res.note == "dropped prompt echo"


def test_youtube_outro_and_prompt_sentence_hallucinations() -> None:
    assert looks_like_prompt_echo("Câu hỏi vấn đề này, nếu bạn có thể nhận thêm nhiều thông tin, hãy subscribe cho kênh lalaschool", TERMS)
    assert looks_like_prompt_echo("Câu hỏi vấn đề nữ tiếng Việt có thuật ngữ tiếng Việt có thuật ngữ tiếng Việt.", TERMS)
    assert not looks_like_prompt_echo("Câu hỏi này em trả lời sao?", TERMS)


def test_stuttered_word_runs_are_collapsed() -> None:
    from src.stt_engine import _collapse_word_runs

    assert _collapse_word_runs("nó chia trung bình à à à à à à") == "nó chia trung bình à"
    assert _collapse_word_runs("rồi rồi được") == "rồi rồi được"


def test_whisper_prompt_is_a_bare_term_list() -> None:
    from src.project_context import ContextChunk, ProjectContext, whisper_prompt

    proj = ProjectContext(root="x", chunks=[ContextChunk("a.md", "project", "t", "x")], hotwords=["INT8", "ESP32-S3"])
    assert whisper_prompt(None, proj) == "INT8, ESP32-S3."
    assert whisper_prompt(None, None) is None


def test_more_buoi_8_hallucinations() -> None:
    assert looks_like_prompt_echo("Để không bỏ lỡ những video hấp dẫn", TERMS)
    assert looks_like_prompt_echo("好", TERMS)
    assert not looks_like_prompt_echo("Vậy mô hình nhận dạng nghe điện thoại dùng mô hình gì?", TERMS)
