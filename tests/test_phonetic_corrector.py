"""Unit tests for sub-15ms Vietnamese-to-English phonetic AI corrector."""

from src.phonetic_corrector import PhoneticAICorrector


def test_phonetic_correction_replaces_ai_terms() -> None:
    corrector = PhoneticAICorrector()
    raw = "Khi em dùng lô ra để phai tun chăn pho mơ thì ép một sco có tăng và tránh ô vơ phít tinh không?"
    res = corrector.correct(raw)

    assert "LoRA" in res.corrected_text
    assert "fine-tune" in res.corrected_text
    assert "Transformer" in res.corrected_text
    assert "F1-score" in res.corrected_text
    assert "overfitting" in res.corrected_text
    assert res.latency_ms < 15.0


def test_fuzzy_recovery_with_slide_extra_terms() -> None:
    corrector = PhoneticAICorrector(extra_terms=["DeepSeek-R1", "RoPE"])
    res = corrector.correct("Mô hình Transfomer dùng KV-cache rất nhanh")
    assert "Transformer" in res.corrected_text
    assert "KV-Cache" in res.corrected_text


def test_everyday_vietnamese_phrases_are_not_rewritten() -> None:
    corrector = PhoneticAICorrector()
    res = corrector.correct("Phần này hơi rắc rối, bãi rác dữ liệu, mô hình gan dạ")
    assert res.corrected_text == "Phần này hơi rắc rối, bãi rác dữ liệu, mô hình gan dạ"
    assert res.replacements == []


def test_protected_phrase_does_not_block_real_ai_term_in_same_sentence() -> None:
    corrector = PhoneticAICorrector()
    res = corrector.correct("Khi ghép rắc thì có rắc rối gì không")
    assert res.corrected_text == "Khi ghép RAG thì có rắc rối gì không"


def test_buoi_8_log_mel_and_model_pronunciations() -> None:
    from src.phonetic_corrector import PhoneticAICorrector

    out = PhoneticAICorrector().correct("các bạn dùng hàm lóc mail để làm gì, cái mô đồ học trên hình").corrected_text
    assert "log-Mel" in out and "model" in out
