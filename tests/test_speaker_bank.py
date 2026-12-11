"""Unit tests for multi-instructor PanelSpeakerBank and retroactive enrollment."""

from pathlib import Path

import numpy as np

from src.speaker_bank import PanelSpeakerBank


def _synth_voice(base_hz: float, duration_sec: float = 1.5, seed: int = 0) -> np.ndarray:
    """Create a distinct synthetic formant-like harmonic signal simulating a speaker."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration_sec, int(16000 * duration_sec), dtype=np.float32)
    sig = (
        0.5 * np.sin(2.0 * np.pi * base_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * (base_hz * 2.5) * t)
        + 0.15 * np.sin(2.0 * np.pi * (base_hz * 5.2) * t)
        + 0.02 * rng.standard_normal(len(t))
    )
    return sig.astype(np.float32)


def test_multi_instructor_enrollment_and_identification() -> None:
    bank = PanelSpeakerBank(similarity_threshold=0.80)

    prof1_a = _synth_voice(125.0, seed=1)
    prof2_a = _synth_voice(245.0, seed=2)
    other_voice = _synth_voice(420.0, seed=3)

    # Open mode before enrollment accepts all speakers
    open_res = bank.identify(prof1_a)
    assert open_res.matched is True
    assert open_res.panel_size == 0

    # Retroactively enroll Instructor 1 from the utterance just heard
    p1 = bank.enroll_last_speaker()
    assert p1 is not None
    assert p1.label == "GV 1"

    # Enroll Instructor 2 directly
    p2 = bank.enroll(prof2_a, label="Cô 2")
    assert p2.label == "Cô 2"
    assert bank.labels == ["GV 1", "Cô 2"]

    # Match new utterances from both instructors
    m1 = bank.identify(_synth_voice(126.0, seed=10))
    m2 = bank.identify(_synth_voice(246.0, seed=11))
    m_other = bank.identify(other_voice)

    assert m1.matched is True and m1.label == "GV 1"
    assert m2.matched is True and m2.label == "Cô 2"
    assert m_other.matched is False and m_other.label == "Khác"


def test_speaker_bank_save_and_load(tmp_path: Path) -> None:
    bank = PanelSpeakerBank(similarity_threshold=0.78)
    bank.enroll(_synth_voice(130.0, seed=4), label="Thầy Hướng Dẫn")
    bank.enroll(_synth_voice(260.0, seed=5), label="Thầy Phản Biện")

    save_file = tmp_path / "panel_bank.json"
    bank.save(save_file)

    reloaded = PanelSpeakerBank.load(save_file)
    assert reloaded.labels == ["Thầy Hướng Dẫn", "Thầy Phản Biện"]
    assert reloaded.similarity_threshold == 0.78
