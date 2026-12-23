"""Unit tests for choosing which output device to capture (--speaker)."""

import pytest

from src.audio_loopback import select_loopback_device

DEVICES = [
    {"name": "Realtek Digital Output (Realtek(R) Audio) [Loopback]"},
    {"name": "Speakers (AB13X USB Audio) [Loopback]"},
    {"name": "Headphones (2- Comica_EJoy Uni) [Loopback]"},
    {"name": "Speakers (Steam Streaming Speakers) [Loopback]"},
]


def test_default_output_used_when_no_speaker_given() -> None:
    dev = select_loopback_device(DEVICES, "Speakers (AB13X USB Audio)")
    assert dev["name"] == "Speakers (AB13X USB Audio) [Loopback]"


def test_speaker_name_overrides_windows_default_case_insensitive() -> None:
    dev = select_loopback_device(DEVICES, "Headphones (2- Comica_EJoy Uni)", "ab13x")
    assert dev["name"] == "Speakers (AB13X USB Audio) [Loopback]"


def test_unknown_speaker_lists_available_devices() -> None:
    with pytest.raises(ValueError) as err:
        select_loopback_device(DEVICES, "Speakers (AB13X USB Audio)", "JBL")
    assert "AB13X" in str(err.value)


def test_ambiguous_speaker_is_rejected() -> None:
    with pytest.raises(ValueError, match="nhiều loa"):
        select_loopback_device(DEVICES, "Speakers (AB13X USB Audio)", "Speakers")


def test_segmenter_cuts_on_silence_and_drops_short_blips() -> None:
    import numpy as np

    from src.audio_loopback import UtteranceSegmenter

    seg = UtteranceSegmenter()
    loud = np.full(800, 0.1, dtype=np.float32)  # 50 ms at 16 kHz
    quiet = np.zeros(800, dtype=np.float32)

    out = [seg.feed(loud) for _ in range(20)]  # 1 s of speech
    out += [seg.feed(quiet) for _ in range(20)]  # 1 s silence > 0.85 s hangover
    done = [a for a in out if a is not None]
    assert len(done) == 1 and 1.8 <= len(done[0]) / 16000 <= 2.0

    assert all(seg.feed(quiet) is None for _ in range(10))  # silence alone emits nothing
    seg.feed(loud)  # 50 ms blip
    assert seg.flush() is None  # shorter than min_speech_sec


def test_segmenter_caps_long_utterances() -> None:
    import numpy as np

    from src.audio_loopback import UtteranceSegmenter

    seg = UtteranceSegmenter(max_utterance_sec=2.0)
    loud = np.full(800, 0.1, dtype=np.float32)
    done = [a for a in (seg.feed(loud) for _ in range(100)) if a is not None]
    assert len(done) == 2 and all(len(a) == 32000 for a in done)


def test_segmenter_ends_utterance_when_loopback_goes_quiet() -> None:
    """No packets at all (nothing playing) must still end the utterance after the hangover."""
    import numpy as np

    from src.audio_loopback import UtteranceSegmenter

    seg = UtteranceSegmenter()
    loud = np.full(800, 0.1, dtype=np.float32)
    for _ in range(20):
        assert seg.feed(loud) is None
    assert seg.idle(0.5) is None
    done = seg.idle(0.5)
    assert done is not None and len(done) == 16000
    assert seg.idle(5.0) is None  # nothing buffered any more


def test_segmenter_previews_while_speaking_and_at_pause() -> None:
    import numpy as np

    from src.audio_loopback import UtteranceSegmenter

    seg = UtteranceSegmenter()
    loud = np.full(800, 0.1, dtype=np.float32)
    quiet = np.zeros(800, dtype=np.float32)
    previews, finals = [], []
    for i, chunk in enumerate([loud] * 50 + [quiet] * 20):  # 2.5 s speech, 1 s silence
        done = seg.feed(chunk)
        if done is not None:
            finals.append(i)
        elif seg.poll_partial() is not None:
            previews.append(round((i + 1) * 0.05, 2))
    assert len(previews) == 3 and previews[:2] == [1.0, 2.0]
    assert 2.75 <= previews[2] <= 2.9  # about 0.3 s after the last word
    assert len(finals) == 1  # previews do not consume the utterance
