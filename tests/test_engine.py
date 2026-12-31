"""Unit tests for WhisperASREngine validation, VAD threshold propagation, and seek-gap recovery."""

from types import SimpleNamespace
import threading

import numpy as np
import pytest

from transcriber.engine import DEFAULT_VAD_THRESHOLD, TranscriptionCancelledError, WhisperASREngine


def _seg(start: float, end: float, text: str):
    return SimpleNamespace(start=start, end=end, text=text, avg_logprob=-0.3, no_speech_prob=0.0, words=None)


def test_engine_validates_vad_threshold():
    eng = WhisperASREngine(vad_threshold=DEFAULT_VAD_THRESHOLD)
    assert eng.vad_threshold == 0.15
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            WhisperASREngine(vad_threshold=bad)


def test_engine_recovers_dropped_speech_gap_and_passes_vad_threshold():
    eng = WhisperASREngine(vad_filter=False, vad_threshold=0.2)
    calls = []

    def fake_transcribe(audio, **kwargs):
        calls.append((len(audio), kwargs["vad_parameters"]["threshold"], kwargs.get("repetition_penalty", 1.0)))
        if len(calls) == 1:
            # Simulate Whisper jumping from 10s to 30s on a 40s clip
            return iter([_seg(0.0, 10.0, "بخش اول."), _seg(30.0, 39.0, "بخش سوم.")]), SimpleNamespace(language="fa", language_probability=0.99)
        return iter([_seg(1.0, 18.0, "بخش دوم بازیابی‌شده.")]), SimpleNamespace(language="fa", language_probability=0.99)

    eng._model = SimpleNamespace(transcribe=fake_transcribe)
    sr = 16000
    t = np.arange(40 * sr, dtype=np.float32) / sr
    audio = 0.05 * np.sin(2.0 * np.pi * 300.0 * t)
    res = eng.transcribe_chunk(audio, chunk_start_seconds=0.0, chunk_end_seconds=40.0, language="fa")

    assert len(calls) == 2
    assert calls[0][1] == 0.2
    assert calls[0][2] == 1.0
    assert calls[1][2] == 1.1
    assert [s["text"] for s in res.segments] == ["بخش اول.", "بخش دوم بازیابی‌شده.", "بخش سوم."]
    assert res.segments[1]["start"] == 11.0
    assert res.segments[1]["end"] == 28.0


def test_engine_does_not_retry_silent_gap_and_respects_cancel():
    eng = WhisperASREngine(vad_filter=True, vad_threshold=0.15)
    calls = []

    def fake_transcribe(audio, **kwargs):
        calls.append(len(audio))
        return iter([_seg(0.0, 5.0, "ابتدا."), _seg(25.0, 30.0, "انتها.")]), SimpleNamespace(language="fa", language_probability=1.0)

    eng._model = SimpleNamespace(transcribe=fake_transcribe)
    silence = np.zeros(30 * 16000, dtype=np.float32)
    res = eng.transcribe_chunk(silence, 0.0, 30.0, language="fa")
    assert len(calls) == 1
    assert len(res.segments) == 2

    ev = threading.Event()
    ev.set()
    with pytest.raises(TranscriptionCancelledError):
        eng.transcribe_chunk(silence, 0.0, 30.0, language="fa", cancel_event=ev)


def test_engine_prioritizes_longest_gaps_and_filters_low_ratio_noise(monkeypatch):
    eng = WhisperASREngine(vad_filter=True, vad_threshold=0.15)
    # 5 gaps: four 8s gaps plus one 30s gap at the end -> 30s gap must be kept (max_gaps=4)
    segs = [
        {"start": 0.0, "end": 1.0},
        {"start": 9.0, "end": 10.0},
        {"start": 18.0, "end": 19.0},
        {"start": 27.0, "end": 28.0},
        {"start": 36.0, "end": 37.0},
        {"start": 67.0, "end": 68.0},
    ]
    sr = 16000
    audio = np.full(68 * sr, 0.02, dtype=np.float32)
    import faster_whisper.vad as fw_vad

    def fake_ts(gap_audio, opts):
        dur_samples = len(gap_audio)
        # Return 100% speech for the 30s gap and 8s gaps; verify ratio filtering separately below
        return [{"start": 0, "end": dur_samples}]

    monkeypatch.setattr(fw_vad, "get_speech_timestamps", fake_ts)
    gaps = eng._find_speech_gaps(
        audio=audio,
        segments=segs,
        chunk_start_seconds=0.0,
        chunk_end_seconds=68.0,
        vad_params={"threshold": 0.15, "min_silence_duration_ms": 500, "speech_pad_ms": 350},
    )
    assert len(gaps) == 4
    assert (37.0, 67.0) in gaps
    assert gaps == sorted(gaps, key=lambda g: g[0])

    # A 30s noisy break with only 5s (16.7%) false-positive VAD must be skipped
    monkeypatch.setattr(fw_vad, "get_speech_timestamps", lambda gap_audio, opts: [{"start": 0, "end": 5 * sr}])
    noise_gaps = eng._find_speech_gaps(
        audio=audio[: 32 * sr],
        segments=[{"start": 0.0, "end": 1.0}, {"start": 31.0, "end": 32.0}],
        chunk_start_seconds=0.0,
        chunk_end_seconds=32.0,
        vad_params={"threshold": 0.15, "min_silence_duration_ms": 500, "speech_pad_ms": 350},
    )
    assert noise_gaps == []
