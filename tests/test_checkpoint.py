"""Unit tests for atomic checkpointing and resume integrity."""

import json
from pathlib import Path

from transcriber.checkpoint import (
    CHECKPOINT_VERSION,
    ChunkRecord,
    TranscriptCheckpoint,
    build_fingerprint,
    checkpoint_path_for,
)


def _sample_fp(src: Path, **overrides):
    kwargs = dict(
        source_path=src,
        file_size=1024,
        mtime_ns=123456789,
        model_name="deepdml/faster-whisper-large-v3-turbo-ct2",
        language="fa",
        initial_prompt="HPLC, PCR",
        chunk_seconds=300.0,
        start_seconds=0.0,
        max_seconds=None,
    )
    kwargs.update(overrides)
    return build_fingerprint(**kwargs)


def test_checkpoint_roundtrip_and_unicode_path(tmp_path: Path):
    src = tmp_path / "جلسه اول زیست‌فناوری.aac"
    cp_dir = tmp_path / ".checkpoints"
    cp_path = checkpoint_path_for(src, cp_dir)
    fp = _sample_fp(src)

    cp = TranscriptCheckpoint(fingerprint=fp, duration_seconds=120.0, detected_language="fa")
    cp.chunks.append(
        ChunkRecord(
            chunk_index=0,
            start_sample=0,
            end_sample=160000,
            sample_rate=16000,
            detected_language="fa",
            language_probability=0.99,
            elapsed_seconds=5.2,
            segments=[{"start": 0.5, "end": 4.2, "text": "سلام به جلسه اول HPLC."}],
        )
    )
    cp.save(cp_path)

    assert cp_path.exists()
    loaded = TranscriptCheckpoint.load_if_valid(cp_path, fp)
    assert loaded is not None
    assert loaded.next_chunk_index == 1
    assert loaded.last_end_sample == 160000
    assert loaded.all_segments()[0]["text"] == "سلام به جلسه اول HPLC."
    assert loaded.completed is False


def test_checkpoint_path_collision_resistance(tmp_path: Path):
    p1 = tmp_path / "a" / "1.aac"
    p2 = tmp_path / "b" / "1.aac"
    cp_dir = tmp_path / ".cp"
    assert checkpoint_path_for(p1, cp_dir) != checkpoint_path_for(p2, cp_dir)


def test_fingerprint_mismatch_invalidates(tmp_path: Path):
    src = tmp_path / "lecture.aac"
    cp_path = checkpoint_path_for(src, tmp_path / ".cp")
    fp1 = _sample_fp(src, initial_prompt="PCR")
    fp2 = _sample_fp(src, initial_prompt="NGS")
    cp = TranscriptCheckpoint(fingerprint=fp1)
    cp.save(cp_path)

    assert TranscriptCheckpoint.load_if_valid(cp_path, fp2) is None
    assert TranscriptCheckpoint.load_if_valid(cp_path, _sample_fp(src, model_name="small")) is None
    assert TranscriptCheckpoint.load_if_valid(cp_path, _sample_fp(src, max_seconds=60.0)) is None
    assert TranscriptCheckpoint.load_if_valid(cp_path, _sample_fp(src, beam_size=5)) is None
    assert TranscriptCheckpoint.load_if_valid(cp_path, _sample_fp(src, vad_filter=False)) is None
    assert TranscriptCheckpoint.load_if_valid(cp_path, _sample_fp(src, vad_threshold=0.5)) is None
    assert TranscriptCheckpoint.load_if_valid(cp_path, _sample_fp(src, word_timestamps=True)) is None
    assert TranscriptCheckpoint.load_if_valid(cp_path, _sample_fp(src, search_window_seconds=10.0)) is None


def test_corrupt_segment_entries_are_truncated(tmp_path: Path):
    src = tmp_path / "lecture.aac"
    cp_path = checkpoint_path_for(src, tmp_path / ".cp")
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    fp = _sample_fp(src)
    payload = {
        "version": CHECKPOINT_VERSION,
        "fingerprint": fp,
        "completed": True,
        "warnings": "not-a-list",
        "chunks": [
            {"chunk_index": 0, "start_sample": 0, "end_sample": 16000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": 0, "end": 1, "text": "ok"}]},
            {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": ["not-a-dict", {"broken": True}]},
        ],
    }
    cp_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = TranscriptCheckpoint.load_if_valid(cp_path, fp)
    assert loaded is not None
    assert len(loaded.chunks) == 1
    assert loaded.completed is False
    assert loaded.warnings == []


def test_corrupt_json_and_non_contiguous_chunk_recovery(tmp_path: Path):
    src = tmp_path / "lecture.aac"
    cp_path = checkpoint_path_for(src, tmp_path / ".cp")
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    fp = _sample_fp(src)

    # Corrupt JSON
    cp_path.write_text("{broken json", encoding="utf-8")
    assert TranscriptCheckpoint.load_if_valid(cp_path, fp) is None

    # Non-contiguous chunks -> keeps chunk 0, truncates chunk 1, clears completed
    bad_payload = {
        "version": CHECKPOINT_VERSION,
        "fingerprint": fp,
        "completed": True,
        "chunks": [
            {"chunk_index": 0, "start_sample": 0, "end_sample": 16000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": 0, "end": 1, "text": "ok"}]},
            {"chunk_index": 1, "start_sample": 99999, "end_sample": 120000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": []},
        ],
    }
    cp_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    loaded = TranscriptCheckpoint.load_if_valid(cp_path, fp)
    assert loaded is not None
    assert len(loaded.chunks) == 1
    assert loaded.last_end_sample == 16000
    assert loaded.completed is False


def test_non_finite_and_invalid_bounds_in_chunk_record(tmp_path: Path):
    src = tmp_path / "lecture.aac"
    cp_path = checkpoint_path_for(src, tmp_path / ".cp")
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    fp = _sample_fp(src)

    base_good = {
        "chunk_index": 0,
        "start_sample": 0,
        "end_sample": 16000,
        "sample_rate": 16000,
        "elapsed_seconds": 1.0,
        "segments": [{"start": 0.0, "end": 1.0, "text": "ok"}],
    }
    bad_chunks = [
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": float("nan"), "end": 2.0, "text": "x"}]},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": 1.0, "end": float("inf"), "text": "x"}]},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": 3.0, "end": 2.0, "text": "reversed"}]},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": -0.5, "end": 1.0, "text": "neg"}]},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": True, "end": 2.0, "text": "bool"}]},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": float("nan"), "segments": []},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": float("inf"), "segments": []},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": -1.0, "segments": []},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "language_probability": float("nan"), "segments": []},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 0, "elapsed_seconds": 1.0, "segments": []},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": 1.0, "end": 2.0, "text": "x", "avg_logprob": float("nan")}]},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": 1.0, "end": 2.0, "text": "x", "no_speech_prob": float("inf")}]},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": 1.0, "end": 2.0, "text": "x", "words": [{"word": "x", "start": float("nan"), "end": 2.0, "probability": 0.9}]}]},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": "NaN", "end": 2.0, "text": "x"}]},
        {"chunk_index": True, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": []},
        {"chunk_index": 1, "start_sample": 16000, "end_sample": 32000, "sample_rate": 16000, "elapsed_seconds": 1.0, "segments": [{"start": 1.0, "end": 2.0, "text": True}]},
    ]
    for bad in bad_chunks:
        payload = {
            "version": CHECKPOINT_VERSION,
            "fingerprint": fp,
            "completed": True,
            "chunks": [base_good, bad],
        }
        # allow_nan=True mirrors Python's json.dump/load default behavior
        cp_path.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
        loaded = TranscriptCheckpoint.load_if_valid(cp_path, fp)
        assert loaded is not None
        assert len(loaded.chunks) == 1, f"Expected bad chunk to be rejected: {bad!r}"
        assert loaded.completed is False

    # Corrupt top-level optional durations and sample_rate are sanitized safely without crashing
    for extra in [
        {"duration_seconds": float("nan")},
        {"duration_seconds": float("inf")},
        {"actual_duration_seconds": float("nan")},
        {"duration_seconds": "bad"},
        {"duration_seconds": True},
        {"sample_rate": 0},
    ]:
        payload = {
            "version": CHECKPOINT_VERSION,
            "fingerprint": fp,
            "completed": True,
            "chunks": [base_good],
            **extra,
        }
        cp_path.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
        loaded = TranscriptCheckpoint.load_if_valid(cp_path, fp)
        assert loaded is not None
        assert loaded.duration_seconds is None
        assert loaded.actual_duration_seconds is None
        assert loaded.sample_rate == 16000

    # atomic_write_json refuses to persist NaN/Infinity
    import pytest
    from transcriber.checkpoint import atomic_write_json

    with pytest.raises(ValueError):
        atomic_write_json(tmp_path / "nan.json", {"bad": float("nan")})
