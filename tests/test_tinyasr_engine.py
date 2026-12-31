"""Unit and real-binary integration tests for the offline TinyASR engine."""

from pathlib import Path
import threading
import wave

import numpy as np
import pytest
from docx import Document

from transcriber import tinyasr_engine
from transcriber.checkpoint import ChunkRecord, build_fingerprint
from transcriber.engine import TranscriptionCancelledError
from transcriber.pipeline import PipelineConfig, run_pipeline, validate_pipeline_config
from transcriber.tinyasr_engine import (
    TinyASREngine,
    _match_model_lang,
    _words_to_segments,
    default_tinyasr_model_for_language,
    discover_tinyasr_models,
    known_tinyasr_model_langs,
    tinyasr_bundle_status,
)


def _make_wav(path: Path, seconds: float, sr: int = 16000) -> None:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    sig = (0.25 * np.sin(2.0 * np.pi * 320.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())


def test_tinyasr_words_to_segments_joins_and_splits_tinypar_breaks():
    words = [
        {"text": "سلام", "start": 0.1, "end": 0.4, "join": False},
        {"text": "دنیا", "start": 0.45, "end": 0.8, "join": False},
        {"text": ".", "start": 0.8, "end": 0.82, "join": True},
        {"text": "\n\n", "start": 0.82, "end": 0.82, "join": True},
        {"text": "PCR", "start": 1.2, "end": 1.6, "join": False},
        {"text": "تست", "start": 1.65, "end": 1.9, "join": False},
    ]
    segs = _words_to_segments(words, chunk_start_seconds=10.0, chunk_end_seconds=15.0, include_word_timestamps=True)
    assert len(segs) == 2
    assert segs[0]["text"] == "سلام دنیا."
    assert segs[0]["start"] == 10.1
    assert segs[0]["end"] == 10.82
    assert segs[0]["words"][0]["word"] == "سلام"
    assert segs[0]["words"][0]["probability"] == 1.0
    assert segs[1]["text"] == "PCR تست"
    assert segs[1]["start"] == 11.2
    assert segs[1]["end"] == 11.9

    # Clamp zero-length, reversed word bounds, non-finite, and out-of-bounds timestamps
    clamped = _words_to_segments(
        [{"text": "ok", "start": 99.0, "end": 99.0, "join": False}],
        chunk_start_seconds=5.0,
        chunk_end_seconds=6.0,
    )
    assert clamped[0]["start"] == 6.0
    assert clamped[0]["end"] == 6.0

    reversed_and_nan = _words_to_segments(
        [
            {"text": "a", "start": 2.0, "end": 1.0, "join": False},
            {"text": "b", "start": float("nan"), "end": float("inf"), "join": False},
        ],
        chunk_start_seconds=10.0,
        chunk_end_seconds=20.0,
        include_word_timestamps=True,
    )
    assert reversed_and_nan[0]["end"] >= reversed_and_nan[0]["start"]
    for w in reversed_and_nan[0]["words"]:
        assert w["end"] >= w["start"]
    # Must pass strict checkpoint validation
    rec = ChunkRecord.from_dict({
        "chunk_index": 0,
        "start_sample": 0,
        "end_sample": 16000,
        "sample_rate": 16000,
        "elapsed_seconds": 0.1,
        "segments": reversed_and_nan,
    })
    assert len(rec.segments) == 1


def test_tinyasr_lang_matching_and_bundle_status():
    assert _match_model_lang("fa", ["en", "fa"]) == "fa"
    assert _match_model_lang("EN", ["en", "fa"]) == "en"
    assert _match_model_lang("uz", ["uz-Latn", "uz-Cyrl"]) == "uz-Latn"
    assert _match_model_lang("uz_cyrl", ["uz-Latn", "uz-Cyrl"]) == "uz-Cyrl"
    assert _match_model_lang("de", ["en", "fa"]) is None

    st = tinyasr_bundle_status("fa")
    assert st["binary_present"] is True
    assert st["model_present"] is True
    assert st["vad_present"] is True
    assert st["para_present"] is True
    assert st["lid_present"] is True
    installed = discover_tinyasr_models()
    assert "fa" in installed
    assert "en-fa" in installed
    assert default_tinyasr_model_for_language("fa") == "fa"
    assert default_tinyasr_model_for_language("fa-IR") == "fa"
    assert default_tinyasr_model_for_language("en") == "en-fa"
    assert default_tinyasr_model_for_language(None) == "en-fa"
    assert known_tinyasr_model_langs("fa") == ("fa",)
    assert known_tinyasr_model_langs("en-fa") == ("en", "fa")
    assert known_tinyasr_model_langs("custom.tzf") is None


def test_tinyasr_engine_missing_model_and_translate_validation(tmp_path: Path):
    missing_eng = TinyASREngine(model_name="does-not-exist", models_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="TinyASR model file not found"):
        missing_eng.load()

    cfg = PipelineConfig(
        inputs=[tmp_path / "a.wav"],
        output_dir=tmp_path / "out",
        engine_mode="tinyasr",
        task="translate",
    )
    with pytest.raises(ValueError, match="transcription only"):
        validate_pipeline_config(cfg)

    cfg_bad_beam = PipelineConfig(
        inputs=[tmp_path / "a.wav"],
        output_dir=tmp_path / "out",
        engine_mode="tinyasr",
        tinyasr_beam=0,
    )
    with pytest.raises(ValueError, match="tinyasr_beam"):
        validate_pipeline_config(cfg_bad_beam)

    # Unsupported language fails fast in validate_pipeline_config
    cfg_bad_lang = PipelineConfig(
        inputs=[tmp_path / "a.wav"],
        output_dir=tmp_path / "out",
        engine_mode="tinyasr",
        tinyasr_model="fa",
        language="de",
    )
    with pytest.raises(ValueError, match="not supported"):
        validate_pipeline_config(cfg_bad_lang)

    # Omitting tinyasr_model auto-selects 'en-fa' for language='en' (no crash)
    cfg_auto_en = PipelineConfig(
        inputs=[tmp_path / "a.wav"],
        output_dir=tmp_path / "out",
        engine_mode="tinyasr",
        language="en",
    )
    validate_pipeline_config(cfg_auto_en)


def test_tinyasr_real_binary_silence_empty_cancel_and_unsupported_lang(tmp_path: Path):
    eng = TinyASREngine(model_name="en-fa", beam_size=4)
    try:
        eng.load()
        assert "en" in eng.supported_languages
        assert "fa" in eng.supported_languages

        # Empty input
        empty_res = eng.transcribe_chunk(np.array([], dtype=np.float32), 0.0, 0.0, language="fa")
        assert empty_res.segments == []

        # Unsupported language fails cleanly with actionable message (and worker stays reusable)
        tone = np.zeros(16000, dtype=np.float32)
        with pytest.raises(ValueError, match="en, fa"):
            eng.transcribe_chunk(tone, 0.0, 1.0, language="de")

        # Pure silence returns empty segments quickly
        silence = np.zeros(16000 * 3, dtype=np.float32)
        res_sil = eng.transcribe_chunk(silence, 0.0, 3.0, language="fa")
        assert res_sil.segments == []
        assert res_sil.detected_language == "fa"

        # Auto language detection on pure silence returns gracefully with no crash
        res_auto = eng.transcribe_chunk(silence, 0.0, 3.0, language="auto")
        assert res_auto.segments == []

        # Pre-set cancel event raises immediately
        ev = threading.Event()
        ev.set()
        with pytest.raises(TranscriptionCancelledError):
            eng.transcribe_chunk(silence, 0.0, 3.0, language="fa", cancel_event=ev)
    finally:
        eng.close()


def test_tinyasr_pipeline_runs_without_api_key_and_writes_docx(tmp_path: Path, monkeypatch):
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    wav = tmp_path / "silence_test.wav"
    _make_wav(wav, seconds=2.0)
    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        inputs=[wav],
        output_dir=out_dir,
        output_mode="individual",
        engine_mode="tinyasr",
        tinyasr_model="en-fa",
        tinyasr_beam=4,
        language="fa",
        chunk_seconds=10.0,
    )
    res = run_pipeline(cfg)
    assert res.cancelled is False
    assert res.failed_files == []
    assert len(res.written_docx_files) == 1
    assert res.written_docx_files[0].is_file()
    doc = Document(str(res.written_docx_files[0]))
    full_txt = "\n".join(p.text for p in doc.paragraphs)
    assert "silence_test.wav" in full_txt or len(doc.tables) > 0


def test_tinyasr_checkpoint_fingerprint_tracks_para_and_lid(tmp_path: Path):
    src = tmp_path / "a.wav"
    base_kw = dict(
        source_path=src,
        file_size=100,
        mtime_ns=123,
        model_name="tinyasr:fa",
        language="fa",
        initial_prompt=None,
        chunk_seconds=60.0,
        engine_mode="tinyasr",
    )
    fp_default = build_fingerprint(**base_kw, tinyasr_use_para=True, tinyasr_use_lid=True)
    fp_no_para = build_fingerprint(**base_kw, tinyasr_use_para=False, tinyasr_use_lid=True)
    fp_no_lid = build_fingerprint(**base_kw, tinyasr_use_para=True, tinyasr_use_lid=False)
    assert fp_default != fp_no_para
    assert fp_default != fp_no_lid

    # Non-TinyASR fingerprints omit the new optional keys (backward-compatible)
    fp_local = build_fingerprint(**{**base_kw, "engine_mode": "local"})
    assert "tinyasr_use_para" not in fp_local
    assert "tinyasr_use_lid" not in fp_local


def test_tinyasr_pipeline_closes_worker_on_docx_write_error(tmp_path: Path, monkeypatch):
    wav = tmp_path / "close_guard.wav"
    _make_wav(wav, seconds=1.5)
    closed = []
    orig_close = TinyASREngine.close

    def tracked_close(self):
        closed.append(True)
        return orig_close(self)

    monkeypatch.setattr(TinyASREngine, "close", tracked_close)
    monkeypatch.setattr(
        "transcriber.pipeline.write_transcripts_docx",
        lambda *a, **kw: (_ for _ in ()).throw(PermissionError("locked docx")),
    )
    cfg = PipelineConfig(
        inputs=[wav],
        output_dir=tmp_path / "out",
        output_mode="individual",
        engine_mode="tinyasr",
        tinyasr_model="en-fa",
        language="fa",
        chunk_seconds=10.0,
    )
    with pytest.raises(PermissionError, match="locked docx"):
        run_pipeline(cfg)
    assert len(closed) >= 1


def test_tinyasr_auto_lid_finds_speech_after_60s_silence(tmp_path: Path):
    """Regression test: auto-LID must scan past initial >60s silence instead of dropping the chunk."""
    import subprocess
    import wave

    speech_wav = tmp_path / "en_tts.wav"
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{speech_wav}'); "
        "$s.Speak('Biotechnology and surface plasmon resonance are used in modern diagnostics.'); "
        "$s.Dispose()"
    )
    rc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True)
    if rc.returncode != 0 or not speech_wav.is_file():
        pytest.skip("Windows System.Speech TTS unavailable in this environment")

    from transcriber.media import iter_audio_chunks

    speech = next(iter_audio_chunks(speech_wav, chunk_seconds=30.0)).audio
    combined = np.concatenate([np.zeros(16000 * 65, dtype=np.float32), speech])

    eng = TinyASREngine(model_name="en-fa", beam_size=4, use_para=True, use_lid=True)
    try:
        res = eng.transcribe_chunk(combined, 0.0, len(combined) / 16000.0, language="auto")
        assert res.detected_language == "en"
        assert len(res.segments) >= 1
        assert res.segments[0]["start"] >= 64.0
        txt = " ".join(s["text"].lower() for s in res.segments)
        assert "biotechnology" in txt or "diagnostics" in txt
    finally:
        eng.close()
