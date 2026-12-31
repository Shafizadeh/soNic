"""End-to-end pipeline tests using a deterministic fake ASR engine."""

from pathlib import Path
import subprocess
import threading
import wave

import numpy as np
from docx import Document

from transcriber.docx_writer import DocxOptions
from transcriber.engine import ChunkTranscriptionResult, TranscriptionCancelledError
from transcriber.pipeline import (
    PipelineConfig,
    _safe_combined_filename,
    _safe_docx_stem,
    run_pipeline,
    validate_pipeline_config,
)
import pytest


def _make_wav(path: Path, seconds: float, sr: int = 16000) -> None:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    sig = (0.3 * np.sin(2.0 * np.pi * 300.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())


class FakeEngine:
    """Fast deterministic substitute for WhisperASREngine to verify pipeline semantics."""

    def __init__(self, fail_on_call: int | None = None, cancel_after_call: int | None = None, cancel_event: threading.Event | None = None):
        self.model_id = "fake-whisper"
        self.calls: list[tuple[float, float]] = []
        self.fail_on_call = fail_on_call
        self.cancel_after_call = cancel_after_call
        self.cancel_event = cancel_event

    def load(self, log_fn=None) -> None:
        return None

    def transcribe_chunk(self, audio, chunk_start_seconds, chunk_end_seconds, language="fa", initial_prompt=None, cancel_event=None, on_segment=None):
        call_num = len(self.calls) + 1
        if self.fail_on_call is not None and call_num == self.fail_on_call:
            raise RuntimeError("Simulated mid-file crash")
        self.calls.append((chunk_start_seconds, chunk_end_seconds))
        seg = {
            "start": round(chunk_start_seconds + 0.2, 3),
            "end": round(min(chunk_end_seconds, chunk_start_seconds + 1.5), 3),
            "text": f"بخش {int(round(chunk_start_seconds))}s با روش HPLC",
            "avg_logprob": -0.2,
            "no_speech_prob": 0.01,
        }
        if on_segment:
            on_segment(seg)
        if self.cancel_after_call is not None and call_num == self.cancel_after_call and self.cancel_event is not None:
            self.cancel_event.set()
            raise TranscriptionCancelledError("cancelled")
        return ChunkTranscriptionResult(
            segments=[seg],
            detected_language=language or "fa",
            language_probability=0.99,
            elapsed_seconds=0.1,
        )


def test_pipeline_resume_after_midfile_crash(tmp_path: Path):
    src = tmp_path / "1.wav"
    _make_wav(src, seconds=9.0)
    out_dir = tmp_path / "out"

    cfg = PipelineConfig(
        inputs=[src],
        output_dir=out_dir,
        output_mode="both",
        chunk_seconds=3.0,
        search_window_seconds=0.5,
        language="fa",
        resume=True,
        docx_options=DocxOptions(layout="segments"),
    )

    # First run crashes on chunk 2 -> chunk 0 saved in checkpoint
    eng1 = FakeEngine(fail_on_call=2)
    res1 = run_pipeline(cfg, engine=eng1)
    assert len(res1.failed_files) == 1
    assert len(eng1.calls) == 1

    # Second run resumes from chunk 1 (never re-runs chunk 0!)
    eng2 = FakeEngine()
    res2 = run_pipeline(cfg, engine=eng2)
    assert len(res2.failed_files) == 0
    assert res2.cancelled is False
    assert eng2.calls[0][0] > 0.0
    assert len(res2.written_docx_files) == 2  # individual + combined

    doc = Document(str(out_dir / "1.docx"))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "بخش 0s" in full_text
    assert "HPLC" in full_text

    # Re-running with resume=True skips inference completely because checkpoint is completed
    eng3 = FakeEngine()
    res3 = run_pipeline(cfg, engine=eng3)
    assert eng3.calls == []
    assert len(res3.written_docx_files) == 2


def test_pipeline_cancel_saves_checkpoint(tmp_path: Path):
    src = tmp_path / "long.wav"
    _make_wav(src, seconds=9.0)
    ev = threading.Event()
    eng = FakeEngine(cancel_after_call=1, cancel_event=ev)
    cfg = PipelineConfig(
        inputs=[src],
        output_dir=tmp_path / "out",
        output_mode="combined",
        chunk_seconds=3.0,
        search_window_seconds=0.5,
    )
    res = run_pipeline(cfg, engine=eng, cancel_event=ev)
    assert res.cancelled is True
    assert res.written_docx_files == []


def test_pipeline_partial_batch_failure_isolation(tmp_path: Path):
    good = tmp_path / "1.wav"
    _make_wav(good, seconds=2.0)

    empty = tmp_path / "2.aac"
    empty.write_bytes(b"")

    no_audio = tmp_path / "3.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=160x120:r=5:d=1",
            "-c:v", "libx264", "-preset", "ultrafast",
            str(no_audio),
        ],
        check=True,
    )

    out_dir = tmp_path / "batch_out"
    cfg = PipelineConfig(
        inputs=[tmp_path],
        output_dir=out_dir,
        output_mode="combined",
        combined_filename="all.docx",
        chunk_seconds=5.0,
    )
    res = run_pipeline(cfg, engine=FakeEngine())
    assert len(res.failed_files) == 2
    assert len(res.written_docx_files) == 1
    assert (out_dir / "all.docx").exists()

    doc = Document(str(out_dir / "all.docx"))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "بخش 0s" in text
    assert "خطا در پردازش این فایل" in text


def test_pipeline_filename_sanitization_and_collision_guard(tmp_path: Path):
    assert _safe_docx_stem("CON.aac") == "CON_file"
    assert _safe_docx_stem("NUL.mp4") == "NUL_file"
    assert _safe_docx_stem("COM1.mkv") == "COM1_file"
    assert _safe_combined_filename("bad:name/here*.docx") == "here.docx"
    assert _safe_combined_filename("bad:file*name.docx") == "bad_file_name.docx"
    assert _safe_combined_filename("CON") == "CON_file.docx"
    assert _safe_combined_filename("   ") == "combined_transcript.docx"

    # Input literally named combined_transcript.wav must not be overwritten by combined_transcript.docx
    src = tmp_path / "combined_transcript.wav"
    _make_wav(src, seconds=2.0)
    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        inputs=[src],
        output_dir=out_dir,
        output_mode="both",
        combined_filename="combined_transcript.docx",
        chunk_seconds=5.0,
    )
    res = run_pipeline(cfg, engine=FakeEngine())
    assert len(res.written_docx_files) == 2
    assert res.written_docx_files[0].name == "combined_transcript_2.docx"
    assert res.written_docx_files[1].name == "combined_transcript.docx"
    assert all(p.exists() for p in res.written_docx_files)


def test_pipeline_validation_and_start_past_eof(tmp_path: Path):
    src = tmp_path / "short.wav"
    _make_wav(src, seconds=2.0)

    for bad_kwargs in [
        dict(chunk_seconds=0.5),
        dict(chunk_seconds=float("inf")),
        dict(beam_size=0),
        dict(cpu_threads=0),
        dict(max_seconds=-1.0),
        dict(vad_threshold=-0.1),
        dict(vad_threshold=1.5),
        dict(vad_threshold=float("nan")),
        dict(docx_options=DocxOptions(body_size_pt=2.0)),
    ]:
        cfg = PipelineConfig(inputs=[src], output_dir=tmp_path / "o", **bad_kwargs)
        with pytest.raises(ValueError):
            validate_pipeline_config(cfg)

    # start_seconds past end of file records a clean error and does not emit empty success
    cfg_eof = PipelineConfig(
        inputs=[src],
        output_dir=tmp_path / "eof_out",
        output_mode="combined",
        start_seconds=60.0,
    )
    res = run_pipeline(cfg_eof, engine=FakeEngine())
    assert len(res.failed_files) == 1
    assert "زمان شروع" in res.failed_files[0][1]

    # Valid slice populates slice_label
    cfg_slice = PipelineConfig(
        inputs=[src],
        output_dir=tmp_path / "slice_out",
        output_mode="individual",
        start_seconds=0.5,
        max_seconds=1.0,
    )
    res_slice = run_pipeline(cfg_slice, engine=FakeEngine())
    assert res_slice.transcripts[0].slice_label is not None
    assert "00:00" in res_slice.transcripts[0].slice_label
