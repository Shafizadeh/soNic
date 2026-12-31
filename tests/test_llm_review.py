"""Unit tests for contextual bilingual Persian/English LLM sentence verification & repair."""

import json
from pathlib import Path
import threading

from docx import Document
import pytest

from transcriber.llm_review import (
    LLMCancelledError,
    LLMConfig,
    parse_json_object,
    review_segments,
)
from transcriber.pipeline import review_checkpoint_to_docx


def test_parse_json_object_handles_fences_prose_and_rejects_nan():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! Here is JSON:\n{"results": []}\nDone.') == {"results": []}
    assert parse_json_object('Note {do not use}: ```json\n{"results": []}\n```') == {"results": []}
    assert parse_json_object('Note {braces} then {"ok": true} end') == {"ok": True}
    with pytest.raises(Exception):
        parse_json_object('{"bad": NaN}')
    with pytest.raises(Exception):
        parse_json_object("")


def test_retryable_error_status_boundaries_and_transcribe_routing():
    from transcriber.llm_review import is_retryable_error

    assert is_retryable_error(RuntimeError("503 Service Unavailable (request_id=req-400991)")) is True
    assert is_retryable_error(RuntimeError("429 Resource Exhausted tokens=4041")) is True
    assert is_retryable_error(RuntimeError("401 Invalid API key")) is False

    class FakeStatusErr(Exception):
        def __init__(self, code):
            super().__init__("api error")
            self.code = code

    assert is_retryable_error(FakeStatusErr(503)) is True
    assert is_retryable_error(FakeStatusErr(401)) is False

    stt_cfg = LLMConfig(provider="gemini", model="gemini-3.5-transcribe", thinking_level="high")
    assert stt_cfg.effective_review_model == "gemini-4-neon"
    override_cfg = LLMConfig(provider="gemini", model="gemini-3.5-transcribe", review_model="gemini-3.8-flash")
    assert override_cfg.effective_review_model == "gemini-3.8-flash"


def test_review_partial_checkpoint_saved_and_resume_skips_reviewed(tmp_path: Path):
    import wave
    import numpy as np
    from transcriber.engine import ChunkTranscriptionResult
    from transcriber.pipeline import PipelineConfig, run_pipeline

    wav = tmp_path / "x.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(32000, dtype=np.int16).tobytes())

    class TwoSegEngine:
        model_id = "fake"

        def load(self, log_fn=None):
            pass

        def transcribe_chunk(self, audio, chunk_start_seconds, chunk_end_seconds, **kw):
            return ChunkTranscriptionResult(
                segments=[
                    {"start": 0.0, "end": 0.5, "text": "لاترال فلون"},
                    {"start": 0.5, "end": 1.0, "text": "باستران دسپلیسمیت"},
                ],
                detected_language="fa",
                language_probability=1.0,
                elapsed_seconds=0.1,
            )

    out_dir = tmp_path / "out"
    cfg = PipelineConfig(
        inputs=[wav],
        output_dir=out_dir,
        engine_mode="hybrid",
        llm_config=LLMConfig(api_key="fake-secret-999", review_enabled=True, review_batch_size=1, concurrency=1),
        output_mode="individual",
    )

    calls = {"n": 0}

    def fail_second(_sys, prompt):
        calls["n"] += 1
        p = json.loads(prompt)
        if calls["n"] == 2:
            raise RuntimeError("401 Unauthorized simulated")
        return {
            "results": [
                {
                    "id": str(t["id"]),  # also verify string integer ID acceptance
                    "is_meaningful": False,
                    "corrected_text": "lateral flow",
                    "reason": "Fixed English term",
                }
                for t in p["targets"]
            ]
        }

    res1 = run_pipeline(cfg, engine=TwoSegEngine(), review_json_fn=fail_second)
    assert len(res1.failed_files) == 1
    cp_file = next((out_dir / ".checkpoints").glob("*.checkpoint.json"))
    cp_data = json.loads(cp_file.read_text(encoding="utf-8"))
    assert cp_data["chunks"][0]["segments"][0]["llm_reviewed"] is True
    assert cp_data["chunks"][0]["segments"][0]["text"] == "lateral flow"

    seen_ids = []

    def resume_ok(_sys, prompt):
        p = json.loads(prompt)
        seen_ids.extend(t["id"] for t in p["targets"])
        assert p["context_before"] == ["lateral flow"]
        return {
            "results": [
                {
                    "id": t["id"],
                    "is_meaningful": False,
                    "corrected_text": "strand displacement",
                    "reason": "Fixed English term",
                }
                for t in p["targets"]
            ]
        }

    res2 = run_pipeline(cfg, engine=TwoSegEngine(), review_json_fn=resume_ok)
    assert res2.failed_files == []
    assert seen_ids == [1], f"Should only review unreviewed sentence id=1, got {seen_ids}"


def test_review_parallel_aborts_siblings_on_fatal_error():
    segs = [{"start": float(i), "end": float(i + 1), "text": f"sentence {i}"} for i in range(6)]
    calls = {"n": 0}
    lock = threading.Lock()

    def boom_first(_sys, _prompt):
        with lock:
            calls["n"] += 1
        raise RuntimeError("401 Unauthorized")

    cfg = LLMConfig(review_batch_size=1, concurrency=2)
    with pytest.raises(RuntimeError, match="401"):
        review_segments(segs, cfg, generate_json_fn=boom_first)
    # With abort signal set on first failure, not all 6 single-sentence batches should execute
    assert calls["n"] < 6


def test_review_call_gemini_text_schema_and_timeout():
    from types import SimpleNamespace
    from transcriber.llm_review import call_gemini_text

    captured = {}

    class FakeInteractions:
        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(output_text='{"results": []}')

    out = call_gemini_text(
        client=SimpleNamespace(interactions=FakeInteractions()),
        model="gemini-4-neon",
        thinking_level="high",
        system_instruction="sys",
        prompt_text="prompt",
        timeout_seconds=30.0,
    )
    assert out == '{"results": []}'
    assert captured["kwargs"]["timeout"] == 30.0
    assert captured["kwargs"]["response_format"]["mime_type"] == "application/json"


def test_review_segments_bilingual_repair_context_and_guards():
    segs = [
        {"start": 0.0, "end": 3.0, "text": "سیستم دفاعی به صورت تارگت آنتی‌ژن را دیتکت می‌کند."},
        {"start": 3.0, "end": 6.0, "text": "توی آیویدی ها از سیستم های لاترال فلون استفاده میکنند."},
        {"start": 6.0, "end": 9.0, "text": "این جمله کاملاً سالم و معنی‌دار است."},
        {"start": 9.0, "end": 12.0, "text": "خروجی نباید خالی شود."},
        {"start": 12.0, "end": 15.0, "text": "کوتاه"},
    ]
    seen_batches = []

    def fake_llm(sys_inst: str, user_prompt: str):
        assert "Persian" in sys_inst and "English" in sys_inst
        payload = json.loads(user_prompt)
        seen_batches.append(payload)
        # First call intentionally omits id=2 to verify targeted retry recovers every sentence
        ids = [t["id"] for t in payload["targets"]]
        results = []
        if len(seen_batches) == 1 and 2 in ids:
            ids_to_emit = [i for i in ids if i != 2]
        else:
            ids_to_emit = ids
        for tid in ids_to_emit:
            orig = next(t["text"] for t in payload["targets"] if t["id"] == tid)
            if tid == 1:
                results.append({
                    "id": tid,
                    "is_meaningful": False,
                    "corrected_text": "توی IVDها از سیستم‌های lateral flow استفاده می‌کنند.",
                    "reason": "Restored code-switched English terms IVD and lateral flow",
                })
            elif tid == 3:
                # Invalid empty wipeout must be rejected by guard
                results.append({"id": tid, "is_meaningful": False, "corrected_text": "   ", "reason": "bad"})
            elif tid == 4:
                # Runaway hallucinated expansion must be rejected by guard
                results.append({"id": tid, "is_meaningful": False, "corrected_text": "توضیح " * 40, "reason": "bad"})
            else:
                results.append({"id": tid, "is_meaningful": True, "corrected_text": orig, "reason": ""})
        return {"results": results}

    cfg = LLMConfig(review_batch_size=3, review_context_before=1, review_context_after=1, concurrency=1)
    revs = []
    reviewed, stats = review_segments(
        segs,
        cfg,
        language="fa",
        topic_hint="Advanced Instrumental Methods in Biotechnology",
        generate_json_fn=fake_llm,
        on_revision=revs.append,
    )

    assert len(seen_batches) >= 3  # batch 0 + retry for missing id=2 + batch 1
    # Context window passed to batch 1 includes preceding sentence from batch 0
    assert any(b["context_before"] for b in seen_batches)
    assert reviewed[1]["text"] == "توی IVDها از سیستم‌های lateral flow استفاده می‌کنند."
    assert reviewed[1]["original_text"] == segs[1]["text"]
    assert reviewed[1]["llm_changed"] is True
    assert reviewed[2]["llm_reviewed"] is True  # recovered by missing-ID retry
    # Guards kept original for id=3 (empty) and id=4 (runaway blowup)
    assert reviewed[3]["text"] == segs[3]["text"]
    assert reviewed[3]["llm_reviewed"] is False
    assert reviewed[4]["text"] == segs[4]["text"]
    assert reviewed[4]["llm_reviewed"] is False
    assert stats.changed_sentences == 1
    assert stats.flagged_non_meaningful == 1
    assert stats.fallback_unchanged == 2
    assert len(revs) == 1
    assert len(stats.warnings) >= 2


def test_review_segments_empty_and_cancel():
    cfg = LLMConfig()
    out, stats = review_segments([], cfg, generate_json_fn=lambda *_: (_ for _ in ()).throw(AssertionError("Should not call")))
    assert out == []
    assert stats.total_sentences == 0

    ev = threading.Event()
    ev.set()
    with pytest.raises(LLMCancelledError):
        review_segments([{"start": 0.0, "end": 1.0, "text": "سلام"}], cfg, cancel_event=ev, generate_json_fn=lambda *_: {"results": []})


def test_review_checkpoint_to_docx(tmp_path: Path):
    cp_path = tmp_path / "2__sample.checkpoint.json"
    cp_payload = {
        "version": 1,
        "fingerprint": {
            "file_name": "2.aac",
            "file_path": "D:/2.aac",
            "file_size": 1000,
            "start_seconds": 600.0,
            "model_name": "deepdml/faster-whisper-large-v3-turbo-ct2",
            "language": "fa",
        },
        "detected_language": "fa",
        "actual_duration_seconds": 60.0,
        "chunks": [
            {
                "chunk_index": 0,
                "start_sample": 0,
                "end_sample": 960000,
                "sample_rate": 16000,
                "elapsed_seconds": 27.1,
                "segments": [
                    {"start": 0.0, "end": 4.0, "text": "توی آیویدی ها از لاترال فلون استفاده میکنند."},
                    {"start": 4.0, "end": 8.0, "text": "برای breast cancer از آنتی بادی استفاده میشه."},
                ],
            }
        ],
    }
    cp_path.write_text(json.dumps(cp_payload, ensure_ascii=False), encoding="utf-8")

    def fake_review(_sys: str, user_prompt: str):
        p = json.loads(user_prompt)
        return {
            "results": [
                {
                    "id": t["id"],
                    "is_meaningful": False if t["id"] == 0 else True,
                    "corrected_text": (
                        "توی IVDها از lateral flow استفاده می‌کنند." if t["id"] == 0 else t["text"]
                    ),
                    "reason": "Fixed IVD & lateral flow" if t["id"] == 0 else "",
                }
                for t in p["targets"]
            ]
        }

    out_docx = tmp_path / "2_reviewed.docx"
    out_cp = tmp_path / "2_reviewed.checkpoint.json"
    written, stats = review_checkpoint_to_docx(
        cp_path,
        out_docx,
        LLMConfig(model="gemini-4-neon", thinking_level="high"),
        save_reviewed_checkpoint=out_cp,
        review_json_fn=fake_review,
    )
    assert written == out_docx and out_docx.exists()
    assert out_cp.exists()
    assert stats.changed_sentences == 1
    doc = Document(str(out_docx))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "IVD" in full_text and "lateral flow" in full_text and "breast cancer" in full_text
