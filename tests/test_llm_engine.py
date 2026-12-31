"""Unit and integration tests for LLM transcription engine (Gemini 4 Neon / OpenAI-compat)."""

from pathlib import Path
from types import SimpleNamespace
import threading
import wave

import numpy as np
import pytest

from transcriber.llm_engine import LLMASREngine, _call_gemini_audio, parse_transcription_segments
from transcriber.llm_review import LLMConfig, LLMConfigError, LLMError, call_with_retry, redact_secret
from transcriber.pipeline import PipelineConfig, run_pipeline


def _make_wav(path: Path, seconds: float = 8.0, sr: int = 16000) -> None:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    sig = (0.3 * np.sin(2.0 * np.pi * 300.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())


def test_llm_config_rejects_minimal_thinking_and_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(LLMConfigError, match="minimal"):
        LLMConfig(model="gemini-4-neon", thinking_level="minimal").validate(require_api_key=False)

    with pytest.raises(LLMConfigError, match="API key"):
        LLMConfig(model="gemini-4-neon", thinking_level="high").validate(require_api_key=True)

    # Valid thinking levels accepted
    for lvl in ("low", "medium", "high", "xhigh"):
        LLMConfig(model="gemini-4-neon", thinking_level=lvl).validate(require_api_key=False)


def test_secret_redaction():
    raw = "Error using key AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz1234 and sk-1234567890abcdef123456"
    red = redact_secret(raw, "my-secret-token")
    assert "AIzaSy" not in red
    assert "sk-1234567890" not in red
    assert "my-secret-token" not in redact_secret("bad token my-secret-token", "my-secret-token")


def test_call_gemini_audio_inline_and_files_api_cleanup(tmp_path: Path, caplog):
    mp3 = tmp_path / "chunk.mp3"
    mp3.write_bytes(b"FAKEAUDIO" * 10)

    captured = {}

    class FakeInteractions:
        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(output_text='{"detected_language":"fa","segments":[{"start":0,"end":2,"text":"سلام"}]}')

    fake_client = SimpleNamespace(interactions=FakeInteractions())
    out = _call_gemini_audio(
        client=fake_client,
        audio_path=mp3,
        model="gemini-4-neon",
        thinking_level="high",
        system_instruction="sys",
        prompt_text="prompt",
        inline_max_bytes=1024 * 1024,
    )
    assert "سلام" in out
    assert captured["kwargs"]["model"] == "gemini-4-neon"
    assert captured["kwargs"]["generation_config"]["thinking_level"] == "high"
    assert "temperature" not in captured["kwargs"]["generation_config"]
    assert captured["kwargs"]["input"][0]["type"] == "audio"
    assert captured["kwargs"]["input"][0]["mime_type"] == "audio/mp3"
    assert "data" in captured["kwargs"]["input"][0]

    # Large file path uses Files API upload AND deletes remote file even on exception
    deleted = []

    class FakeFiles:
        def upload(self, file):
            return SimpleNamespace(uri="https://generativelanguage.googleapis.com/v1/files/abc", name="files/abc", mime_type="audio/mp3")

        def delete(self, name):
            deleted.append(name)

    class FailingInteractions:
        def create(self, **kwargs):
            assert kwargs["input"][0]["uri"] == "https://generativelanguage.googleapis.com/v1/files/abc"
            raise RuntimeError("boom")

    fake_client2 = SimpleNamespace(interactions=FailingInteractions(), files=FakeFiles())
    with pytest.raises(RuntimeError, match="boom"):
        _call_gemini_audio(
            client=fake_client2,
            audio_path=mp3,
            model="gemini-4-neon",
            thinking_level="high",
            system_instruction="sys",
            prompt_text="prompt",
            inline_max_bytes=5,  # force Files API upload
        )
    assert deleted == ["files/abc"]

    # Cleanup failure warning must redact secrets
    class DeleteFailFiles(FakeFiles):
        def delete(self, name):
            raise RuntimeError("delete failed with custom-secret-9999 and AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz1234")

    fake_client3 = SimpleNamespace(interactions=FailingInteractions(), files=DeleteFailFiles())
    with caplog.at_level("WARNING", logger="transcriber.llm_engine"):
        with pytest.raises(RuntimeError, match="boom"):
            _call_gemini_audio(
                client=fake_client3,
                audio_path=mp3,
                model="gemini-4-neon",
                thinking_level="high",
                system_instruction="sys",
                prompt_text="prompt",
                inline_max_bytes=5,
                secret="custom-secret-9999",
            )
    warn_text = " ".join(r.getMessage() for r in caplog.records)
    assert "files/abc" in warn_text
    assert "custom-secret-9999" not in warn_text
    assert "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz1234" not in warn_text
    assert "[REDACTED]" in warn_text


def test_parse_transcription_segments_clamping_and_plain_fallback():
    parsed = {
        "detected_language": "fa",
        "segments": [
            {"start": -2.0, "end": 50.0, "text": "در روش HPLC از ستون C18 استفاده می‌شود."},
            {"start": 5.0, "end": float("nan"), "text": "   "},
            {"start": 6.0, "end": 4.0, "text": "ادامه بحث"},
        ],
    }
    segs, lang = parse_transcription_segments(parsed, chunk_start_seconds=100.0, chunk_end_seconds=120.0)
    assert lang == "fa"
    assert len(segs) == 2
    assert segs[0]["start"] == 100.0
    assert segs[0]["end"] == 120.0
    assert segs[1]["start"] == 106.0
    assert segs[1]["end"] == 106.05

    segs_plain, _ = parse_transcription_segments(
        {"text": "جمله اول. جمله دوم."},
        chunk_start_seconds=0.0,
        chunk_end_seconds=10.0,
    )
    assert len(segs_plain) == 2
    assert segs_plain[-1]["end"] == 10.0


def test_retry_logic_retries_transient_and_fails_fast_on_auth():
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("429 Resource Exhausted rate limit")
        return "ok"

    assert call_with_retry(flaky, max_retries=3, cancel_event=threading.Event()) == "ok"
    assert attempts["n"] == 3

    auth_attempts = {"n": 0}

    def bad_key():
        auth_attempts["n"] += 1
        raise RuntimeError("401 Invalid API key AIzaSySecretKey123456789012345")

    with pytest.raises(LLMError) as excinfo:
        call_with_retry(bad_key, max_retries=3)
    assert auth_attempts["n"] == 1
    assert "AIzaSySecretKey" not in str(excinfo.value)


def test_pipeline_gemini_parallel_rust_chunks_contiguous_commit(tmp_path: Path):
    src = tmp_path / "lecture.wav"
    _make_wav(src, seconds=9.0)
    out_dir = tmp_path / "out"

    llm_cfg = LLMConfig(
        provider="gemini",
        model="gemini-4-neon",
        thinking_level="high",
        api_key="dummy-key-test",
        concurrency=3,
        review_enabled=True,
    )

    def fake_transcribe(audio_path: Path, sys_inst: str, user_prompt: str):
        # Verify Rust encoded real compressed MP3 chunk
        assert audio_path.suffix == ".mp3" and audio_path.stat().st_size > 0
        return {
            "detected_language": "fa",
            "segments": [{"start": 0.1, "end": 1.5, "text": f"بخش از {audio_path.stem} با باستران دسپلیسمیت"}],
        }

    def fake_review(sys_inst: str, user_prompt: str):
        import json
        payload = json.loads(user_prompt)
        results = []
        for t in payload["targets"]:
            txt = t["text"].replace("باستران دسپلیسمیت", "strand displacement")
            results.append({
                "id": t["id"],
                "is_meaningful": False,
                "corrected_text": txt,
                "reason": "Restored English biotech term",
            })
        return {"results": results}

    eng = LLMASREngine(llm_cfg, transcribe_json_fn=fake_transcribe)
    cfg = PipelineConfig(
        inputs=[src],
        output_dir=out_dir,
        output_mode="individual",
        engine_mode="gemini",
        llm_config=llm_cfg,
        chunk_seconds=3.0,
        search_window_seconds=0.5,
    )
    revisions = []
    stages = []
    seg_starts = []
    def _on_prog(ev):
        stages.append(ev.stage)
        if ev.stage == "revision":
            revisions.append(ev.revision)
        elif ev.stage == "segment":
            seg_starts.append(ev.segment_start)

    res = run_pipeline(
        cfg,
        engine=eng,
        review_json_fn=fake_review,
        on_progress=_on_prog,
    )
    assert "preparing_audio" in stages, "Injected LLMASREngine must use Rust parallel chunk-encode path"
    assert seg_starts == sorted(seg_starts), f"Live preview segments emitted out of order: {seg_starts}"
    assert res.cancelled is False
    assert res.failed_files == []
    assert len(res.written_docx_files) == 1
    assert res.review_stats is not None
    assert res.review_stats.changed_sentences >= 2
    assert len(revisions) == res.review_stats.changed_sentences
    assert all("strand displacement" in r["corrected"] for r in revisions)
    # API key must never appear in checkpoint JSON
    cp_files = list((out_dir / ".checkpoints").glob("*.checkpoint.json"))
    assert len(cp_files) == 1
    assert "dummy-key-test" not in cp_files[0].read_text(encoding="utf-8")


def test_gemini_interactions_schema_timeout_and_files_polling(tmp_path: Path):
    mp3 = tmp_path / "chunk.mp3"
    mp3.write_bytes(b"AUDIO" * 10)
    captured = {}
    poll_calls = {"n": 0}
    deleted = []

    class FakeFiles:
        def upload(self, file):
            return SimpleNamespace(uri="https://example/files/p1", name="files/p1", mime_type="audio/mp3", state="PROCESSING")

        def get(self, name):
            poll_calls["n"] += 1
            assert name == "files/p1"
            return SimpleNamespace(uri="https://example/files/p1", name="files/p1", mime_type="audio/mp3", state="ACTIVE")

        def delete(self, name):
            deleted.append(name)

    class FakeInteractions:
        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(output_text='{"detected_language":"fa","segments":[{"start":0,"end":1,"text":"ok"}]}')

    client = SimpleNamespace(interactions=FakeInteractions(), files=FakeFiles())
    out = _call_gemini_audio(
        client=client,
        audio_path=mp3,
        model="gemini-4-neon",
        thinking_level="high",
        system_instruction="sys",
        prompt_text="prompt",
        inline_max_bytes=5,
        timeout_seconds=45.0,
        cancel_event=threading.Event(),
    )
    assert "ok" in out
    assert poll_calls["n"] == 1
    assert deleted == ["files/p1"]
    assert captured["kwargs"]["timeout"] == 45.0
    assert captured["kwargs"]["response_format"]["mime_type"] == "application/json"
    assert "schema" in captured["kwargs"]["response_format"]


def test_plain_text_splitter_preserves_abbreviations():
    from transcriber.llm_engine import _split_plain_text_into_segments

    segs = _split_plain_text_into_segments(
        "In Dr. Smith lab, e.g. at 3.5 mM, we tested AgNPs. Then we stopped.",
        0.0,
        10.0,
    )
    assert len(segs) == 2
    assert "Dr. Smith" in segs[0]["text"]
    assert "e.g. at 3.5 mM" in segs[0]["text"]
    assert segs[1]["text"] == "Then we stopped."


def test_openai_compat_mock_server_fallback_and_audio(tmp_path: Path):
    import http.server
    import json
    from transcriber.llm_engine import _call_openai_compat_audio
    from transcriber.llm_review import call_openai_compat_chat

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append(body)
            if len(seen) == 1 and "response_format" in body:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"response_format json_object unsupported"}}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"choices": [{"message": {"content": '{"detected_language":"fa","segments":[]}'}}]}).encode("utf-8")
            )

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        reply = call_openai_compat_chat(
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="sk-test-1234567890",
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert "segments" in reply
        assert len(seen) == 2 and "response_format" in seen[0] and "response_format" not in seen[1]

        mp3 = tmp_path / "a.mp3"
        mp3.write_bytes(b"FAKE")
        _call_openai_compat_audio(
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="sk-test-1234567890",
            model="test-model",
            audio_path=mp3,
            system_instruction="sys",
            prompt_text="p",
            timeout_seconds=10.0,
        )
        assert seen[-1]["messages"][1]["content"][1]["type"] == "input_audio"
        assert seen[-1]["messages"][1]["content"][1]["input_audio"]["format"] == "mp3"
    finally:
        srv.shutdown()
