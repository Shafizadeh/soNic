"""Tests for CLI parsing and error exit handling."""

from pathlib import Path

from transcriber import cli
from transcriber.docx_writer import FileTranscript
from transcriber.pipeline import PipelineResult


def test_cli_missing_input_returns_nonzero(tmp_path: Path, capsys):
    code = cli.main([str(tmp_path / "nope.aac"), "-o", str(tmp_path / "out")])
    assert code == 1
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err


def test_cli_passes_parsed_options(tmp_path: Path, monkeypatch):
    fake_file = tmp_path / "sample.aac"
    fake_file.write_bytes(b"abc")
    prompt_file = tmp_path / "glossary.txt"
    prompt_file.write_text("HPLC, LC-MS, FTIR", encoding="utf-8")

    captured_cfg = {}

    def fake_run(cfg, on_progress=None):
        captured_cfg["cfg"] = cfg
        out_docx = cfg.output_dir / "sample.docx"
        return PipelineResult(
            transcripts=[
                FileTranscript(
                    file_name="sample.aac",
                    file_path=str(fake_file),
                    file_size_bytes=3,
                    duration_seconds=10.0,
                    model_name="large-v3-turbo",
                    language="fa",
                )
            ],
            written_docx_files=[out_docx],
            failed_files=[],
        )

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    code = cli.main([
        str(fake_file),
        "-o", str(tmp_path / "out"),
        "--output-mode", "individual",
        "--layout", "segments",
        "--language", "auto",
        "--prompt-file", str(prompt_file),
        "--start-seconds", "120",
        "--max-seconds", "60",
        "--chunk-seconds", "30",
        "--vad-threshold", "0.25",
        "--no-resume",
        "--font-persian", "Tahoma",
    ])
    assert code == 0
    cfg = captured_cfg["cfg"]
    assert cfg.engine_mode == "tinyasr"
    assert cfg.tinyasr_model == "en-fa"  # auto-selected for --language auto
    assert cfg.tinyasr_beam == 4
    assert cfg.tinyasr_use_para is True
    assert cfg.tinyasr_use_lid is True
    assert cfg.output_mode == "individual"
    assert cfg.docx_options.layout == "segments"
    assert cfg.docx_options.font_persian == "Tahoma"
    assert cfg.language is None
    assert cfg.initial_prompt == "HPLC, LC-MS, FTIR"
    assert cfg.start_seconds == 120.0
    assert cfg.max_seconds == 60.0
    assert cfg.chunk_seconds == 30.0
    assert cfg.vad_threshold == 0.25
    assert cfg.resume is False


def test_cli_missing_prompt_file_and_invalid_chunk_seconds(tmp_path: Path, capsys):
    fake_file = tmp_path / "sample.aac"
    fake_file.write_bytes(b"abc")

    code1 = cli.main([str(fake_file), "-o", str(tmp_path / "out"), "--prompt-file", str(tmp_path / "missing.txt")])
    assert code1 == 1
    assert "ERROR:" in capsys.readouterr().err

    code2 = cli.main([str(fake_file), "-o", str(tmp_path / "out"), "--chunk-seconds", "0.5"])
    assert code2 == 1
    assert "ERROR:" in capsys.readouterr().err


def test_cli_exit_codes_for_all_failed_and_partial_failed(tmp_path: Path, monkeypatch):
    fake_file = tmp_path / "a.aac"
    fake_file.write_bytes(b"abc")

    # Even when combined error DOCX is written, 100% file failure must exit 2 (not 0!)
    def fake_all_failed(cfg, on_progress=None):
        ft = FileTranscript(file_name="a.aac", file_path=str(fake_file), file_size_bytes=3, duration_seconds=None, model_name="m", language="fa", error="boom")
        return PipelineResult(transcripts=[ft], written_docx_files=[cfg.output_dir / "combined_transcript.docx"], failed_files=[(fake_file, "boom")])

    monkeypatch.setattr(cli, "run_pipeline", fake_all_failed)
    assert cli.main([str(fake_file), "-o", str(tmp_path / "out")]) == 2

    # Partial failure exits 3
    def fake_partial(cfg, on_progress=None):
        t1 = FileTranscript(file_name="a.aac", file_path="a", file_size_bytes=3, duration_seconds=1.0, model_name="m", language="fa")
        t2 = FileTranscript(file_name="b.aac", file_path="b", file_size_bytes=3, duration_seconds=None, model_name="m", language="fa", error="boom")
        return PipelineResult(transcripts=[t1, t2], written_docx_files=[cfg.output_dir / "combined.docx"], failed_files=[(Path("b.aac"), "boom")])

    monkeypatch.setattr(cli, "run_pipeline", fake_partial)
    assert cli.main([str(fake_file), "-o", str(tmp_path / "out")]) == 3


def test_cli_tinyasr_defaults_to_fa_for_persian_and_allows_override(tmp_path: Path, monkeypatch):
    fake_file = tmp_path / "lecture.aac"
    fake_file.write_bytes(b"abc")
    seen = []

    def fake_run(cfg, on_progress=None):
        seen.append(cfg)
        return PipelineResult(transcripts=[], written_docx_files=[], failed_files=[])

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    assert cli.main([str(fake_file), "-o", str(tmp_path / "out")]) == 0
    assert seen[-1].engine_mode == "tinyasr"
    assert seen[-1].tinyasr_model == "fa"
    assert seen[-1].llm_config is None

    assert cli.main([
        str(fake_file), "-o", str(tmp_path / "out"),
        "--tinyasr-model", "en-fa",
        "--tinyasr-beam", "1",
        "--no-tinypar",
        "--no-tinylid",
    ]) == 0
    assert seen[-1].tinyasr_model == "en-fa"
    assert seen[-1].tinyasr_beam == 1
    assert seen[-1].tinyasr_use_para is False
    assert seen[-1].tinyasr_use_lid is False
