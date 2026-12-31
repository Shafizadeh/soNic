"""Command-line interface for soNic (Voice & Screen Transcriber)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import List, Optional

from .docx_writer import DocxOptions
from .engine import DEFAULT_MODEL, DEFAULT_VAD_THRESHOLD
from .llm_review import (
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_THINKING_LEVEL,
    VALID_AUDIO_FORMATS,
    VALID_LLM_PROVIDERS,
    VALID_THINKING_LEVELS,
    LLMConfig,
    has_api_key_in_env,
)
from .native_accel import native_status_summary, rust_info
from .pipeline import (
    VALID_ENGINE_MODES,
    PipelineConfig,
    ProgressEvent,
    review_checkpoint_to_docx,
    run_pipeline,
    validate_pipeline_config,
)
from .tinyasr_engine import (
    DEFAULT_TINYASR_BEAM,
    default_tinyasr_model_for_language,
    tinyasr_bundle_status,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonic",
        description=(
            "Transcribe large recorded voice or screen-recording files using offline TinyASR (default, no API key), "
            "local Whisper, or Gemini 4 Neon (High) with native Rust/C++ acceleration into RTL/LTR DOCX documents."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="One or more audio/video files or folders containing media files.",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=Path("./transcripts_docx"),
        help="Directory where output .docx files and checkpoints are saved (default: ./transcripts_docx).",
    )
    parser.add_argument(
        "--output-mode",
        choices=["combined", "individual", "both"],
        default="both",
        help="Write a single combined DOCX, one DOCX per file, or both (default: both).",
    )
    parser.add_argument(
        "--combined-name",
        default="combined_transcript.docx",
        help="Filename for the combined DOCX when output-mode is combined or both.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Custom title displayed at the top of the generated DOCX document.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Scan subdirectories recursively when an input is a folder.",
    )

    # Engine & LLM options
    parser.add_argument(
        "--engine",
        choices=list(VALID_ENGINE_MODES),
        default="tinyasr",
        help=(
            "Transcription engine mode: 'tinyasr' (fast offline TinyASR INT4 Zipformer, no API key, default), "
            "'local' (offline Whisper), 'hybrid' (local Whisper + LLM sentence review), "
            "or 'gemini' (LLM direct audio + sentence review)."
        ),
    )
    parser.add_argument(
        "--tinyasr-model",
        default=None,
        help=(
            "TinyASR model alias ('fa', 'en-fa') or path to uncompressed .tzf file. "
            "Defaults to 'fa' for Persian (stronger recall) and 'en-fa' for English/auto."
        ),
    )
    parser.add_argument(
        "--tinyasr-beam",
        type=int,
        default=DEFAULT_TINYASR_BEAM,
        help=f"Beam width for TinyASR full-context decoding (1=greedy, 4=recommended, default: {DEFAULT_TINYASR_BEAM}).",
    )
    parser.add_argument(
        "--no-tinypar",
        action="store_true",
        help="Disable TinyPar automatic paragraph/line-break formatting for TinyASR.",
    )
    parser.add_argument(
        "--no-tinylid",
        action="store_true",
        help="Disable TinyLID automatic language detection for TinyASR when --language auto is used.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=list(VALID_LLM_PROVIDERS),
        default=DEFAULT_LLM_PROVIDER,
        help=f"LLM provider backend (default: {DEFAULT_LLM_PROVIDER}).",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help=f"LLM model ID for transcription/review (default: {DEFAULT_LLM_MODEL}).",
    )
    parser.add_argument(
        "--thinking-level",
        choices=list(VALID_THINKING_LEVELS),
        default=DEFAULT_THINKING_LEVEL,
        help=f"Gemini thinking depth (default: {DEFAULT_THINKING_LEVEL}; 'minimal' is not supported by Gemini 4 Neon).",
    )
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help="Base URL for OpenAI-compatible LLM endpoints (used when --llm-provider openai-compat).",
    )
    parser.add_argument(
        "--no-llm-review",
        action="store_true",
        help="Disable the contextual sentence-by-sentence LLM verification & repair pass.",
    )
    parser.add_argument(
        "--llm-review-model",
        default=None,
        help="Optional override model ID for the sentence verification pass (defaults to --llm-model).",
    )
    parser.add_argument(
        "--llm-review-thinking-level",
        choices=list(VALID_THINKING_LEVELS),
        default=None,
        help="Optional override thinking level for sentence review (defaults to --thinking-level).",
    )
    parser.add_argument(
        "--llm-concurrency",
        type=int,
        default=3,
        help="Number of parallel LLM requests / audio encoder workers (default: 3).",
    )
    parser.add_argument(
        "--review-batch-size",
        type=int,
        default=20,
        help="Sentences per contextual LLM review batch (default: 20).",
    )
    parser.add_argument(
        "--audio-format",
        choices=list(VALID_AUDIO_FORMATS),
        default="mp3",
        help="Compressed chunk format for LLM upload via Rust parallel encoder (default: mp3).",
    )
    parser.add_argument(
        "--audio-bitrate",
        type=int,
        default=48,
        help="Audio bitrate in kbps for compressed LLM chunks (default: 48).",
    )
    parser.add_argument(
        "--review-checkpoint",
        type=Path,
        default=None,
        help="Verify & repair an existing checkpoint JSON with the LLM and export a DOCX to --output-dir.",
    )
    parser.add_argument(
        "--native-info",
        action="store_true",
        help="Print active C++/Rust native accelerator status and exit.",
    )

    # Local Whisper options
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Whisper model alias or local CT2 path for local/hybrid mode (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device for local Whisper (default: auto).",
    )
    parser.add_argument(
        "--compute-type",
        default="auto",
        help="CTranslate2 compute type (e.g. int8, float16, float32, auto).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU thread count for local Whisper (default: auto).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=1,
        help="Beam search width for local Whisper (1 is fastest; 5 is more thorough, default: 1).",
    )
    parser.add_argument(
        "--language",
        default="fa",
        help="Spoken language code (e.g. fa, en, de, auto). Default: fa.",
    )
    parser.add_argument(
        "--task",
        choices=["transcribe", "translate"],
        default="transcribe",
        help="Task: transcribe in original language or translate to English.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional glossary / domain context hint to improve technical terminology.",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text file containing the initial prompt / glossary.",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=300.0,
        help="Target chunk duration in seconds for streaming & checkpointing (default: 300).",
    )
    parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="Optional start offset in seconds (useful for previews).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional maximum duration in seconds to process per file (useful for quick tests).",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Silero VAD silence filtering (local Whisper).",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=DEFAULT_VAD_THRESHOLD,
        help=f"Silero VAD speech probability threshold in [0.0, 1.0] (default: {DEFAULT_VAD_THRESHOLD}).",
    )
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Compute word-level timestamps in checkpoints (local Whisper, slower).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checkpoints and re-transcribe from scratch.",
    )
    parser.add_argument(
        "--layout",
        choices=["paragraphs", "segments", "plain"],
        default="paragraphs",
        help="DOCX body layout (default: paragraphs).",
    )
    parser.add_argument(
        "--direction",
        choices=["auto", "rtl", "ltr"],
        default="auto",
        help="Document text direction (default: auto).",
    )
    parser.add_argument(
        "--font-persian",
        default="B Nazanin",
        help="Font used for Persian/Arabic text in DOCX (default: B Nazanin).",
    )
    parser.add_argument(
        "--font-latin",
        default="Segoe UI",
        help="Font used for English/Latin text in DOCX (default: Segoe UI).",
    )
    parser.add_argument(
        "--font-size",
        type=float,
        default=11.0,
        help="Base font size in points (default: 11.0).",
    )
    parser.add_argument(
        "--no-page-breaks",
        action="store_true",
        help="Do not insert page breaks between files in combined DOCX mode.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def _fmt_eta(seconds: Optional[float]) -> str:
    if seconds is None:
        return ""
    total = int(round(max(0.0, seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f" | ETA {h:d}:{m:02d}:{s:02d}"
    return f" | ETA {m:02d}:{s:02d}"


def main(argv: Optional[List[str]] = None) -> int:
    # Ensure Persian UTF-8 prints cleanly on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.native_info:
        has_key, key_name = has_api_key_in_env(args.llm_provider)
        info_model = args.tinyasr_model or default_tinyasr_model_for_language(args.language)
        info = {
            "native_summary": native_status_summary(),
            "rust": rust_info(),
            "tinyasr": tinyasr_bundle_status(info_model),
            "llm_provider": args.llm_provider,
            "llm_api_key_env_present": has_key,
            "llm_api_key_env_name": key_name,
        }
        print(json.dumps(info, indent=2))
        return 0

    prompt = args.prompt

    def _printer(ev: ProgressEvent) -> None:
        if ev.stage in ("segment", "revision"):
            return
        pct = f"{ev.overall_progress * 100:5.1f}%"
        print(f"[{pct}{_fmt_eta(ev.eta_seconds)}] {ev.message}", flush=True)

    try:
        if args.prompt_file is not None:
            prompt = args.prompt_file.read_text(encoding="utf-8").strip()

        llm_cfg = LLMConfig(
            provider=args.llm_provider,
            model=args.llm_model,
            thinking_level=args.thinking_level,
            base_url=args.llm_base_url,
            review_enabled=not args.no_llm_review,
            review_model=args.llm_review_model,
            review_thinking_level=args.llm_review_thinking_level,
            review_batch_size=args.review_batch_size,
            concurrency=args.llm_concurrency,
            audio_format=args.audio_format,
            audio_bitrate_kbps=args.audio_bitrate,
        )

        docx_opts = DocxOptions(
            title=args.title,
            layout=args.layout,
            font_persian=args.font_persian,
            font_latin=args.font_latin,
            body_size_pt=args.font_size,
            direction=args.direction,
            page_break_between_files=not args.no_page_breaks,
        )

        if args.review_checkpoint is not None:
            import math

            if docx_opts.layout not in {"paragraphs", "segments", "plain"}:
                raise ValueError(f"Unsupported layout mode: {docx_opts.layout}")
            if not math.isfinite(docx_opts.body_size_pt) or docx_opts.body_size_pt < 6.0:
                raise ValueError("font_size must be a finite number >= 6.0")
            out_dir = args.output_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = args.review_checkpoint.name.removesuffix(".checkpoint.json")
            out_docx = out_dir / f"{stem}_reviewed.docx"
            out_cp = out_dir / f"{stem}_reviewed.checkpoint.json"
            written, stats = review_checkpoint_to_docx(
                args.review_checkpoint,
                out_docx,
                llm_cfg,
                topic_hint=prompt,
                docx_options=docx_opts,
                save_reviewed_checkpoint=out_cp,
                on_progress=_printer,
            )
            print(
                f"Reviewed {stats.reviewed_sentences}/{stats.total_sentences} sentence(s), "
                f"refined {stats.changed_sentences} in {stats.elapsed_seconds:.1f}s.",
                flush=True,
            )
            print(f"Output DOCX: {written}", flush=True)
            return 0

        if not args.inputs:
            parser.error("the following arguments are required: inputs (unless --native-info or --review-checkpoint is used)")

        resolved_lang = None if args.language.lower() == "auto" else args.language
        resolved_tinyasr_model = args.tinyasr_model or default_tinyasr_model_for_language(resolved_lang)
        config = PipelineConfig(
            inputs=list(args.inputs),
            output_dir=args.output_dir,
            output_mode=args.output_mode,
            combined_filename=args.combined_name,
            recursive=args.recursive,
            engine_mode=args.engine,
            llm_config=llm_cfg if args.engine in ("gemini", "hybrid") else None,
            tinyasr_model=resolved_tinyasr_model,
            tinyasr_beam=args.tinyasr_beam,
            tinyasr_use_para=not args.no_tinypar,
            tinyasr_use_lid=not args.no_tinylid,
            model_name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            cpu_threads=args.threads,
            beam_size=args.beam_size,
            language=resolved_lang,
            initial_prompt=prompt,
            vad_filter=not args.no_vad,
            vad_threshold=args.vad_threshold,
            word_timestamps=args.word_timestamps,
            task=args.task,
            chunk_seconds=args.chunk_seconds,
            start_seconds=args.start_seconds,
            max_seconds=args.max_seconds,
            resume=not args.no_resume,
            docx_options=docx_opts,
        )
        validate_pipeline_config(config)
        result = run_pipeline(config, on_progress=_printer)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Saved checkpoints can be resumed by re-running the command.", flush=True)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    if result.cancelled:
        return 130

    if result.review_stats is not None:
        rs = result.review_stats
        print(
            f"\nLLM sentence review: verified {rs.reviewed_sentences}/{rs.total_sentences}, "
            f"refined {rs.changed_sentences}, flagged {rs.flagged_non_meaningful}.",
            flush=True,
        )

    print("\n=== OUTPUT DOCX FILES ===", flush=True)
    for out in result.written_docx_files:
        print(f"  - {out}", flush=True)

    if result.failed_files:
        print("\n=== FAILED FILES ===", file=sys.stderr, flush=True)
        for p, err in result.failed_files:
            print(f"  - {p}: {err}", file=sys.stderr, flush=True)
        if result.transcripts and len(result.failed_files) >= len(result.transcripts):
            return 2
        if not result.written_docx_files:
            return 2
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
