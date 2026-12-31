"""End-to-end transcription pipeline with native Rust/C++ acceleration, Gemini LLM, checkpoint resume, and DOCX output."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .checkpoint import (
    ChunkRecord,
    TranscriptCheckpoint,
    atomic_write_json,
    build_fingerprint,
    checkpoint_path_for,
)
from .docx_writer import DocxOptions, FileTranscript, write_transcripts_docx
from .engine import DEFAULT_MODEL, DEFAULT_VAD_THRESHOLD, TranscriptionCancelledError, WhisperASREngine
from .llm_engine import LLMASREngine
from .llm_review import (
    LLMCancelledError,
    LLMConfig,
    LinkedCancelEvent,
    ReviewStats,
    review_segments,
)
from .tinyasr_engine import (
    DEFAULT_TINYASR_BEAM,
    TinyASREngine,
    _match_model_lang,
    default_tinyasr_model_for_language,
    known_tinyasr_model_langs,
)
from .media import (
    TARGET_SAMPLE_RATE,
    MediaCancelledError,
    MediaError,
    discover_media_files,
    iter_audio_chunks,
    probe_media,
    register_active_process,
    unregister_active_process,
)
from .native_accel import EncodedAudioChunk, native_status_summary, rust_chunk_encode

logger = logging.getLogger(__name__)

VALID_ENGINE_MODES = ("tinyasr", "gemini", "hybrid", "local")


@dataclass
class PipelineConfig:
    """Configuration for a batch or single-file transcription run."""

    inputs: List[Path]
    output_dir: Path
    output_mode: str = "both"          # "combined" | "individual" | "both"
    combined_filename: str = "combined_transcript.docx"
    recursive: bool = False

    # Engine mode: "local" (default for backward-compatible library callers), "tinyasr", "gemini", or "hybrid"
    engine_mode: str = "local"
    llm_config: Optional[LLMConfig] = None

    # Local TinyASR settings (used in "tinyasr" mode; zero API key required)
    # None auto-selects 'fa' for Persian and 'en-fa' for English/auto.
    tinyasr_model: Optional[str] = None
    tinyasr_beam: int = DEFAULT_TINYASR_BEAM
    tinyasr_use_para: bool = True
    tinyasr_use_lid: bool = True

    # Local Whisper ASR settings (used in "local" and "hybrid" modes)
    model_name: str = DEFAULT_MODEL
    device: str = "auto"
    compute_type: str = "auto"
    cpu_threads: Optional[int] = None
    beam_size: int = 1
    language: Optional[str] = "fa"     # "fa", "en", "auto", etc.
    initial_prompt: Optional[str] = None
    vad_filter: bool = True
    vad_min_silence_ms: int = 500
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    word_timestamps: bool = False
    task: str = "transcribe"           # "transcribe" | "translate"

    # Large-file chunking & resume settings
    chunk_seconds: float = 300.0
    search_window_seconds: float = 20.0
    start_seconds: float = 0.0
    max_seconds: Optional[float] = None
    resume: bool = True
    checkpoint_dir: Optional[Path] = None

    # DOCX styling
    docx_options: DocxOptions = field(default_factory=DocxOptions)


@dataclass
class ProgressEvent:
    """Structured progress update passed to GUI/CLI callbacks."""

    stage: str  # "discover" | "loading_model" | "preparing_audio" | "file_start" | "chunk_done" | "segment" | "llm_review" | "revision" | "file_done" | "file_error" | "writing_docx" | "done" | "cancelled"
    message: str
    file_index: int = 0
    total_files: int = 0
    file_name: str = ""
    file_progress: float = 0.0         # 0.0 .. 1.0
    overall_progress: float = 0.0      # 0.0 .. 1.0
    eta_seconds: Optional[float] = None
    segment_text: Optional[str] = None
    segment_start: Optional[float] = None
    revision: Optional[Dict[str, Any]] = None


@dataclass
class PipelineResult:
    """Final result summary from running the pipeline."""

    transcripts: List[FileTranscript]
    written_docx_files: List[Path]
    failed_files: List[tuple]          # (Path, error_message)
    cancelled: bool = False
    total_elapsed_seconds: float = 0.0
    review_stats: Optional[ReviewStats] = None


_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _safe_docx_stem(name: str) -> str:
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(name).stem).strip(" ._")
    if not stem:
        return "transcript"
    if stem.upper() in _WINDOWS_RESERVED_NAMES:
        return f"{stem}_file"
    return stem


def _safe_combined_filename(name: str) -> str:
    raw = str(name or "").strip()
    base = Path(raw.replace("\\", "/")).name
    stem_part = base[:-5] if base.lower().endswith(".docx") else base
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem_part).strip(" ._")
    if not stem:
        stem = "combined_transcript"
    elif stem.upper() in _WINDOWS_RESERVED_NAMES:
        stem = f"{stem}_file"
    return f"{stem}.docx"


def validate_pipeline_config(config: PipelineConfig) -> None:
    """Validate numeric and enum pipeline parameters before probing or loading models."""
    if config.output_mode not in {"combined", "individual", "both"}:
        raise ValueError(f"Unsupported output_mode: {config.output_mode}")
    if config.engine_mode not in VALID_ENGINE_MODES:
        raise ValueError(f"Unsupported engine_mode: {config.engine_mode!r}. Expected one of {VALID_ENGINE_MODES}")
    if not math.isfinite(config.chunk_seconds) or config.chunk_seconds < 1.0:
        raise ValueError("chunk_seconds must be a finite number >= 1.0")
    if not math.isfinite(config.search_window_seconds) or config.search_window_seconds < 0.0:
        raise ValueError("search_window_seconds must be a finite number >= 0.0")
    if not math.isfinite(config.start_seconds) or config.start_seconds < 0.0:
        raise ValueError("start_seconds must be a finite number >= 0.0")
    if config.max_seconds is not None and (not math.isfinite(config.max_seconds) or config.max_seconds <= 0.0):
        raise ValueError("max_seconds must be a finite number > 0.0")
    if int(config.beam_size) < 1:
        raise ValueError("beam_size must be >= 1")
    if int(config.tinyasr_beam) < 1:
        raise ValueError("tinyasr_beam must be >= 1")
    if config.engine_mode == "tinyasr":
        if config.task == "translate":
            raise ValueError("TinyASR supports transcription only; use --engine local (Whisper) for --task translate.")
        resolved_ta_model = config.tinyasr_model or default_tinyasr_model_for_language(config.language)
        known_langs = known_tinyasr_model_langs(resolved_ta_model)
        req_lang = (config.language or "").strip()
        if known_langs is not None and req_lang and req_lang.lower() != "auto":
            if _match_model_lang(req_lang, list(known_langs)) is None:
                raise ValueError(
                    f"TinyASR model '{resolved_ta_model}' supports languages: {', '.join(known_langs)}. "
                    f"Requested language '{req_lang}' is not supported by this model; choose a compatible model "
                    "or switch to --engine local (Whisper)."
                )
    if config.cpu_threads is not None and int(config.cpu_threads) < 1:
        raise ValueError("cpu_threads must be >= 1")
    if not math.isfinite(config.vad_threshold) or config.vad_threshold < 0.0 or config.vad_threshold > 1.0:
        raise ValueError("vad_threshold must be a finite number between 0.0 and 1.0")
    if config.docx_options.layout not in {"paragraphs", "segments", "plain"}:
        raise ValueError(f"Unsupported layout mode: {config.docx_options.layout}")
    if not math.isfinite(config.docx_options.body_size_pt) or config.docx_options.body_size_pt < 6.0:
        raise ValueError("font_size must be a finite number >= 6.0")
    if config.llm_config is not None:
        config.llm_config.validate(require_api_key=False)


def _unique_output_path(output_dir: Path, stem: str, used: set) -> Path:
    candidate = output_dir / f"{stem}.docx"
    counter = 2
    while str(candidate).lower() in used:
        candidate = output_dir / f"{stem}_{counter}.docx"
        counter += 1
    used.add(str(candidate).lower())
    return candidate


def _emit(cb: Optional[Callable[[ProgressEvent], None]], event: ProgressEvent) -> None:
    if cb is not None:
        cb(event)


def _merge_review_stats(acc: ReviewStats, add: ReviewStats) -> None:
    acc.total_sentences += add.total_sentences
    acc.reviewed_sentences += add.reviewed_sentences
    acc.changed_sentences += add.changed_sentences
    acc.flagged_non_meaningful += add.flagged_non_meaningful
    acc.fallback_unchanged += add.fallback_unchanged
    acc.batches += add.batches
    acc.elapsed_seconds += add.elapsed_seconds
    acc.warnings.extend(add.warnings)


def _apply_review_to_checkpoint(
    cp: TranscriptCheckpoint,
    cp_path: Path,
    llm_cfg: LLMConfig,
    *,
    language: Optional[str],
    topic_hint: Optional[str],
    file_idx: int,
    total_files: int,
    file_name: str,
    overall_progress: float,
    cancel_event: Optional[threading.Event],
    on_progress: Optional[Callable[[ProgressEvent], None]],
    review_json_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> Optional[ReviewStats]:
    """Run contextual sentence-by-sentence LLM verification and persist edits atomically."""
    coords: List[Tuple[int, int]] = []
    flat_segs: List[Dict[str, Any]] = []
    for ci, ch in enumerate(cp.chunks):
        for si, seg in enumerate(ch.segments):
            coords.append((ci, si))
            flat_segs.append(seg)
    if not flat_segs:
        return None
    if all(s.get("llm_reviewed") is True for s in flat_segs):
        return None

    unreviewed_count = sum(1 for s in flat_segs if s.get("llm_reviewed") is not True)
    _emit(
        on_progress,
        ProgressEvent(
            stage="llm_review",
            message=(
                f"Checking {unreviewed_count} unreviewed sentence(s) (of {len(flat_segs)}) for meaning & FA/EN terminology "
                f"with {llm_cfg.effective_review_model} ({llm_cfg.effective_review_thinking_level})..."
            ),
            file_index=file_idx,
            total_files=total_files,
            file_name=file_name,
            file_progress=0.95,
            overall_progress=overall_progress,
        ),
    )

    def _on_batch(done: int, total: int) -> None:
        _emit(
            on_progress,
            ProgressEvent(
                stage="llm_review",
                message=f"{file_name}: LLM review batch {done}/{total} completed",
                file_index=file_idx,
                total_files=total_files,
                file_name=file_name,
                file_progress=0.95 + 0.04 * (done / max(1, total)),
                overall_progress=overall_progress,
            ),
        )

    def _on_batch_updates(updates: Dict[int, Dict[str, Any]], warns: List[str]) -> None:
        changed = False
        for seg_idx, new_seg in updates.items():
            if 0 <= seg_idx < len(coords):
                ci, si = coords[seg_idx]
                cp.chunks[ci].segments[si] = new_seg
                changed = True
        for w in warns:
            tag_w = f"LLM review warning: {w}"
            if tag_w not in cp.warnings:
                cp.warnings.append(tag_w)
                changed = True
        if changed:
            cp.save(cp_path)

    def _on_rev(seg: Dict[str, Any]) -> None:
        _emit(
            on_progress,
            ProgressEvent(
                stage="revision",
                message="",
                file_index=file_idx,
                total_files=total_files,
                file_name=file_name,
                segment_start=float(seg.get("start", 0.0)),
                revision={
                    "file_name": file_name,
                    "start": float(seg.get("start", 0.0)),
                    "original": str(seg.get("original_text", "")),
                    "corrected": str(seg.get("text", "")),
                    "reason": str(seg.get("llm_reason", "")),
                    "is_meaningful": bool(seg.get("llm_is_meaningful", True)),
                },
            ),
        )

    reviewed_segs, stats = review_segments(
        flat_segs,
        llm_cfg,
        language=language,
        topic_hint=topic_hint,
        cancel_event=cancel_event,
        only_unreviewed=True,
        on_batch_done=_on_batch,
        on_batch_updates=_on_batch_updates,
        on_revision=_on_rev,
        generate_json_fn=review_json_fn,
    )

    for (ci, si), new_seg in zip(coords, reviewed_segs):
        cp.chunks[ci].segments[si] = new_seg
    for w in stats.warnings:
        tag_w = f"LLM review warning: {w}"
        if tag_w not in cp.warnings:
            cp.warnings.append(tag_w)
    cp.save(cp_path)

    _emit(
        on_progress,
        ProgressEvent(
            stage="llm_review",
            message=(
                f"{file_name}: LLM verified {stats.reviewed_sentences}/{stats.total_sentences} sentence(s), "
                f"refined {stats.changed_sentences} ({stats.elapsed_seconds:.1f}s)."
            ),
            file_index=file_idx,
            total_files=total_files,
            file_name=file_name,
            file_progress=0.99,
            overall_progress=overall_progress,
        ),
    )
    return stats


def _commit_chunk_record(
    cp: TranscriptCheckpoint,
    cp_path: Path,
    chunk_index: int,
    start_sample: int,
    end_sample: int,
    sample_rate: int,
    result,
) -> float:
    rec = ChunkRecord(
        chunk_index=chunk_index,
        start_sample=start_sample,
        end_sample=end_sample,
        sample_rate=sample_rate,
        detected_language=result.detected_language,
        language_probability=result.language_probability,
        elapsed_seconds=result.elapsed_seconds,
        segments=result.segments,
    )
    cp.chunks.append(rec)
    if not cp.detected_language and result.detected_language:
        cp.detected_language = result.detected_language
    end_sec = end_sample / float(sample_rate)
    cp.actual_duration_seconds = end_sec
    cp.save(cp_path)
    return end_sec


def run_pipeline(
    config: PipelineConfig,
    *,
    engine: Optional[Any] = None,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[ProgressEvent], None]] = None,
    review_json_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> PipelineResult:
    """Run transcription on all discovered files, saving checkpoints and DOCX outputs."""
    t_start = time.time()
    validate_pipeline_config(config)

    media_paths = discover_media_files(config.inputs, recursive=config.recursive)
    if not media_paths:
        raise FileNotFoundError(
            "No supported audio or video files found in the provided input(s)."
        )

    use_llm_asr = isinstance(engine, LLMASREngine) if engine is not None else (config.engine_mode == "gemini")
    use_tinyasr = isinstance(engine, TinyASREngine) if engine is not None else (config.engine_mode == "tinyasr")
    wants_llm_review = (
        config.llm_config is not None
        and config.llm_config.review_enabled
        and (config.engine_mode in ("gemini", "hybrid") or review_json_fn is not None)
    )
    llm_cfg = config.llm_config
    if use_llm_asr:
        if llm_cfg is None:
            llm_cfg = engine.config if isinstance(engine, LLMASREngine) else LLMConfig()
        needs_asr_key = (
            engine is None
            or (
                isinstance(engine, LLMASREngine)
                and engine._transcribe_json_fn is None
                and engine._client is None
            )
        )
        if needs_asr_key:
            llm_cfg.validate(require_api_key=True)
    if wants_llm_review and review_json_fn is None:
        assert llm_cfg is not None
        llm_cfg.validate(require_api_key=True)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = config.checkpoint_dir or (config.output_dir / ".checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    _emit(
        on_progress,
        ProgressEvent(
            stage="discover",
            message=f"Found {len(media_paths)} media file(s). [{native_status_summary()}]",
            total_files=len(media_paths),
        ),
    )

    infos = []
    probe_errors: dict[Path, str] = {}
    for p in media_paths:
        try:
            infos.append(probe_media(p))
        except Exception as exc:
            logger.error("Probe failed for %s: %s", p, exc)
            probe_errors[p] = str(exc)
            infos.append(None)

    def _effective_dur(info) -> float:
        if info is None or not info.duration_seconds:
            return 300.0
        dur = max(0.0, info.duration_seconds - config.start_seconds)
        if config.max_seconds is not None:
            dur = min(dur, config.max_seconds)
        return max(1.0, dur)

    total_est_seconds = sum(_effective_dur(inf) for inf in infos) or 1.0
    completed_est_seconds = 0.0
    processed_audio_this_session = 0.0
    processing_time_this_session = 0.0

    if engine is not None:
        asr = engine
    elif use_llm_asr:
        assert llm_cfg is not None
        asr = LLMASREngine(llm_cfg)
    elif use_tinyasr:
        resolved_ta_model = config.tinyasr_model or default_tinyasr_model_for_language(config.language)
        asr = TinyASREngine(
            model_name=resolved_ta_model,
            cpu_threads=config.cpu_threads,
            beam_size=config.tinyasr_beam,
            use_para=config.tinyasr_use_para,
            use_lid=config.tinyasr_use_lid,
            word_timestamps=config.word_timestamps,
        )
    else:
        asr = WhisperASREngine(
            model_name=config.model_name,
            device=config.device,
            compute_type=config.compute_type,
            cpu_threads=config.cpu_threads,
            beam_size=config.beam_size,
            vad_filter=config.vad_filter,
            vad_min_silence_ms=config.vad_min_silence_ms,
            vad_threshold=config.vad_threshold,
            word_timestamps=config.word_timestamps,
            task=config.task,
        )

    transcripts: List[FileTranscript] = []
    written_files: List[Path] = []
    failed_files: List[tuple] = []
    combined_name = _safe_combined_filename(config.combined_filename)
    combined_path = config.output_dir / combined_name
    used_output_names = set()
    if config.output_mode == "both":
        used_output_names.add(str(combined_path).lower())
    cancelled = False
    model_loaded_notified = False
    total_review_stats = ReviewStats()
    any_review_ran = False

    def _calc_eta(done_dur: float) -> Optional[float]:
        if processed_audio_this_session < 5.0 or processing_time_this_session <= 0.1:
            return None
        rtf = processing_time_this_session / processed_audio_this_session
        remaining = max(0.0, total_est_seconds - done_dur)
        return remaining * rtf

    try:
        for file_idx, path in enumerate(media_paths, start=1):
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break

            info = infos[file_idx - 1]
            est_dur = _effective_dur(info)

            if path in probe_errors or info is None:
                err_msg = probe_errors.get(path, "Unknown probe failure")
                failed_files.append((path, err_msg))
                ft = FileTranscript(
                    file_name=path.name,
                    file_path=str(path),
                    file_size_bytes=path.stat().st_size if path.exists() else 0,
                    duration_seconds=None,
                    model_name=asr.model_id,
                    language=config.language,
                    error=err_msg,
                )
                transcripts.append(ft)
                completed_est_seconds += est_dur
                _emit(
                    on_progress,
                    ProgressEvent(
                        stage="file_error",
                        message=f"Error in '{path.name}': {err_msg}",
                        file_index=file_idx,
                        total_files=len(media_paths),
                        file_name=path.name,
                        overall_progress=min(1.0, completed_est_seconds / total_est_seconds),
                    ),
                )
                continue

            fp = build_fingerprint(
                source_path=info.path,
                file_size=info.file_size,
                mtime_ns=info.mtime_ns,
                model_name=asr.model_id,
                language=config.language,
                initial_prompt=config.initial_prompt,
                chunk_seconds=config.chunk_seconds,
                start_seconds=config.start_seconds,
                max_seconds=config.max_seconds,
                task=config.task,
                beam_size=config.tinyasr_beam if use_tinyasr else config.beam_size,
                vad_filter=config.vad_filter,
                vad_min_silence_ms=config.vad_min_silence_ms,
                vad_threshold=config.vad_threshold,
                word_timestamps=config.word_timestamps,
                search_window_seconds=config.search_window_seconds,
                engine_mode=config.engine_mode,
                llm_provider=llm_cfg.provider if (llm_cfg and (use_llm_asr or wants_llm_review)) else None,
                llm_model=llm_cfg.model if (llm_cfg and (use_llm_asr or wants_llm_review)) else None,
                thinking_level=llm_cfg.thinking_level if (llm_cfg and (use_llm_asr or wants_llm_review)) else None,
                llm_review_enabled=bool(wants_llm_review),
                llm_review_model=llm_cfg.effective_review_model if (llm_cfg and wants_llm_review) else None,
                llm_review_thinking_level=llm_cfg.effective_review_thinking_level if (llm_cfg and wants_llm_review) else None,
                tinyasr_use_para=config.tinyasr_use_para if use_tinyasr else None,
                tinyasr_use_lid=config.tinyasr_use_lid if use_tinyasr else None,
            )
            cp_path = checkpoint_path_for(info.path, checkpoint_dir)
            cp = TranscriptCheckpoint.load_if_valid(cp_path, fp) if config.resume else None
            if cp is None:
                cp = TranscriptCheckpoint(
                    fingerprint=fp,
                    sample_rate=TARGET_SAMPLE_RATE,
                    duration_seconds=est_dur if (config.start_seconds > 0 or config.max_seconds is not None) else info.duration_seconds,
                )

            _emit(
                on_progress,
                ProgressEvent(
                    stage="file_start",
                    message=(
                        f"Resuming file {file_idx}/{len(media_paths)}: {info.file_name} (from chunk {cp.next_chunk_index})"
                        if cp.chunks and not cp.completed
                        else (
                            f"File {file_idx}/{len(media_paths)} loaded from completed checkpoint: {info.file_name}"
                            if cp.completed
                            else f"Starting file {file_idx}/{len(media_paths)}: {info.file_name}"
                        )
                    ),
                    file_index=file_idx,
                    total_files=len(media_paths),
                    file_name=info.file_name,
                    file_progress=1.0 if cp.completed else min(0.99, (cp.last_end_sample / TARGET_SAMPLE_RATE) / est_dur),
                    overall_progress=min(1.0, (completed_est_seconds + (est_dur if cp.completed else cp.last_end_sample / TARGET_SAMPLE_RATE)) / total_est_seconds),
                ),
            )

            if not cp.completed:
                cur_file_prog = min(0.99, (cp.last_end_sample / TARGET_SAMPLE_RATE) / est_dur)
                cur_overall_prog = min(1.0, (completed_est_seconds + cp.last_end_sample / TARGET_SAMPLE_RATE) / total_est_seconds)
                if not model_loaded_notified:
                    _emit(
                        on_progress,
                        ProgressEvent(
                            stage="loading_model",
                            message=f"Loading engine '{asr.model_id}'...",
                            file_index=file_idx,
                            total_files=len(media_paths),
                            file_name=info.file_name,
                            file_progress=cur_file_prog,
                            overall_progress=cur_overall_prog,
                        ),
                    )
                    model_loaded_notified = True

                def _on_warn(w: str) -> None:
                    if w not in cp.warnings:
                        cp.warnings.append(w)

                try:
                    if (
                        config.start_seconds > 0.0
                        and info.duration_seconds is not None
                        and config.start_seconds >= info.duration_seconds
                    ):
                        raise MediaError(
                            f"Start offset ({config.start_seconds:.1f}s) is greater than or equal to file duration "
                            f"({info.duration_seconds:.1f}s). / "
                            f"زمان شروع ({config.start_seconds:.1f}s) از مدت فایل ({info.duration_seconds:.1f}s) بیشتر یا مساوی است."
                        )

                    asr.load(log_fn=lambda m: _emit(
                        on_progress,
                        ProgressEvent(
                            stage="loading_model",
                            message=m,
                            file_index=file_idx,
                            total_files=len(media_paths),
                            file_name=info.file_name,
                            file_progress=cur_file_prog,
                            overall_progress=cur_overall_prog,
                        ),
                    ))

                    used_rust_path = False
                    if use_llm_asr and isinstance(asr, LLMASREngine):
                        assert llm_cfg is not None
                        with tempfile.TemporaryDirectory(prefix="vst_rs_chunks_") as tmp_chunk_dir:
                            _emit(
                                on_progress,
                                ProgressEvent(
                                    stage="preparing_audio",
                                    message=f"Preparing compressed speech chunks for {info.file_name} (Rust parallel encoder)...",
                                    file_index=file_idx,
                                    total_files=len(media_paths),
                                    file_name=info.file_name,
                                    file_progress=cur_file_prog,
                                    overall_progress=cur_overall_prog,
                                ),
                            )
                            manifest = rust_chunk_encode(
                                info.path,
                                Path(tmp_chunk_dir),
                                chunk_seconds=config.chunk_seconds,
                                search_window_seconds=config.search_window_seconds,
                                start_seconds=config.start_seconds,
                                max_seconds=config.max_seconds,
                                skip_until_sample=cp.last_end_sample,
                                start_chunk_index=cp.next_chunk_index,
                                sample_rate=TARGET_SAMPLE_RATE,
                                audio_format=llm_cfg.audio_format,
                                bitrate_kbps=llm_cfg.audio_bitrate_kbps,
                                workers=max(1, min(4, llm_cfg.concurrency)),
                                cancel_event=cancel_event,
                                on_register_proc=lambda p: register_active_process(cancel_event, p),
                                on_unregister_proc=lambda p: unregister_active_process(cancel_event, p),
                            )
                            if manifest is not None:
                                used_rust_path = True
                                for w in manifest["warnings"]:
                                    _on_warn(w)
                                enc_chunks: List[EncodedAudioChunk] = manifest["chunks"]
                                _emit(
                                    on_progress,
                                    ProgressEvent(
                                        stage="preparing_audio",
                                        message=(
                                            f"{info.file_name}: Rust prepared {len(enc_chunks)} {manifest['format']} chunk(s) "
                                            f"in {manifest['elapsed_ms'] / 1000.0:.2f}s (workers={manifest['workers']})."
                                        ),
                                        file_index=file_idx,
                                        total_files=len(media_paths),
                                        file_name=info.file_name,
                                        file_progress=cur_file_prog,
                                        overall_progress=cur_overall_prog,
                                    ),
                                )

                                workers = max(1, min(int(llm_cfg.concurrency), len(enc_chunks))) if enc_chunks else 1
                                next_commit_idx = cp.next_chunk_index
                                pending_done: Dict[int, Tuple[EncodedAudioChunk, Any]] = {}
                                prog_lock = threading.Lock()
                                done_audio_sec = cp.last_end_sample / float(TARGET_SAMPLE_RATE)
                                last_wall_ts = time.time()
                                abort_linked = LinkedCancelEvent(cancel_event)

                                def _emit_chunk_segments(ch_obj: EncodedAudioChunk, ch_res: Any) -> None:
                                    seg_prog = min(0.94 if wants_llm_review else 0.99, min(est_dur, ch_obj.end_seconds) / est_dur)
                                    seg_overall = min(1.0, (completed_est_seconds + min(est_dur, ch_obj.end_seconds)) / total_est_seconds)
                                    for seg in ch_res.segments:
                                        _emit(
                                            on_progress,
                                            ProgressEvent(
                                                stage="segment",
                                                message="",
                                                file_index=file_idx,
                                                total_files=len(media_paths),
                                                file_name=info.file_name,
                                                file_progress=seg_prog,
                                                overall_progress=seg_overall,
                                                segment_text=seg["text"],
                                                segment_start=seg["start"],
                                            ),
                                        )

                                def _flush_pending(emit_segments: bool = False) -> None:
                                    nonlocal next_commit_idx
                                    while next_commit_idx in pending_done:
                                        ch_obj, ch_res = pending_done.pop(next_commit_idx)
                                        _commit_chunk_record(
                                            cp, cp_path,
                                            ch_obj.chunk_index, ch_obj.start_sample, ch_obj.end_sample,
                                            ch_obj.sample_rate, ch_res,
                                        )
                                        if emit_segments:
                                            _emit_chunk_segments(ch_obj, ch_res)
                                        next_commit_idx += 1

                                def _run_enc_chunk(
                                    ch_obj: EncodedAudioChunk,
                                    prev_ctx: Optional[str] = None,
                                    stream_segments: bool = False,
                                ):
                                    if abort_linked.is_set():
                                        raise TranscriptionCancelledError("Transcription cancelled by user.")
                                    _on_seg_cb = None
                                    if stream_segments:
                                        def _on_seg_cb(seg: dict) -> None:
                                            _emit(
                                                on_progress,
                                                ProgressEvent(
                                                    stage="segment",
                                                    message="",
                                                    file_index=file_idx,
                                                    total_files=len(media_paths),
                                                    file_name=info.file_name,
                                                    file_progress=min(0.94 if wants_llm_review else 0.99, min(est_dur, ch_obj.end_seconds) / est_dur),
                                                    overall_progress=min(1.0, (completed_est_seconds + min(est_dur, ch_obj.end_seconds)) / total_est_seconds),
                                                    segment_text=seg["text"],
                                                    segment_start=seg["start"],
                                                ),
                                            )
                                    return asr.transcribe_audio_file(
                                        ch_obj.path,
                                        chunk_start_seconds=ch_obj.start_seconds,
                                        chunk_end_seconds=ch_obj.end_seconds,
                                        language=config.language,
                                        initial_prompt=config.initial_prompt,
                                        previous_context=prev_ctx,
                                        cancel_event=abort_linked,  # type: ignore[arg-type]
                                        on_segment=_on_seg_cb,
                                    )

                                if workers == 1:
                                    prev_ctx: Optional[str] = None
                                    if cp.chunks and cp.chunks[-1].segments:
                                        prev_ctx = " ".join(s.get("text", "") for s in cp.chunks[-1].segments[-4:])
                                    for ch_obj in enc_chunks:
                                        if cancel_event and cancel_event.is_set():
                                            cancelled = True
                                            break
                                        ch_res = _run_enc_chunk(ch_obj, prev_ctx=prev_ctx, stream_segments=True)
                                        pending_done[ch_obj.chunk_index] = (ch_obj, ch_res)
                                        _flush_pending(emit_segments=False)
                                        if ch_res.segments:
                                            prev_ctx = " ".join(s.get("text", "") for s in ch_res.segments[-4:])
                                        processed_audio_this_session += ch_obj.duration_seconds
                                        processing_time_this_session += ch_res.elapsed_seconds
                                        done_audio_sec = max(done_audio_sec, ch_obj.end_seconds)
                                        overall_done = completed_est_seconds + min(est_dur, done_audio_sec)
                                        _emit(
                                            on_progress,
                                            ProgressEvent(
                                                stage="chunk_done",
                                                message=(
                                                    f"{info.file_name}: chunk {ch_obj.chunk_index + 1} done "
                                                    f"({ch_obj.end_seconds:.0f}s / {est_dur:.0f}s, "
                                                    f"{ch_obj.duration_seconds / max(0.01, ch_res.elapsed_seconds):.1f}x realtime)"
                                                ),
                                                file_index=file_idx,
                                                total_files=len(media_paths),
                                                file_name=info.file_name,
                                                file_progress=min(0.94 if wants_llm_review else 0.99, min(est_dur, done_audio_sec) / est_dur),
                                                overall_progress=min(1.0, overall_done / total_est_seconds),
                                                eta_seconds=_calc_eta(overall_done),
                                            ),
                                        )
                                else:
                                    with ThreadPoolExecutor(max_workers=workers) as pool:
                                        futs = {pool.submit(_run_enc_chunk, ch_obj): ch_obj for ch_obj in enc_chunks}
                                        try:
                                            for fut in as_completed(futs):
                                                ch_obj = futs[fut]
                                                ch_res = fut.result()
                                                with prog_lock:
                                                    pending_done[ch_obj.chunk_index] = (ch_obj, ch_res)
                                                    _flush_pending(emit_segments=True)
                                                    now_ts = time.time()
                                                    processing_time_this_session += max(0.0, now_ts - last_wall_ts)
                                                    last_wall_ts = now_ts
                                                    processed_audio_this_session += ch_obj.duration_seconds
                                                    done_audio_sec = min(est_dur, done_audio_sec + ch_obj.duration_seconds)
                                                    overall_done = completed_est_seconds + done_audio_sec
                                                    cur_eta = _calc_eta(overall_done)
                                                _emit(
                                                    on_progress,
                                                    ProgressEvent(
                                                        stage="chunk_done",
                                                        message=(
                                                            f"{info.file_name}: chunk {ch_obj.chunk_index + 1} done "
                                                            f"({ch_obj.duration_seconds:.0f}s audio in {ch_res.elapsed_seconds:.1f}s)"
                                                        ),
                                                        file_index=file_idx,
                                                        total_files=len(media_paths),
                                                        file_name=info.file_name,
                                                        file_progress=min(0.94 if wants_llm_review else 0.99, done_audio_sec / est_dur),
                                                        overall_progress=min(1.0, overall_done / total_est_seconds),
                                                        eta_seconds=cur_eta,
                                                    ),
                                                )
                                        except (TranscriptionCancelledError, LLMCancelledError):
                                            abort_linked.set()
                                            cancelled = True
                                            for f in futs:
                                                f.cancel()
                                        except Exception:
                                            abort_linked.set()
                                            for f in futs:
                                                f.cancel()
                                            raise

                    if not used_rust_path and not cancelled:
                        for chunk in iter_audio_chunks(
                            info.path,
                            chunk_seconds=config.chunk_seconds,
                            search_window_seconds=config.search_window_seconds,
                            skip_until_sample=cp.last_end_sample,
                            start_chunk_index=cp.next_chunk_index,
                            start_seconds=config.start_seconds,
                            max_seconds=config.max_seconds,
                            cancel_event=cancel_event,
                            on_decode_warning=_on_warn,
                            sample_rate=TARGET_SAMPLE_RATE,
                        ):
                            if cancel_event and cancel_event.is_set():
                                cancelled = True
                                break

                            def _on_seg(seg: dict) -> None:
                                _emit(
                                    on_progress,
                                    ProgressEvent(
                                        stage="segment",
                                        message="",
                                        file_index=file_idx,
                                        total_files=len(media_paths),
                                        file_name=info.file_name,
                                        file_progress=min(0.94 if wants_llm_review else 0.99, chunk.end_seconds / est_dur),
                                        overall_progress=min(1.0, (completed_est_seconds + min(est_dur, chunk.end_seconds)) / total_est_seconds),
                                        segment_text=seg["text"],
                                        segment_start=seg["start"],
                                    ),
                                )

                            result = asr.transcribe_chunk(
                                audio=chunk.audio,
                                chunk_start_seconds=chunk.start_seconds,
                                chunk_end_seconds=chunk.end_seconds,
                                language=config.language,
                                initial_prompt=config.initial_prompt,
                                cancel_event=cancel_event,
                                on_segment=_on_seg,
                            )
                            _commit_chunk_record(
                                cp, cp_path,
                                chunk.chunk_index, chunk.start_sample, chunk.end_sample,
                                chunk.sample_rate, result,
                            )

                            processed_audio_this_session += chunk.duration_seconds
                            processing_time_this_session += result.elapsed_seconds
                            done_for_file = min(est_dur, chunk.end_seconds)
                            overall_done = completed_est_seconds + done_for_file
                            eta = _calc_eta(overall_done)
                            _emit(
                                on_progress,
                                ProgressEvent(
                                    stage="chunk_done",
                                    message=(
                                        f"{info.file_name}: chunk {chunk.chunk_index + 1} done "
                                        f"({chunk.end_seconds:.0f}s / {est_dur:.0f}s, "
                                        f"{chunk.duration_seconds / max(0.01, result.elapsed_seconds):.2f}x realtime)"
                                    ),
                                    file_index=file_idx,
                                    total_files=len(media_paths),
                                    file_name=info.file_name,
                                    file_progress=min(0.94 if wants_llm_review else 0.99, done_for_file / est_dur),
                                    overall_progress=min(1.0, overall_done / total_est_seconds),
                                    eta_seconds=eta,
                                ),
                            )

                    if cancelled:
                        cp.save(cp_path)
                        break

                    cp.completed = True
                    if cp.actual_duration_seconds is not None:
                        cp.duration_seconds = cp.actual_duration_seconds
                    cp.save(cp_path)

                except (TranscriptionCancelledError, MediaCancelledError, LLMCancelledError, InterruptedError):
                    cancelled = True
                    cp.save(cp_path)
                    break
                except (MediaError, Exception) as exc:
                    logger.exception("Error transcribing %s", info.path)
                    if cp.chunks or cp.warnings:
                        try:
                            cp.save(cp_path)
                        except OSError:
                            pass
                    err_msg = str(exc)
                    failed_files.append((info.path, err_msg))
                    ft = FileTranscript(
                        file_name=info.file_name,
                        file_path=str(info.path),
                        file_size_bytes=info.file_size,
                        duration_seconds=info.duration_seconds,
                        model_name=asr.model_id,
                        language=cp.detected_language or config.language,
                        warnings=list(cp.warnings),
                        error=err_msg,
                        is_video=info.is_video,
                    )
                    transcripts.append(ft)
                    completed_est_seconds += est_dur
                    _emit(
                        on_progress,
                        ProgressEvent(
                            stage="file_error",
                            message=f"Error in '{info.file_name}': {err_msg}",
                            file_index=file_idx,
                            total_files=len(media_paths),
                            file_name=info.file_name,
                            overall_progress=min(1.0, completed_est_seconds / total_est_seconds),
                        ),
                    )
                    continue

            # Contextual LLM sentence-by-sentence verification & repair pass
            if wants_llm_review and llm_cfg is not None:
                try:
                    f_stats = _apply_review_to_checkpoint(
                        cp,
                        cp_path,
                        llm_cfg,
                        language=cp.detected_language or config.language,
                        topic_hint=config.initial_prompt,
                        file_idx=file_idx,
                        total_files=len(media_paths),
                        file_name=info.file_name,
                        overall_progress=min(0.99, (completed_est_seconds + est_dur) / total_est_seconds),
                        cancel_event=cancel_event,
                        on_progress=on_progress,
                        review_json_fn=review_json_fn,
                    )
                    if f_stats is not None:
                        _merge_review_stats(total_review_stats, f_stats)
                        any_review_ran = True
                except (LLMCancelledError, TranscriptionCancelledError):
                    cancelled = True
                    cp.save(cp_path)
                    break
                except Exception as exc:
                    logger.exception("LLM review failed for %s", info.path)
                    err_msg = f"LLM sentence review failed: {exc}"
                    failed_files.append((info.path, err_msg))
                    ft = FileTranscript(
                        file_name=info.file_name,
                        file_path=str(info.path),
                        file_size_bytes=info.file_size,
                        duration_seconds=info.duration_seconds,
                        model_name=asr.model_id,
                        language=cp.detected_language or config.language,
                        warnings=list(cp.warnings),
                        error=err_msg,
                        is_video=info.is_video,
                    )
                    transcripts.append(ft)
                    completed_est_seconds += est_dur
                    _emit(
                        on_progress,
                        ProgressEvent(
                            stage="file_error",
                            message=f"Error in '{info.file_name}': {err_msg}",
                            file_index=file_idx,
                            total_files=len(media_paths),
                            file_name=info.file_name,
                            overall_progress=min(1.0, completed_est_seconds / total_est_seconds),
                        ),
                    )
                    continue

            # Shift displayed timestamps by start_seconds only if user requested a slice
            final_segments = cp.all_segments()
            if config.start_seconds > 0.0:
                shifted = []
                for seg in final_segments:
                    s2 = dict(seg)
                    s2["start"] = round(float(s2["start"]) + config.start_seconds, 3)
                    s2["end"] = round(float(s2["end"]) + config.start_seconds, 3)
                    shifted.append(s2)
                final_segments = shifted

            slice_label: Optional[str] = None
            if config.start_seconds > 0.0 or config.max_seconds is not None:
                from .paragraphs import format_timestamp

                s_end = config.start_seconds + (cp.actual_duration_seconds or est_dur)
                inc_h = s_end >= 3600.0
                slice_label = f"{format_timestamp(config.start_seconds, inc_h)}–{format_timestamp(s_end, inc_h)}"

            model_label = asr.model_id
            if wants_llm_review and llm_cfg is not None and not use_llm_asr:
                model_label = f"{asr.model_id} + review:{llm_cfg.effective_review_model}({llm_cfg.effective_review_thinking_level})"

            ft = FileTranscript(
                file_name=info.file_name,
                file_path=str(info.path),
                file_size_bytes=info.file_size,
                duration_seconds=cp.actual_duration_seconds or info.duration_seconds,
                model_name=model_label,
                language=cp.detected_language or config.language,
                segments=final_segments,
                warnings=list(cp.warnings),
                elapsed_seconds=cp.total_elapsed_seconds(),
                is_video=info.is_video,
                slice_label=slice_label,
            )
            transcripts.append(ft)

            if config.output_mode in {"individual", "both"}:
                out_path = _unique_output_path(config.output_dir, _safe_docx_stem(info.file_name), used_output_names)
                _emit(
                    on_progress,
                    ProgressEvent(
                        stage="writing_docx",
                        message=f"Writing Word document: {out_path.name}",
                        file_index=file_idx,
                        total_files=len(media_paths),
                        file_name=info.file_name,
                        file_progress=1.0,
                        overall_progress=min(1.0, (completed_est_seconds + est_dur) / total_est_seconds),
                    ),
                )
                write_transcripts_docx([ft], out_path, options=config.docx_options)
                written_files.append(out_path)

            completed_est_seconds += est_dur
            _emit(
                on_progress,
                ProgressEvent(
                    stage="file_done",
                    message=f"Completed: {info.file_name} ({len(final_segments)} segments)",
                    file_index=file_idx,
                    total_files=len(media_paths),
                    file_name=info.file_name,
                    file_progress=1.0,
                    overall_progress=min(1.0, completed_est_seconds / total_est_seconds),
                    eta_seconds=_calc_eta(completed_est_seconds),
                ),
            )

        if cancelled:
            _emit(
                on_progress,
                ProgressEvent(
                    stage="cancelled",
                    message="Cancelled. Completed progress is saved in checkpoint and can be resumed later.",
                    total_files=len(media_paths),
                    overall_progress=min(1.0, completed_est_seconds / total_est_seconds),
                ),
            )
            return PipelineResult(
                transcripts=transcripts,
                written_docx_files=written_files,
                failed_files=failed_files,
                cancelled=True,
                total_elapsed_seconds=time.time() - t_start,
                review_stats=total_review_stats if any_review_ran else None,
            )

        if config.output_mode in {"combined", "both"} and transcripts:
            _emit(
                on_progress,
                ProgressEvent(
                    stage="writing_docx",
                    message=f"Writing combined Word document: {combined_path.name}",
                    file_index=len(media_paths),
                    total_files=len(media_paths),
                    overall_progress=0.99,
                ),
            )
            write_transcripts_docx(transcripts, combined_path, options=config.docx_options)
            written_files.append(combined_path)
    finally:
        if engine is None and isinstance(asr, TinyASREngine):
            asr.close()

    total_elapsed = time.time() - t_start
    _emit(
        on_progress,
        ProgressEvent(
            stage="done",
            message=f"Done! Created {len(written_files)} Word file(s) in {total_elapsed:.1f}s.",
            file_index=len(media_paths),
            total_files=len(media_paths),
            overall_progress=1.0,
            eta_seconds=0.0,
        ),
    )
    return PipelineResult(
        transcripts=transcripts,
        written_docx_files=written_files,
        failed_files=failed_files,
        cancelled=False,
        total_elapsed_seconds=total_elapsed,
        review_stats=total_review_stats if any_review_ran else None,
    )


def review_checkpoint_to_docx(
    checkpoint_path: Path,
    output_docx: Path,
    llm_config: LLMConfig,
    *,
    topic_hint: Optional[str] = None,
    docx_options: Optional[DocxOptions] = None,
    save_reviewed_checkpoint: Optional[Path] = None,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[ProgressEvent], None]] = None,
    review_json_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> Tuple[Path, ReviewStats]:
    """Verify & contextually repair an existing checkpoint JSON with an LLM and export a DOCX."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    if review_json_fn is None:
        llm_config.validate(require_api_key=True)

    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid checkpoint JSON root in {checkpoint_path}: expected object.")
    fp = data.get("fingerprint") or {}
    chunks = data.get("chunks") or []
    coords: List[Tuple[int, int]] = []
    flat_segs: List[Dict[str, Any]] = []
    for ci, ch in enumerate(chunks):
        for si, seg in enumerate(ch.get("segments") or []):
            coords.append((ci, si))
            flat_segs.append(dict(seg))

    lang = data.get("detected_language") or fp.get("language") or "fa"
    src_name = str(fp.get("file_name") or checkpoint_path.stem)

    def _on_batch_done(done: int, total: int) -> None:
        _emit(
            on_progress,
            ProgressEvent(
                stage="llm_review",
                message=f"{src_name}: LLM review batch {done}/{total} completed",
                file_index=1,
                total_files=1,
                file_name=src_name,
                file_progress=done / max(1, total),
                overall_progress=done / max(1, total),
            ),
        )

    def _save_cp_snapshot(segs_snapshot: List[Dict[str, Any]], warns: List[str]) -> None:
        if save_reviewed_checkpoint is None:
            return
        cursor = 0
        out_chunks = []
        for ch in chunks:
            n_seg = len(ch.get("segments") or [])
            ch_copy = dict(ch)
            ch_copy["segments"] = segs_snapshot[cursor : cursor + n_seg]
            cursor += n_seg
            out_chunks.append(ch_copy)
        out_payload = dict(data)
        out_payload["chunks"] = out_chunks
        if warns:
            existing_w = list(out_payload.get("warnings") or [])
            for w in warns:
                tag_w = f"LLM review warning: {w}"
                if tag_w not in existing_w:
                    existing_w.append(tag_w)
            out_payload["warnings"] = existing_w
        atomic_write_json(save_reviewed_checkpoint, out_payload)

    def _on_batch_updates(updates: Dict[int, Dict[str, Any]], warns: List[str]) -> None:
        for seg_idx, new_seg in updates.items():
            if 0 <= seg_idx < len(flat_segs):
                flat_segs[seg_idx] = new_seg
        if save_reviewed_checkpoint is not None and updates:
            _save_cp_snapshot(flat_segs, warns)

    reviewed, stats = review_segments(
        flat_segs,
        llm_config,
        language=lang,
        topic_hint=topic_hint,
        cancel_event=cancel_event,
        on_batch_done=_on_batch_done,
        on_batch_updates=_on_batch_updates if save_reviewed_checkpoint is not None else None,
        generate_json_fn=review_json_fn,
    )

    if save_reviewed_checkpoint is not None:
        _save_cp_snapshot(reviewed, stats.warnings)

    start_sec = float(fp.get("start_seconds") or 0.0)
    if start_sec > 0.0:
        for seg in reviewed:
            seg["start"] = round(float(seg.get("start", 0.0)) + start_sec, 3)
            seg["end"] = round(float(seg.get("end", 0.0)) + start_sec, 3)

    src_path = str(fp.get("file_path") or checkpoint_path)
    src_size = int(fp.get("file_size") or 0)
    dur_actual = data.get("actual_duration_seconds")
    dur = dur_actual if dur_actual is not None else data.get("duration_seconds")
    slice_label: Optional[str] = None
    if start_sec > 0.0 or fp.get("max_seconds") is not None:
        from .paragraphs import format_timestamp

        span = float(dur) if dur is not None else float(fp.get("max_seconds") or 0.0)
        s_end = start_sec + span
        inc_h = s_end >= 3600.0
        slice_label = f"{format_timestamp(start_sec, inc_h)}–{format_timestamp(s_end, inc_h)}"

    model_name = f"{fp.get('model_name', 'whisper')} + review:{llm_config.effective_review_model}({llm_config.effective_review_thinking_level})"

    ft = FileTranscript(
        file_name=src_name,
        file_path=src_path,
        file_size_bytes=src_size,
        duration_seconds=float(dur) if dur is not None else None,
        model_name=model_name,
        language=lang,
        segments=reviewed,
        warnings=list(data.get("warnings") or []) + [f"LLM review: {w}" for w in stats.warnings],
        slice_label=slice_label,
    )
    out = write_transcripts_docx([ft], output_docx, options=docx_options or DocxOptions())
    return out, stats
