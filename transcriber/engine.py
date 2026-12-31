"""faster-whisper ASR engine wrapper with local cache reuse, GPU/CPU auto-detection, and cancellation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .native_accel import cpp_rms_float32
from .paragraphs import (
    _LATIN_CHAR_RE,
    _RTL_CHAR_RE,
    collapse_inline_repetition,
    is_rtl_language,
    normalize_transcript_text,
)

logger = logging.getLogger(__name__)

# Friendly model aliases mapped to HuggingFace CTranslate2 repositories
MODEL_ALIASES: Dict[str, str] = {
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "medium": "Systran/faster-whisper-medium",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
    "tiny": "Systran/faster-whisper-tiny",
}

DEFAULT_MODEL = "large-v3-turbo"
# Lower than Silero's 0.5 default so noisy/distant lecture mics (e.g. -31 dBFS HVAC hum)
# do not silently drop quiet Persian speech while pure silence is still filtered.
DEFAULT_VAD_THRESHOLD = 0.15


class TranscriptionCancelledError(Exception):
    """Raised when the user cancels transcription."""


@dataclass
class ChunkTranscriptionResult:
    """Result from transcribing a single audio chunk."""

    segments: List[Dict[str, Any]]
    detected_language: Optional[str]
    language_probability: Optional[float]
    elapsed_seconds: float


def resolve_model_id(model_name: str) -> str:
    """Resolve short aliases like 'large-v3-turbo' to the HuggingFace repo ID."""
    cleaned = model_name.strip()
    if Path(cleaned).exists():
        return str(Path(cleaned).resolve())
    return MODEL_ALIASES.get(cleaned.lower(), cleaned)


def is_model_cached_locally(model_id: str) -> bool:
    """Check whether a HuggingFace CT2 model repo already has its snapshot cached locally."""
    p = Path(model_id)
    if p.is_dir() and (p / "model.bin").exists():
        return True

    hub_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if "HUGGINGFACE_HUB_CACHE" in os.environ:
        hub_dir = Path(os.environ["HUGGINGFACE_HUB_CACHE"])
    if "HF_HUB_CACHE" in os.environ:
        hub_dir = Path(os.environ["HF_HUB_CACHE"])
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not repo_dir.exists():
        return False
    for snap in repo_dir.iterdir():
        if snap.is_dir() and (snap / "model.bin").exists() and (snap / "config.json").exists():
            return True
    return False


def detect_default_device() -> Tuple[str, str]:
    """Select CUDA float16 if available, else CPU int8."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def default_cpu_threads() -> int:
    """Choose a balanced default thread count for CPU inference.

    On hybrid Intel CPUs (e.g. P+E cores), using 4 threads often outperforms
    saturating all cores due to reduced synchronization overhead.
    """
    logical = os.cpu_count() or 4
    if logical >= 8:
        return 4
    return max(1, logical - 1 if logical >= 4 else logical)


class WhisperASREngine:
    """Lifecycle-managed faster-whisper engine with offline cache preference."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        compute_type: str = "auto",
        cpu_threads: Optional[int] = None,
        beam_size: int = 1,
        vad_filter: bool = True,
        vad_min_silence_ms: int = 500,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        word_timestamps: bool = False,
        task: str = "transcribe",
    ):
        self.requested_model = model_name
        self.model_id = resolve_model_id(model_name)

        auto_dev, auto_ct = detect_default_device()
        self.device = auto_dev if device == "auto" else device
        if compute_type == "auto":
            self.compute_type = auto_ct if self.device == auto_dev else ("float16" if self.device == "cuda" else "int8")
        else:
            self.compute_type = compute_type

        self.cpu_threads = cpu_threads if cpu_threads is not None else default_cpu_threads()
        self.beam_size = max(1, int(beam_size))
        self.vad_filter = bool(vad_filter)
        self.vad_min_silence_ms = max(100, int(vad_min_silence_ms))
        thr = float(vad_threshold)
        if not math.isfinite(thr) or thr < 0.0 or thr > 1.0:
            raise ValueError(f"vad_threshold must be a finite number in [0.0, 1.0], got {vad_threshold!r}")
        self.vad_threshold = thr
        self.word_timestamps = bool(word_timestamps)
        self.task = task
        self._model = None

    def load(self, log_fn: Optional[Callable[[str], None]] = None) -> None:
        """Load the WhisperModel, preferring local cache to work offline without network calls."""
        if self._model is not None:
            return

        from faster_whisper import WhisperModel

        cached = is_model_cached_locally(self.model_id)
        msg = (
            f"Loading model '{self.model_id}' "
            f"(device={self.device}, compute={self.compute_type}, threads={self.cpu_threads}, "
            f"offline_cache={cached})..."
        )
        if log_fn:
            logger.debug(msg)
            log_fn(msg)
        else:
            logger.info(msg)

        t0 = time.time()
        try:
            self._model = WhisperModel(
                model_size_or_path=self.model_id,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads if self.device == "cpu" else 0,
                num_workers=1,
                local_files_only=cached,
            )
        except Exception as exc:
            if cached:
                logger.warning("Local cache load failed (%s); retrying with network allowed...", exc)
                self._model = WhisperModel(
                    model_size_or_path=self.model_id,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads if self.device == "cpu" else 0,
                    num_workers=1,
                    local_files_only=False,
                )
            else:
                raise

        done_msg = f"Model loaded in {time.time() - t0:.2f}s."
        if log_fn:
            logger.debug(done_msg)
            log_fn(done_msg)
        else:
            logger.info(done_msg)

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        chunk_start_seconds: float,
        chunk_end_seconds: float,
        language: Optional[str] = "fa",
        initial_prompt: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        on_segment: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> ChunkTranscriptionResult:
        """Transcribe one mono 16kHz float32 chunk and return offset-adjusted segments."""
        self.load()
        assert self._model is not None

        if cancel_event and cancel_event.is_set():
            raise TranscriptionCancelledError("Transcription cancelled by user.")

        t0 = time.time()
        lang_arg = None if (not language or language.lower() == "auto") else language.strip()
        prompt_arg = initial_prompt.strip() if (initial_prompt and initial_prompt.strip()) else None

        # Guardrail warning: pure Latin prompts with Persian/RTL audio can cause Whisper
        # large-v3-turbo to jump timestamps and silently drop tens of seconds of speech.
        if (
            prompt_arg
            and lang_arg
            and is_rtl_language(lang_arg)
            and _LATIN_CHAR_RE.search(prompt_arg)
            and not _RTL_CHAR_RE.search(prompt_arg)
        ):
            logger.warning(
                "Prompt contains only Latin text while language='%s'. "
                "This can cause Whisper large-v3-turbo to skip speech; prepend a short sentence in '%s' or leave prompt empty.",
                lang_arg,
                lang_arg,
            )

        vad_params = {
            "min_silence_duration_ms": self.vad_min_silence_ms,
            "speech_pad_ms": 350,
            "threshold": self.vad_threshold,
        }

        out_segments, info = self._decode_slice(
            audio=audio,
            slice_start_seconds=chunk_start_seconds,
            slice_end_seconds=chunk_end_seconds,
            lang_arg=lang_arg,
            prompt_arg=prompt_arg,
            vad_params=vad_params,
            cancel_event=cancel_event,
            on_segment=on_segment,
        )

        # Recover large unexpected timestamp jumps caused by Whisper large-v3-turbo's
        # single-timestamp-ending seek bug (e.g. skipping 25-30s of continuous speech).
        gaps = self._find_speech_gaps(
            audio=audio,
            segments=out_segments,
            chunk_start_seconds=chunk_start_seconds,
            chunk_end_seconds=chunk_end_seconds,
            vad_params=vad_params,
        )
        if gaps:
            recovered: List[Dict[str, Any]] = []
            for g_start, g_end in gaps:
                if cancel_event and cancel_event.is_set():
                    raise TranscriptionCancelledError("Transcription cancelled by user.")
                s0 = max(0, int(round((g_start - chunk_start_seconds) * 16000)))
                s1 = min(len(audio), int(round((g_end - chunk_start_seconds) * 16000)))
                if s1 - s0 < 16000:
                    continue
                logger.info(
                    "Retrying %.1fs untranscribed speech gap [%.2f -> %.2f]s",
                    g_end - g_start,
                    g_start,
                    g_end,
                )
                gap_segs, _ = self._decode_slice(
                    audio=audio[s0:s1],
                    slice_start_seconds=g_start,
                    slice_end_seconds=g_end,
                    lang_arg=lang_arg,
                    prompt_arg=prompt_arg,
                    vad_params=vad_params,
                    cancel_event=cancel_event,
                    on_segment=on_segment,
                    repetition_penalty=1.1,
                )
                recovered.extend(gap_segs)
            if recovered:
                out_segments.extend(recovered)
                out_segments.sort(key=lambda seg: (seg["start"], seg["end"]))

        elapsed = time.time() - t0
        return ChunkTranscriptionResult(
            segments=out_segments,
            detected_language=getattr(info, "language", lang_arg),
            language_probability=(
                round(float(getattr(info, "language_probability", 0.0)), 4)
                if getattr(info, "language_probability", None) is not None
                else None
            ),
            elapsed_seconds=elapsed,
        )

    def _find_speech_gaps(
        self,
        *,
        audio: np.ndarray,
        segments: List[Dict[str, Any]],
        chunk_start_seconds: float,
        chunk_end_seconds: float,
        vad_params: Dict[str, Any],
        min_gap_seconds: float = 8.0,
        min_speech_seconds: float = 2.0,
        max_gaps: int = 4,
    ) -> List[Tuple[float, float]]:
        """Locate large untranscribed spans that actually contain speech (to recover Whisper seek skips)."""
        if len(audio) < int(min_gap_seconds * 16000):
            return []

        raw_gaps: List[Tuple[float, float]] = []
        if not segments:
            if chunk_end_seconds - chunk_start_seconds >= min_gap_seconds:
                raw_gaps.append((chunk_start_seconds, chunk_end_seconds))
        else:
            if segments[0]["start"] - chunk_start_seconds >= min_gap_seconds:
                raw_gaps.append((chunk_start_seconds, segments[0]["start"]))
            for prev_s, next_s in zip(segments, segments[1:]):
                if next_s["start"] - prev_s["end"] >= min_gap_seconds:
                    raw_gaps.append((prev_s["end"], next_s["start"]))
            if chunk_end_seconds - segments[-1]["end"] >= min_gap_seconds:
                raw_gaps.append((segments[-1]["end"], chunk_end_seconds))

        if not raw_gaps:
            return []

        # Inspect longest gaps first so big seek-skips are never crowded out by shorter noise gaps.
        raw_gaps.sort(key=lambda g: g[1] - g[0], reverse=True)

        speech_gaps: List[Tuple[float, float]] = []
        for g_start, g_end in raw_gaps:
            if len(speech_gaps) >= max_gaps:
                break
            gap_dur = g_end - g_start
            s0 = max(0, int(round((g_start - chunk_start_seconds) * 16000)))
            s1 = min(len(audio), int(round((g_end - chunk_start_seconds) * 16000)))
            gap_audio = audio[s0:s1]
            if len(gap_audio) == 0:
                continue
            native_rms = cpp_rms_float32(gap_audio)
            rms = native_rms if native_rms is not None else float(np.sqrt(np.mean(gap_audio * gap_audio)))
            if rms < 0.001:
                continue
            if self.vad_filter:
                try:
                    from faster_whisper.vad import VadOptions, get_speech_timestamps

                    ts = get_speech_timestamps(gap_audio, VadOptions(**vad_params))
                    speech_dur = sum((t["end"] - t["start"]) / 16000.0 for t in ts)
                    # Require both absolute duration and >=20% ratio so steady -31 dBFS hum
                    # (~17% false positives at thr=0.15) does not trigger costly re-decodes.
                    if speech_dur < min_speech_seconds or (gap_dur > 0 and (speech_dur / gap_dur) < 0.20):
                        continue
                except Exception as exc:
                    logger.debug("VAD gap check skipped (%s); falling back to RMS check.", exc)
                    if rms < 0.003:
                        continue
            elif rms < 0.003:
                continue
            speech_gaps.append((g_start, g_end))
        speech_gaps.sort(key=lambda g: g[0])
        return speech_gaps

    def _decode_slice(
        self,
        *,
        audio: np.ndarray,
        slice_start_seconds: float,
        slice_end_seconds: float,
        lang_arg: Optional[str],
        prompt_arg: Optional[str],
        vad_params: Dict[str, Any],
        cancel_event: Optional[threading.Event],
        on_segment: Optional[Callable[[Dict[str, Any]], None]],
        repetition_penalty: float = 1.0,
    ) -> Tuple[List[Dict[str, Any]], Any]:
        assert self._model is not None
        transcribe_kwargs: Dict[str, Any] = dict(
            language=lang_arg,
            task=self.task,
            beam_size=self.beam_size,
            temperature=(0.0, 0.2, 0.4, 0.6),
            word_timestamps=self.word_timestamps,
            vad_filter=self.vad_filter,
            vad_parameters=vad_params,
            initial_prompt=prompt_arg,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
        )
        if repetition_penalty != 1.0:
            transcribe_kwargs["repetition_penalty"] = repetition_penalty
        segments_iter, info = self._model.transcribe(audio, **transcribe_kwargs)

        out_segments: List[Dict[str, Any]] = []
        for s in segments_iter:
            if cancel_event and cancel_event.is_set():
                raise TranscriptionCancelledError("Transcription cancelled by user.")

            text = collapse_inline_repetition(normalize_transcript_text(getattr(s, "text", "")))
            if not text:
                continue

            abs_start = min(slice_end_seconds, max(slice_start_seconds, slice_start_seconds + float(s.start)))
            abs_end = min(slice_end_seconds, max(abs_start, slice_start_seconds + float(s.end)))
            if abs_end <= abs_start:
                abs_end = min(slice_end_seconds, abs_start + 0.05)

            seg_dict: Dict[str, Any] = {
                "start": round(abs_start, 3),
                "end": round(abs_end, 3),
                "text": text,
                "avg_logprob": round(float(getattr(s, "avg_logprob", 0.0)), 4),
                "no_speech_prob": round(float(getattr(s, "no_speech_prob", 0.0)), 4),
            }
            if self.word_timestamps and getattr(s, "words", None):
                seg_dict["words"] = [
                    {
                        "word": w.word,
                        "start": round(min(slice_end_seconds, max(slice_start_seconds, slice_start_seconds + float(w.start))), 3),
                        "end": round(min(slice_end_seconds, max(slice_start_seconds, slice_start_seconds + float(w.end))), 3),
                        "probability": round(float(getattr(w, "probability", 1.0)), 4),
                    }
                    for w in s.words
                ]

            out_segments.append(seg_dict)
            if on_segment:
                on_segment(seg_dict)
        return out_segments, info
