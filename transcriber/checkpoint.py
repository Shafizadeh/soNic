"""Atomic chunk-level checkpointing and resume support for large recordings."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import uuid

logger = logging.getLogger(__name__)

CHECKPOINT_VERSION = 1


def _sha256_text(text: Optional[str]) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def build_fingerprint(
    source_path: Path,
    file_size: int,
    mtime_ns: int,
    model_name: str,
    language: Optional[str],
    initial_prompt: Optional[str],
    chunk_seconds: float,
    start_seconds: float = 0.0,
    max_seconds: Optional[float] = None,
    task: str = "transcribe",
    beam_size: int = 1,
    vad_filter: bool = True,
    vad_min_silence_ms: int = 500,
    vad_threshold: float = 0.15,
    word_timestamps: bool = False,
    search_window_seconds: float = 20.0,
    engine_mode: str = "local",
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
    thinking_level: Optional[str] = None,
    llm_review_enabled: bool = False,
    llm_review_model: Optional[str] = None,
    llm_review_thinking_level: Optional[str] = None,
    tinyasr_use_para: Optional[bool] = None,
    tinyasr_use_lid: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build a deterministic fingerprint identifying a transcription configuration (never includes secrets)."""
    fp: Dict[str, Any] = {
        "file_name": source_path.name,
        "file_path": str(source_path.resolve()),
        "file_size": int(file_size),
        "mtime_ns": int(mtime_ns),
        "model_name": str(model_name),
        "language": language or "auto",
        "prompt_hash": _sha256_text(initial_prompt),
        "chunk_seconds": round(float(chunk_seconds), 3),
        "search_window_seconds": round(float(search_window_seconds), 3),
        "start_seconds": round(float(start_seconds), 3),
        "max_seconds": round(float(max_seconds), 3) if max_seconds is not None else None,
        "task": str(task),
        "beam_size": int(beam_size),
        "vad_filter": bool(vad_filter),
        "vad_min_silence_ms": int(vad_min_silence_ms),
        "vad_threshold": round(float(vad_threshold), 3),
        "word_timestamps": bool(word_timestamps),
        "engine_mode": str(engine_mode),
        "llm_provider": llm_provider or "",
        "llm_model": llm_model or "",
        "thinking_level": thinking_level or "",
        "llm_review_enabled": bool(llm_review_enabled),
        "llm_review_model": llm_review_model or "",
        "llm_review_thinking_level": llm_review_thinking_level or "",
    }
    if tinyasr_use_para is not None:
        fp["tinyasr_use_para"] = bool(tinyasr_use_para)
    if tinyasr_use_lid is not None:
        fp["tinyasr_use_lid"] = bool(tinyasr_use_lid)
    return fp


def checkpoint_path_for(source_path: Path, checkpoint_dir: Path) -> Path:
    """Return a filesystem-safe, collision-resistant checkpoint path for a source file."""
    resolved = str(source_path.resolve())
    path_hash = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", source_path.stem).strip(" ._")
    if not safe_stem:
        safe_stem = "media"
    # Keep filename reasonably short even for very long Unicode names
    safe_stem = safe_stem[:60]
    return checkpoint_dir / f"{safe_stem}__{path_hash}.checkpoint.json"


def atomic_write_json(target_path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(
        f"{target_path.name}.tmp.{os.getpid()}_{uuid.uuid4().hex[:8]}"
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _require_finite_float(value: Any, field_name: str, *, allow_negative: bool = True) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not boolean")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be a finite number")
    if not allow_negative and num < 0.0:
        raise ValueError(f"{field_name} must be non-negative, got {num}")
    return num


def _require_int(value: Any, field_name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, not {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"Invalid {field_name} in checkpoint: {value}")
    return value


def _sanitize_optional_duration(value: Any, field_name: str, path: Path) -> Optional[float]:
    if value is None:
        return None
    try:
        return _require_finite_float(value, field_name, allow_negative=False)
    except (TypeError, ValueError) as exc:
        logger.warning("Ignoring invalid %s in %s: %s", field_name, path, exc)
        return None


@dataclass
class ChunkRecord:
    """Persisted output for one processed audio chunk."""

    chunk_index: int
    start_sample: int
    end_sample: int
    sample_rate: int
    detected_language: Optional[str]
    language_probability: Optional[float]
    elapsed_seconds: float
    segments: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "sample_rate": self.sample_rate,
            "detected_language": self.detected_language,
            "language_probability": self.language_probability,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "segments": self.segments,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChunkRecord":
        if not isinstance(data, dict):
            raise ValueError("Chunk record must be a dict")
        raw_segs = data.get("segments", [])
        if not isinstance(raw_segs, list):
            raise ValueError("Chunk segments must be a list")
        validated_segs: List[Dict[str, Any]] = []
        for seg in raw_segs:
            if not isinstance(seg, dict) or "start" not in seg or "end" not in seg or "text" not in seg:
                raise ValueError("Invalid segment entry in checkpoint")
            start = _require_finite_float(seg["start"], "Segment timestamps", allow_negative=False)
            end = _require_finite_float(seg["end"], "Segment timestamps", allow_negative=False)
            if end < start:
                raise ValueError(f"Invalid segment timestamp bounds: start={start}, end={end}")
            if not isinstance(seg["text"], str):
                raise ValueError("Segment text must be a string")
            for opt_num in ("avg_logprob", "no_speech_prob"):
                if opt_num in seg and seg[opt_num] is not None:
                    _require_finite_float(seg[opt_num], opt_num, allow_negative=(opt_num == "avg_logprob"))
            if "words" in seg and seg["words"] is not None:
                raw_words = seg["words"]
                if not isinstance(raw_words, list):
                    raise ValueError("Segment words must be a list")
                for w in raw_words:
                    if not isinstance(w, dict) or "start" not in w or "end" not in w or "word" not in w:
                        raise ValueError("Invalid word entry in checkpoint segment")
                    if not isinstance(w["word"], str):
                        raise ValueError("Word text must be a string")
                    w_start = _require_finite_float(w["start"], "Word timestamps", allow_negative=False)
                    w_end = _require_finite_float(w["end"], "Word timestamps", allow_negative=False)
                    if w_end < w_start:
                        raise ValueError(f"Invalid word timestamp bounds: start={w_start}, end={w_end}")
                    if "probability" in w and w["probability"] is not None:
                        _require_finite_float(w["probability"], "word probability", allow_negative=False)
            validated_segs.append(seg)
        elapsed = _require_finite_float(data.get("elapsed_seconds", 0.0), "elapsed_seconds", allow_negative=False)
        sample_rate = _require_int(data.get("sample_rate", 16000), "sample_rate", min_value=1)
        lang_prob = data.get("language_probability")
        if lang_prob is not None:
            lang_prob = _require_finite_float(lang_prob, "language_probability")
        chunk_index = _require_int(data["chunk_index"], "chunk_index", min_value=0)
        start_sample = _require_int(data["start_sample"], "start_sample", min_value=0)
        end_sample = _require_int(data["end_sample"], "end_sample", min_value=start_sample)
        return cls(
            chunk_index=chunk_index,
            start_sample=start_sample,
            end_sample=end_sample,
            sample_rate=sample_rate,
            detected_language=data.get("detected_language"),
            language_probability=lang_prob,
            elapsed_seconds=elapsed,
            segments=validated_segs,
        )


@dataclass
class TranscriptCheckpoint:
    """Full checkpoint state for one media file."""

    fingerprint: Dict[str, Any]
    sample_rate: int = 16000
    duration_seconds: Optional[float] = None
    actual_duration_seconds: Optional[float] = None
    detected_language: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    completed: bool = False
    chunks: List[ChunkRecord] = field(default_factory=list)
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def next_chunk_index(self) -> int:
        return len(self.chunks)

    @property
    def last_end_sample(self) -> int:
        if not self.chunks:
            return 0
        return self.chunks[-1].end_sample

    def all_segments(self) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        for chunk in self.chunks:
            merged.extend(chunk.segments)
        return merged

    def total_elapsed_seconds(self) -> float:
        return sum(c.elapsed_seconds for c in self.chunks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": CHECKPOINT_VERSION,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "fingerprint": self.fingerprint,
            "sample_rate": self.sample_rate,
            "duration_seconds": self.duration_seconds,
            "actual_duration_seconds": self.actual_duration_seconds,
            "detected_language": self.detected_language,
            "warnings": self.warnings,
            "completed": self.completed,
            "chunks": [c.to_dict() for c in self.chunks],
        }

    def save(self, path: Path) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load_if_valid(
        cls,
        path: Path,
        expected_fingerprint: Dict[str, Any],
    ) -> Optional["TranscriptCheckpoint"]:
        """Load checkpoint if it exists, parses cleanly, matches fingerprint, and has contiguous chunks."""
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning("Ignoring unreadable checkpoint %s: %s", path, exc)
            return None

        if not isinstance(data, dict) or data.get("version") != CHECKPOINT_VERSION:
            logger.warning("Ignoring checkpoint %s due to version mismatch.", path)
            return None

        stored_fp = data.get("fingerprint")
        if stored_fp != expected_fingerprint:
            logger.info("Checkpoint %s fingerprint changed; starting fresh.", path)
            return None

        raw_chunks = data.get("chunks", [])
        if not isinstance(raw_chunks, list):
            logger.warning("Ignoring checkpoint %s: chunks field is not a list.", path)
            return None

        chunks: List[ChunkRecord] = []
        expected_start = 0
        for idx, rc in enumerate(raw_chunks):
            try:
                rec = ChunkRecord.from_dict(rc)
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Truncating corrupt chunk %d in %s: %s", idx, path, exc)
                break
            if rec.chunk_index != idx or rec.start_sample != expected_start or rec.end_sample <= rec.start_sample:
                logger.warning(
                    "Non-contiguous chunk %d in %s (got index=%d, start=%d, expected_start=%d, end=%d); truncating from here.",
                    idx,
                    path,
                    rec.chunk_index,
                    rec.start_sample,
                    expected_start,
                    rec.end_sample,
                )
                break
            chunks.append(rec)
            expected_start = rec.end_sample

        # Only treat as completed if no chunks were truncated
        completed = bool(data.get("completed", False)) and len(chunks) == len(raw_chunks)

        raw_warnings = data.get("warnings", [])
        warnings = [str(w) for w in raw_warnings] if isinstance(raw_warnings, list) else []

        raw_sr = data.get("sample_rate", 16000)
        try:
            sample_rate = _require_int(raw_sr, "sample_rate", min_value=1)
        except ValueError as exc:
            fallback_sr = chunks[0].sample_rate if chunks else 16000
            logger.warning("Invalid top-level sample_rate in %s (%s); using %d.", path, exc, fallback_sr)
            sample_rate = fallback_sr

        duration_seconds = _sanitize_optional_duration(data.get("duration_seconds"), "duration_seconds", path)
        actual_duration_seconds = _sanitize_optional_duration(
            data.get("actual_duration_seconds"), "actual_duration_seconds", path
        )

        return cls(
            fingerprint=stored_fp,
            sample_rate=sample_rate,
            duration_seconds=duration_seconds,
            actual_duration_seconds=actual_duration_seconds,
            detected_language=data.get("detected_language"),
            warnings=warnings,
            completed=completed,
            chunks=chunks,
            updated_at=str(data.get("updated_at", "")),
        )
