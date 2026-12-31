"""LLM-based audio transcription engine supporting Gemini 4 Neon (high) and OpenAI-compatible APIs."""

from __future__ import annotations

import base64
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .engine import ChunkTranscriptionResult, TranscriptionCancelledError
from .llm_review import (
    LLMCancelledError,
    LLMConfig,
    LLMError,
    _extract_gemini_text,
    call_openai_compat_chat,
    call_with_retry,
    make_gemini_client,
    parse_json_object,
    redact_secret,
    resolve_api_key,
)
from .paragraphs import collapse_inline_repetition, normalize_transcript_text

logger = logging.getLogger(__name__)

MIME_BY_FORMAT: Dict[str, str] = {
    "mp3": "audio/mp3",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "m4a": "audio/m4a",
    "aac": "audio/aac",
}

TRANSCRIBE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "detected_language": {"type": "string"},
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "text": {"type": "string"},
                },
                "required": ["start", "end", "text"],
            },
        },
    },
    "required": ["detected_language", "segments"],
}

_ABBREV_END_RE = re.compile(
    r"(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|Fig|Eq|Ref|vs|etc|e\.g|i\.e|al|No|Vol|pp|p|[A-Z])\.$",
    re.IGNORECASE,
)

TRANSCRIBE_SYSTEM_INSTRUCTION = (
    "You are an expert verbatim speech-to-text transcriber specializing in bilingual Persian (Farsi) "
    "and English technical/academic audio (university lectures, science, biotechnology, engineering, "
    "medicine, and screen recordings).\n\n"
    "Rules:\n"
    "1. Transcribe ALL spoken content faithfully in the speaker's original language(s). Do NOT summarize, "
    "skip sections, or translate.\n"
    "2. Bilingual code-switching: When a speaker talks in Persian and uses English technical terms, "
    "acronyms, formulas, product names, or phrases (e.g., HPLC, PCR, qPCR, NGS, DNA, RNA, IVD, ELISA, "
    "lateral flow, strand displacement, antibody, breast cancer, AgNPs, drug discovery, Capillary "
    "Electrophoresis), write Persian in natural Persian script (UTF-8 with proper half-spaces/ZWNJ) "
    "and write the English technical terms in accurate standard English (Latin) spelling.\n"
    "3. Ensure every written sentence makes clear semantic sense within the topic and surrounding speech. "
    "Fix obvious phonetic mishearings of domain terms based on the audio and context.\n"
    "4. Split output into readable sentence-level segments with timestamps (`start`, `end`) in seconds "
    "relative to the START of this audio clip (starting at 0.0).\n"
    "5. If the clip contains only silence or noise with no intelligible speech, return an empty "
    "`segments` list.\n"
    "6. Respond ONLY with valid JSON matching:\n"
    '{"detected_language": "fa", "segments": [{"start": 0.0, "end": 4.5, "text": "..."}]}'
)


def _mime_for_path(audio_path: Path) -> str:
    ext = audio_path.suffix.lower().lstrip(".")
    return MIME_BY_FORMAT.get(ext, "audio/mp3")


def _encode_numpy_to_audio_file(
    audio: np.ndarray,
    sample_rate: int,
    out_path: Path,
    *,
    audio_format: str = "mp3",
    bitrate_kbps: int = 48,
) -> Path:
    """Encode a mono float32 numpy audio array to a compact audio file via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise LLMError("ffmpeg is required to encode audio chunks for LLM transcription.")
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2").tobytes()

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "s16le", "-ar", str(int(sample_rate)), "-ac", "1", "-i", "pipe:0",
    ]
    fmt = audio_format.lower()
    if fmt == "mp3":
        cmd.extend(["-c:a", "libmp3lame", "-b:a", f"{int(bitrate_kbps)}k"])
    elif fmt == "ogg":
        cmd.extend(["-c:a", "libopus", "-b:a", f"{int(bitrate_kbps)}k", "-application", "voip"])
    elif fmt == "flac":
        cmd.extend(["-c:a", "flac", "-compression_level", "5"])
    elif fmt == "wav":
        cmd.extend(["-c:a", "pcm_s16le"])
    else:
        raise LLMError(f"Unsupported audio format for LLM encoding: {audio_format}")
    cmd.append(str(out_path))

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    res = subprocess.run(
        cmd,
        input=pcm,
        capture_output=True,
        creationflags=creationflags,
        timeout=120,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise LLMError(f"Failed encoding audio chunk to {fmt}: {err or res.returncode}")
    return out_path


def _split_plain_text_into_segments(
    text: str,
    chunk_start_seconds: float,
    chunk_end_seconds: float,
) -> List[Dict[str, Any]]:
    cleaned = normalize_transcript_text(text)
    if not cleaned:
        return []
    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?؟؛])\s+", cleaned) if p.strip()]
    parts: List[str] = []
    for part in raw_parts:
        if parts and parts[-1].endswith(".") and _ABBREV_END_RE.search(parts[-1]):
            parts[-1] = f"{parts[-1]} {part}"
        else:
            parts.append(part)
    if not parts:
        parts = [cleaned]
    dur = max(0.05, chunk_end_seconds - chunk_start_seconds)
    total_chars = max(1, sum(len(p) for p in parts))
    out: List[Dict[str, Any]] = []
    cursor = chunk_start_seconds
    for i, part in enumerate(parts):
        frac = len(part) / float(total_chars)
        seg_end = chunk_end_seconds if i == len(parts) - 1 else min(chunk_end_seconds, max(cursor + 0.05, cursor + dur * frac))
        out.append({
            "start": round(cursor, 3),
            "end": round(seg_end, 3),
            "text": collapse_inline_repetition(part),
            "avg_logprob": 0.0,
            "no_speech_prob": 0.0,
        })
        cursor = seg_end
    return out


def parse_transcription_segments(
    parsed: Dict[str, Any],
    *,
    chunk_start_seconds: float,
    chunk_end_seconds: float,
    fallback_language: Optional[str] = "fa",
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Validate and offset-adjust LLM transcription JSON into canonical segment dicts."""
    chunk_dur = max(0.05, chunk_end_seconds - chunk_start_seconds)
    det_lang_raw = parsed.get("detected_language")
    det_lang = str(det_lang_raw).strip() if isinstance(det_lang_raw, str) and det_lang_raw.strip() else fallback_language

    raw_segs = parsed.get("segments")
    if raw_segs is None and isinstance(parsed.get("text"), str):
        logger.warning("LLM transcription JSON returned plain 'text' without 'segments'; synthesizing proportional timestamps.")
        return _split_plain_text_into_segments(parsed["text"], chunk_start_seconds, chunk_end_seconds), det_lang

    if not isinstance(raw_segs, list):
        raise LLMError("LLM transcription JSON missing 'segments' list.")

    out: List[Dict[str, Any]] = []
    prev_rel_start = 0.0
    for item in raw_segs:
        if not isinstance(item, dict):
            continue
        raw_text = item.get("text")
        if not isinstance(raw_text, str):
            continue
        text = collapse_inline_repetition(normalize_transcript_text(raw_text))
        if not text:
            continue

        rel_start_raw = item.get("start", prev_rel_start)
        rel_end_raw = item.get("end", None)
        try:
            rel_start = float(rel_start_raw)
            if not math.isfinite(rel_start):
                rel_start = prev_rel_start
        except (TypeError, ValueError):
            rel_start = prev_rel_start
        rel_start = min(chunk_dur, max(0.0, rel_start))

        if rel_end_raw is not None:
            try:
                rel_end = float(rel_end_raw)
                if not math.isfinite(rel_end):
                    rel_end = min(chunk_dur, rel_start + 2.0)
            except (TypeError, ValueError):
                rel_end = min(chunk_dur, rel_start + 2.0)
        else:
            rel_end = min(chunk_dur, rel_start + 2.0)

        rel_end = min(chunk_dur, max(rel_start, rel_end))
        if rel_end <= rel_start:
            rel_end = min(chunk_dur, rel_start + 0.05)

        abs_start = round(chunk_start_seconds + rel_start, 3)
        abs_end = round(min(chunk_end_seconds, max(abs_start, chunk_start_seconds + rel_end)), 3)
        if abs_end < abs_start:
            abs_end = abs_start

        out.append({
            "start": abs_start,
            "end": abs_end,
            "text": text,
            "avg_logprob": 0.0,
            "no_speech_prob": 0.0,
        })
        prev_rel_start = rel_start

    out.sort(key=lambda s: (s["start"], s["end"]))
    return out, det_lang


def _build_transcribe_prompt(
    *,
    chunk_duration: float,
    language: Optional[str],
    initial_prompt: Optional[str],
    previous_context: Optional[str] = None,
) -> str:
    lines = [
        f"Transcribe this audio clip (duration: {chunk_duration:.2f} seconds).",
        f"Expected language: {language or 'auto-detect (likely Persian/Farsi with embedded English technical terms)'}.",
    ]
    if initial_prompt and initial_prompt.strip():
        lines.append(f"Glossary / domain context: {initial_prompt.strip()}")
    if previous_context and previous_context.strip():
        lines.append(f"Previous clip ending (for terminology continuity only; DO NOT repeat): {previous_context.strip()[-400:]}")
    lines.append(
        'Return ONLY valid JSON: {"detected_language": "...", "segments": [{"start": 0.0, "end": 4.2, "text": "..."}]}'
    )
    return "\n".join(lines)


def _file_state_name(file_obj: Any) -> str:
    state = getattr(file_obj, "state", None)
    if state is None:
        return ""
    name = getattr(state, "name", None)
    if isinstance(name, str):
        return name.upper()
    return str(state).upper().rsplit(".", 1)[-1]


def _wait_for_uploaded_file_active(
    client: Any,
    uploaded_file: Any,
    *,
    timeout_seconds: float = 180.0,
    cancel_event: Optional[threading.Event] = None,
) -> Any:
    """Poll Gemini Files API until an uploaded audio file leaves PROCESSING state."""
    state = _file_state_name(uploaded_file)
    if state in ("", "ACTIVE"):
        return uploaded_file
    if state == "FAILED":
        raise LLMError(f"Gemini Files API failed processing uploaded audio '{getattr(uploaded_file, 'name', '')}'.")
    fname = getattr(uploaded_file, "name", None)
    if not fname or not hasattr(client, "files") or not hasattr(client.files, "get"):
        return uploaded_file
    deadline = time.monotonic() + max(5.0, float(timeout_seconds))
    current = uploaded_file
    while state == "PROCESSING":
        if cancel_event and cancel_event.is_set():
            raise LLMCancelledError("Audio upload processing cancelled by user.")
        if time.monotonic() >= deadline:
            raise LLMError(f"Timed out waiting for Gemini Files API to activate '{fname}'.")
        if cancel_event:
            if cancel_event.wait(1.0):
                raise LLMCancelledError("Audio upload processing cancelled by user.")
        else:
            time.sleep(1.0)
        current = client.files.get(name=fname)
        state = _file_state_name(current)
        if state == "FAILED":
            raise LLMError(f"Gemini Files API failed processing uploaded audio '{fname}'.")
    return current


def _call_gemini_audio(
    *,
    client: Any,
    audio_path: Path,
    model: str,
    thinking_level: str,
    system_instruction: str,
    prompt_text: str,
    inline_max_bytes: int,
    timeout_seconds: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    secret: Optional[str] = None,
) -> str:
    """Send an audio file to Gemini via google-genai SDK (Interactions API preferred)."""
    mime_type = _mime_for_path(audio_path)
    file_size = audio_path.stat().st_size
    uploaded_file: Any = None
    inline_bytes: Optional[bytes] = None
    try:
        if file_size <= inline_max_bytes:
            inline_bytes = audio_path.read_bytes()
            audio_b64 = base64.b64encode(inline_bytes).decode("ascii")
            audio_item: Dict[str, Any] = {
                "type": "audio",
                "data": audio_b64,
                "mime_type": mime_type,
            }
            use_upload = False
        else:
            uploaded_file = client.files.upload(file=str(audio_path))
            uploaded_file = _wait_for_uploaded_file_active(
                client,
                uploaded_file,
                timeout_seconds=timeout_seconds or 180.0,
                cancel_event=cancel_event,
            )
            uri = getattr(uploaded_file, "uri", None)
            if not uri:
                raise LLMError(f"Gemini Files API upload returned no URI for {audio_path.name}.")
            audio_item = {
                "type": "audio",
                "uri": uri,
                "mime_type": getattr(uploaded_file, "mime_type", None) or mime_type,
            }
            use_upload = True

        ml = model.lower()
        if hasattr(client, "interactions") and hasattr(client.interactions, "create"):
            gen_cfg: Dict[str, Any] = {}
            if ml.startswith(("gemini-4", "gemini-3.8", "gemini-3.5-flash")):
                gen_cfg["thinking_level"] = thinking_level
            elif "transcribe" not in ml:
                gen_cfg["temperature"] = 0.1
            create_kwargs: Dict[str, Any] = {
                "model": model,
                "input": [audio_item, {"type": "text", "text": prompt_text}],
                "system_instruction": system_instruction,
                "store": False,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": TRANSCRIBE_JSON_SCHEMA,
                },
            }
            if timeout_seconds is not None and math.isfinite(timeout_seconds) and timeout_seconds > 0:
                create_kwargs["timeout"] = float(timeout_seconds)
            if gen_cfg:
                create_kwargs["generation_config"] = gen_cfg
            try:
                interaction = client.interactions.create(**create_kwargs)
                return _extract_gemini_text(interaction)
            except TypeError as exc:
                logger.debug("Interactions audio call rejected kwargs (%s); falling back to generate_content.", exc)

        from google.genai import types

        if use_upload and uploaded_file is not None:
            audio_part = types.Part.from_uri(
                file_uri=getattr(uploaded_file, "uri"),
                mime_type=getattr(uploaded_file, "mime_type", None) or mime_type,
            )
        else:
            raw_for_part = inline_bytes if inline_bytes is not None else audio_path.read_bytes()
            audio_part = types.Part.from_bytes(data=raw_for_part, mime_type=mime_type)

        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
        }
        if ml.startswith(("gemini-4", "gemini-3.8", "gemini-3.5-flash")):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        elif "transcribe" not in ml:
            cfg_kwargs["temperature"] = 0.1
        resp = client.models.generate_content(
            model=model,
            contents=[audio_part, prompt_text],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        return _extract_gemini_text(resp)
    finally:
        if uploaded_file is not None:
            fname = getattr(uploaded_file, "name", None)
            if fname:
                try:
                    client.files.delete(name=fname)
                except Exception as exc:
                    logger.warning(
                        "Failed deleting temporary uploaded Gemini file %s: %s",
                        fname,
                        redact_secret(str(exc), secret),
                    )


def _call_openai_compat_audio(
    *,
    base_url: str,
    api_key: str,
    model: str,
    audio_path: Path,
    system_instruction: str,
    prompt_text: str,
    timeout_seconds: float,
) -> str:
    fmt = audio_path.suffix.lower().lstrip(".") or "mp3"
    if fmt == "ogg":
        fmt = "ogg"
    elif fmt not in ("wav", "mp3", "flac", "aac", "m4a"):
        fmt = "mp3"
    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    messages = [
        {"role": "system", "content": system_instruction},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": fmt}},
            ],
        },
    ]
    return call_openai_compat_chat(
        base_url=base_url,
        api_key=api_key,
        model=model,
        messages=messages,
        temperature=0.1,
        timeout_seconds=timeout_seconds,
    )


class LLMASREngine:
    """Lifecycle-managed LLM audio transcription engine (Gemini 4 Neon / OpenAI-compatible)."""

    def __init__(
        self,
        llm_config: LLMConfig,
        *,
        client: Any = None,
        transcribe_json_fn: Optional[Callable[[Path, str, str], Dict[str, Any]]] = None,
    ) -> None:
        self.config = llm_config
        is_stt_only = "transcribe" in llm_config.model.lower()
        self.model_id = (
            f"{llm_config.provider}:{llm_config.model}"
            if llm_config.provider.lower() != "gemini"
            else (llm_config.model if is_stt_only else f"{llm_config.model} ({llm_config.thinking_level})")
        )
        self._client = client
        self._transcribe_json_fn = transcribe_json_fn
        self._loaded = False

    def load(self, log_fn: Optional[Callable[[str], None]] = None) -> None:
        if self._loaded:
            return
        if self._transcribe_json_fn is None:
            self.config.validate(require_api_key=True)
            if self.config.provider.strip().lower() == "gemini" and self._client is None:
                api_key = resolve_api_key(self.config.provider, self.config.api_key) or ""
                msg = f"Initializing Gemini client for model '{self.config.model}' (thinking={self.config.thinking_level})..."
                if log_fn:
                    log_fn(msg)
                else:
                    logger.info(msg)
                self._client = make_gemini_client(api_key, timeout_seconds=self.config.timeout_seconds)
        self._loaded = True

    def transcribe_audio_file(
        self,
        audio_path: Path,
        chunk_start_seconds: float,
        chunk_end_seconds: float,
        *,
        language: Optional[str] = "fa",
        initial_prompt: Optional[str] = None,
        previous_context: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        on_segment: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> ChunkTranscriptionResult:
        """Transcribe a compressed audio chunk file via LLM and return offset-adjusted segments."""
        self.load()
        if cancel_event and cancel_event.is_set():
            raise TranscriptionCancelledError("Transcription cancelled by user.")

        t0 = time.time()
        chunk_dur = max(0.05, chunk_end_seconds - chunk_start_seconds)
        prompt_text = _build_transcribe_prompt(
            chunk_duration=chunk_dur,
            language=language,
            initial_prompt=initial_prompt,
            previous_context=previous_context,
        )

        if self._transcribe_json_fn is not None:
            try:
                parsed = self._transcribe_json_fn(audio_path, TRANSCRIBE_SYSTEM_INSTRUCTION, prompt_text)
            except LLMCancelledError as exc:
                raise TranscriptionCancelledError(str(exc)) from exc
        else:
            api_key = resolve_api_key(self.config.provider, self.config.api_key) or ""
            prov = self.config.provider.strip().lower()

            def _do() -> Dict[str, Any]:
                if prov == "gemini":
                    raw = _call_gemini_audio(
                        client=self._client,
                        audio_path=audio_path,
                        model=self.config.model,
                        thinking_level=self.config.thinking_level,
                        system_instruction=TRANSCRIBE_SYSTEM_INSTRUCTION,
                        prompt_text=prompt_text,
                        inline_max_bytes=self.config.inline_max_bytes,
                        timeout_seconds=self.config.timeout_seconds,
                        cancel_event=cancel_event,
                        secret=api_key,
                    )
                else:
                    raw = _call_openai_compat_audio(
                        base_url=self.config.effective_base_url(),
                        api_key=api_key,
                        model=self.config.model,
                        audio_path=audio_path,
                        system_instruction=TRANSCRIBE_SYSTEM_INSTRUCTION,
                        prompt_text=prompt_text,
                        timeout_seconds=self.config.timeout_seconds,
                    )
                return parse_json_object(raw)

            try:
                parsed = call_with_retry(
                    _do,
                    max_retries=self.config.max_retries,
                    cancel_event=cancel_event,
                    secret=api_key,
                    label=f"LLM transcribe {audio_path.name} ({self.config.model})",
                )
            except LLMCancelledError as exc:
                raise TranscriptionCancelledError(str(exc)) from exc

        segments, det_lang = parse_transcription_segments(
            parsed,
            chunk_start_seconds=chunk_start_seconds,
            chunk_end_seconds=chunk_end_seconds,
            fallback_language=language,
        )
        if on_segment:
            for seg in segments:
                on_segment(seg)

        return ChunkTranscriptionResult(
            segments=segments,
            detected_language=det_lang,
            language_probability=1.0 if det_lang else None,
            elapsed_seconds=time.time() - t0,
        )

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
        """Fallback adapter allowing LLMASREngine to accept raw 16kHz float32 numpy chunks."""
        self.load()
        if cancel_event and cancel_event.is_set():
            raise TranscriptionCancelledError("Transcription cancelled by user.")
        fmt = self.config.audio_format.lower()
        with tempfile.TemporaryDirectory(prefix="vst_llm_chunk_") as td:
            tmp_audio = Path(td) / f"chunk.{fmt}"
            _encode_numpy_to_audio_file(
                audio,
                16000,
                tmp_audio,
                audio_format=fmt,
                bitrate_kbps=self.config.audio_bitrate_kbps,
            )
            return self.transcribe_audio_file(
                tmp_audio,
                chunk_start_seconds,
                chunk_end_seconds,
                language=language,
                initial_prompt=initial_prompt,
                cancel_event=cancel_event,
                on_segment=on_segment,
            )
