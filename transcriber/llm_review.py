"""Contextual LLM sentence verification and repair with bilingual Persian/English awareness."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import logging
import math
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

from .paragraphs import normalize_transcript_text

logger = logging.getLogger(__name__)

DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_LLM_MODEL = "gemini-4-neon"
DEFAULT_THINKING_LEVEL = "high"
VALID_THINKING_LEVELS = ("low", "medium", "high", "xhigh")
VALID_LLM_PROVIDERS = ("gemini", "openai-compat")
VALID_AUDIO_FORMATS = ("mp3", "ogg", "flac", "wav")
DEFAULT_OPENAI_COMPAT_BASE_URL = "https://openrouter.ai/api/v1"

REVIEW_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "is_meaningful": {"type": "boolean"},
                    "corrected_text": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "is_meaningful", "corrected_text", "reason"],
            },
        }
    },
    "required": ["results"],
}

REVIEW_SYSTEM_INSTRUCTION = (
    "You are an expert bilingual transcript editor specializing in Persian (Farsi) and English "
    "technical/academic speech (including university lectures, science, biotechnology, engineering, "
    "and medicine).\n\n"
    "Your task is to inspect EVERY target sentence in `targets` and decide whether it makes clear, "
    "accurate semantic sense inside the surrounding `context_before` and `context_after` (and optional "
    "`topic_hint` / glossary).\n\n"
    "Rules:\n"
    "1. Check EVERY single sentence by its integer `id`. Return exactly one output item per target `id`.\n"
    "2. Bilingual code-switching is EXPECTED and NORMAL: a speaker speaking Persian frequently inserts "
    "English technical terms, acronyms, names, and phrases (e.g., HPLC, PCR, IVD, DNA, RNA, NGS, "
    "antibody, lateral flow, strand displacement, breast cancer, AgNPs, drug discovery, Capillary "
    "Electrophoresis). Preserve genuine English terms in clean standard English (Latin) spelling, and "
    "keep Persian in natural Persian script (UTF-8 with proper half-spaces/ZWNJ where appropriate).\n"
    "3. If a sentence is already meaningful and plausible in context, set `is_meaningful: true` and "
    "return `corrected_text` identical to the input `text` (do not rephrase unnecessarily).\n"
    "4. If a sentence is nonsensical, phonetically garbled, grammatically broken, or contains a "
    "misrecognized Persian word or mangled English term (for example 'باستران دسپلیسمیت' -> "
    "'strand displacement', 'لاترال فلون' -> 'lateral flow', 'آیویدی' -> 'IVD', 'آنسیبادی' -> "
    "'antibody', 'دیتیکن' -> 'detect'), minimally replace only the broken word(s) so the sentence "
    "becomes meaningful and faithful to the surrounding context.\n"
    "5. Do NOT hallucinate new facts, merge or split sentences, drop sentences, translate Persian to "
    "English, or translate intended English terms into awkward Persian. If a garbled fragment cannot "
    "be confidently repaired from context, make only conservative fixes or leave it unchanged and explain "
    "briefly in `reason`.\n"
    "6. Respond ONLY with valid JSON matching:\n"
    '{"results": [{"id": 0, "is_meaningful": true, "corrected_text": "...", "reason": ""}]}\n'
    "Use a concise English `reason` when `is_meaningful` is false or text changed; use \"\" when unchanged."
)


class LLMError(Exception):
    """Base error for LLM API calls and response parsing."""


class LLMConfigError(LLMError):
    """Raised when LLM configuration or credentials are missing or invalid."""


class LLMCancelledError(LLMError):
    """Raised when an LLM operation is cancelled via cancel_event."""


def redact_secret(text: str, secret: Optional[str]) -> str:
    """Ensure API keys never appear in logs, checkpoints, or error messages."""
    out = str(text)
    if secret and len(secret) >= 6:
        out = out.replace(secret, "[REDACTED]")
    out = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED_KEY]", out)
    out = re.sub(r"sk-[0-9A-Za-z_\-]{16,}", "[REDACTED_KEY]", out)
    return out


def has_api_key_in_env(provider: str = DEFAULT_LLM_PROVIDER) -> Tuple[bool, Optional[str]]:
    """Return (present, env_var_name) without exposing the key value."""
    prov = (provider or DEFAULT_LLM_PROVIDER).strip().lower()
    if prov == "gemini":
        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = os.environ.get(name, "").strip()
            if val:
                return True, name
        return False, None
    for name in ("LLM_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val:
            return True, name
    return False, None


def resolve_api_key(provider: str = DEFAULT_LLM_PROVIDER, explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve API key from explicit value first, then provider environment variables."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    prov = (provider or DEFAULT_LLM_PROVIDER).strip().lower()
    env_names = ("GEMINI_API_KEY", "GOOGLE_API_KEY") if prov == "gemini" else ("LLM_API_KEY", "OPENAI_API_KEY")
    for name in env_names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return None


class LinkedCancelEvent:
    """Internal cancel event triggered by either an external cancel_event or a fatal sibling error."""

    def __init__(self, external: Optional[threading.Event] = None) -> None:
        self._external = external
        self._internal = threading.Event()

    def set(self) -> None:
        self._internal.set()

    def is_set(self) -> bool:
        return self._internal.is_set() or (self._external is not None and self._external.is_set())

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self.is_set():
            return True
        if self._external is None:
            return self._internal.wait(timeout)
        if timeout is None:
            while not self.is_set():
                self._internal.wait(0.05)
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if self.is_set():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return self.is_set()
            self._internal.wait(min(0.05, remaining))


@dataclass
class LLMConfig:
    """Configuration for LLM audio transcription and contextual sentence review."""

    provider: str = DEFAULT_LLM_PROVIDER
    model: str = DEFAULT_LLM_MODEL
    thinking_level: str = DEFAULT_THINKING_LEVEL
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    review_enabled: bool = True
    review_model: Optional[str] = None
    review_thinking_level: Optional[str] = None
    review_batch_size: int = 20
    review_context_before: int = 3
    review_context_after: int = 2
    concurrency: int = 3
    max_retries: int = 4
    timeout_seconds: float = 180.0
    audio_format: str = "mp3"
    audio_bitrate_kbps: int = 48
    inline_max_bytes: int = 18 * 1024 * 1024

    @property
    def effective_review_model(self) -> str:
        explicit = (self.review_model or "").strip()
        if explicit:
            return explicit
        base = (self.model or "").strip() or DEFAULT_LLM_MODEL
        # Dedicated STT models (e.g. gemini-3.5-transcribe) do not support general text review/thinking.
        if "transcribe" in base.lower():
            return DEFAULT_LLM_MODEL
        return base

    @property
    def effective_review_thinking_level(self) -> str:
        return (self.review_thinking_level or self.thinking_level).strip().lower() or DEFAULT_THINKING_LEVEL

    def effective_base_url(self) -> str:
        raw = (self.base_url or DEFAULT_OPENAI_COMPAT_BASE_URL).strip().rstrip("/")
        return raw

    def validate(self, *, require_api_key: bool = True) -> None:
        prov = (self.provider or "").strip().lower()
        if prov not in VALID_LLM_PROVIDERS:
            raise LLMConfigError(f"Unsupported LLM provider '{self.provider}'. Expected one of {VALID_LLM_PROVIDERS}.")
        if not (self.model or "").strip():
            raise LLMConfigError("LLM model name must not be empty.")
        tl = (self.thinking_level or "").strip().lower()
        if prov == "gemini" and tl not in VALID_THINKING_LEVELS:
            raise LLMConfigError(
                f"Unsupported thinking_level '{self.thinking_level}'. "
                f"Gemini 4 Neon supports: {', '.join(VALID_THINKING_LEVELS)} ('minimal' is not supported)."
            )
        rtl = self.effective_review_thinking_level
        if prov == "gemini" and rtl not in VALID_THINKING_LEVELS:
            raise LLMConfigError(
                f"Unsupported review_thinking_level '{rtl}'. "
                f"Supported levels: {', '.join(VALID_THINKING_LEVELS)}."
            )
        if prov == "openai-compat":
            url = self.effective_base_url()
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise LLMConfigError(f"Invalid OpenAI-compatible base URL: {url!r}")
        if int(self.review_batch_size) < 1:
            raise LLMConfigError("review_batch_size must be >= 1.")
        if int(self.review_context_before) < 0 or int(self.review_context_after) < 0:
            raise LLMConfigError("review context counts must be >= 0.")
        if int(self.concurrency) < 1 or int(self.concurrency) > 16:
            raise LLMConfigError("LLM concurrency must be between 1 and 16.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0.0:
            raise LLMConfigError("LLM timeout_seconds must be a finite number > 0.")
        if self.audio_format.lower() not in VALID_AUDIO_FORMATS:
            raise LLMConfigError(f"Unsupported audio_format '{self.audio_format}'. Expected one of {VALID_AUDIO_FORMATS}.")
        if int(self.audio_bitrate_kbps) < 16 or int(self.audio_bitrate_kbps) > 320:
            raise LLMConfigError("audio_bitrate_kbps must be between 16 and 320.")
        if require_api_key and not resolve_api_key(prov, self.api_key):
            env_hint = "GEMINI_API_KEY / GOOGLE_API_KEY" if prov == "gemini" else "LLM_API_KEY / OPENAI_API_KEY"
            raise LLMConfigError(
                f"No API key configured for provider '{prov}'. "
                f"Enter an API key in the GUI, set {env_hint}, or switch Engine Mode to 'local'."
            )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def parse_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from LLM text, tolerating optional markdown code fences and surrounding prose."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMError("LLM returned an empty response.")
    cleaned = raw_text.strip()
    decoder = json.JSONDecoder(parse_constant=_reject_json_constant)

    # 1. Exact JSON object
    try:
        parsed = json.loads(cleaned, parse_constant=_reject_json_constant)
        if isinstance(parsed, dict):
            return parsed
        raise LLMError(f"Expected JSON object from LLM, got {type(parsed).__name__}.")
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence anywhere in the response (tolerates brief prose with braces outside the fence)
    for fence_match in re.finditer(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.IGNORECASE | re.DOTALL):
        inner = fence_match.group(1).strip()
        try:
            parsed = json.loads(inner, parse_constant=_reject_json_constant)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            continue

    # 3. Scan '{' candidates via raw_decode to ignore unrelated braces in surrounding prose
    pos = cleaned.find("{")
    last_err: Optional[Exception] = None
    while pos != -1:
        try:
            parsed, _ = decoder.raw_decode(cleaned, pos)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError) as exc:
            last_err = exc
        pos = cleaned.find("{", pos + 1)

    if last_err is not None:
        raise LLMError(f"Malformed JSON in LLM output: {last_err}") from last_err
    raise LLMError(f"Could not parse JSON object from LLM output: {cleaned[:240]}")


_NON_RETRYABLE_STATUS_RE = re.compile(
    r"(?:(?:http|status|code|error)\s*[:=]?\s*(?:400|401|403|404)\b|^\s*(?:400|401|403|404)\b)"
)
_RETRYABLE_STATUS_RE = re.compile(
    r"(?:(?:http|status|code|error)\s*[:=]?\s*(?:429|500|502|503|504)\b|^\s*(?:429|500|502|503|504)\b|\b(?:429|500|502|503|504)\s+(?:too many|rate|resource|internal|bad gateway|service|gateway|unavailable))"
)


def is_retryable_error(exc: Exception) -> bool:
    """Identify transient rate-limit, server, or network errors safe to retry."""
    if isinstance(exc, (LLMConfigError, LLMCancelledError)):
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (429, 500, 502, 503, 504)
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return True
    cls_name = type(exc).__name__
    if cls_name in (
        "TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
        "ConnectError", "ReadError", "WriteError", "RemoteProtocolError",
        "APITimeoutError", "APIConnectionError",
    ):
        return True
    status_code = getattr(exc, "code", None)
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        if status_code in (429, 500, 502, 503, 504):
            return True
        if 400 <= status_code < 500:
            return False

    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
            "unauthorized", "invalid api key", "api_key_invalid", "invalid_api_key",
            "permission denied", "invalid_argument", "invalid argument", "minimal thinking",
        )
    ):
        return False
    if _RETRYABLE_STATUS_RE.search(msg):
        return True
    if _NON_RETRYABLE_STATUS_RE.search(msg):
        return False
    return any(
        tok in msg
        for tok in (
            "rate limit", "rate_limit", "resource_exhausted", "resource exhausted",
            "unavailable", "deadline exceeded", "deadline_exceeded", "timeout", "timed out",
            "overloaded", "temporarily", "connection reset", "connection aborted",
            "service unavailable", "bad gateway", "gateway timeout", "internal server error",
        )
    )


def call_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = 4,
    cancel_event: Optional[threading.Event] = None,
    secret: Optional[str] = None,
    label: str = "LLM request",
) -> Any:
    """Execute fn with exponential backoff on transient failures, honoring cancel_event."""
    attempts = max(1, int(max_retries) + 1)
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        if cancel_event and cancel_event.is_set():
            raise LLMCancelledError(f"{label} cancelled by user.")
        try:
            return fn()
        except LLMCancelledError:
            raise
        except Exception as exc:
            last_exc = exc
            safe_msg = redact_secret(str(exc), secret)
            if attempt >= attempts - 1 or not is_retryable_error(exc):
                raise LLMError(f"{label} failed: {safe_msg}") from exc
            delay = min(30.0, 1.5 * (2 ** attempt))
            logger.warning("%s transient error (attempt %d/%d): %s; retrying in %.1fs...", label, attempt + 1, attempts, safe_msg, delay)
            if cancel_event:
                if cancel_event.wait(delay):
                    raise LLMCancelledError(f"{label} cancelled by user.")
            else:
                time.sleep(delay)
    raise LLMError(f"{label} failed: {redact_secret(str(last_exc), secret)}")


def _extract_gemini_text(response: Any) -> str:
    """Extract output text from either an Interactions API response or GenerateContent response."""
    out_text = getattr(response, "output_text", None)
    if isinstance(out_text, str) and out_text.strip():
        return out_text
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    steps = getattr(response, "steps", None)
    if steps:
        chunks: List[str] = []
        for step in steps:
            if getattr(step, "type", None) == "model_output":
                for c in getattr(step, "content", None) or []:
                    t = getattr(c, "text", None)
                    if isinstance(t, str):
                        chunks.append(t)
        if chunks:
            return "".join(chunks)
    raise LLMError("Gemini response contained no output text.")


def call_gemini_text(
    *,
    client: Any,
    model: str,
    thinking_level: str,
    system_instruction: str,
    prompt_text: str,
    temperature: float = 0.1,
    timeout_seconds: Optional[float] = None,
    response_schema: Optional[Dict[str, Any]] = None,
) -> str:
    """Call Gemini using the official google-genai SDK (Interactions API preferred, fallback to models)."""
    schema = response_schema if response_schema is not None else REVIEW_JSON_SCHEMA
    ml = model.lower()
    if hasattr(client, "interactions") and hasattr(client.interactions, "create"):
        gen_cfg: Dict[str, Any] = {}
        if ml.startswith(("gemini-4", "gemini-3.8", "gemini-3.5-flash")):
            gen_cfg["thinking_level"] = thinking_level
        elif "transcribe" not in ml:
            gen_cfg["temperature"] = temperature
        create_kwargs: Dict[str, Any] = {
            "model": model,
            "input": prompt_text,
            "system_instruction": system_instruction,
            "store": False,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema,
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
            # Compatibility if a specific model/SDK build rejects an optional field.
            logger.debug("Interactions call rejected kwargs (%s); falling back to generate_content.", exc)

    from google.genai import types

    cfg_kwargs: Dict[str, Any] = {
        "system_instruction": system_instruction,
        "response_mime_type": "application/json",
    }
    if ml.startswith(("gemini-4", "gemini-3.8", "gemini-3.5-flash")):
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
    elif "transcribe" not in ml:
        cfg_kwargs["temperature"] = temperature
    resp = client.models.generate_content(
        model=model,
        contents=prompt_text,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    return _extract_gemini_text(resp)


def call_openai_compat_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.1,
    timeout_seconds: float = 180.0,
    json_mode: bool = True,
) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint using stdlib urllib."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "VoiceScreenTranscriber/2.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        # If endpoint rejects response_format json_object with HTTP 400, retry once without it.
        if json_mode and exc.code == 400 and "response_format" in err_body.lower():
            return call_openai_compat_chat(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                json_mode=False,
            )
        raise urllib.error.HTTPError(
            exc.url, exc.code, f"{exc.reason}: {redact_secret(err_body, api_key)}", exc.headers, None
        ) from exc

    parsed = json.loads(body)
    choices = parsed.get("choices") or []
    if not choices:
        raise LLMError("OpenAI-compatible response contained no choices.")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise LLMError("OpenAI-compatible response contained empty message content.")
    return content


def make_gemini_client(api_key: str, *, timeout_seconds: Optional[float] = None) -> Any:
    """Create a google-genai Client lazily so local-only mode has no import overhead."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise LLMConfigError(
            "The 'google-genai' package is not installed in this Python environment. "
            "Install it with: uv pip install \"google-genai>=2.34.0\""
        ) from exc
    if timeout_seconds is not None and math.isfinite(timeout_seconds) and timeout_seconds > 0:
        timeout_ms = max(1000, int(round(float(timeout_seconds) * 1000.0)))
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
    return genai.Client(api_key=api_key)


@dataclass
class ReviewStats:
    """Aggregate statistics produced by contextual LLM sentence review."""

    total_sentences: int = 0
    reviewed_sentences: int = 0
    changed_sentences: int = 0
    flagged_non_meaningful: int = 0
    fallback_unchanged: int = 0
    batches: int = 0
    elapsed_seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)


def _validate_and_apply_batch(
    targets: List[Tuple[int, Dict[str, Any]]],
    parsed: Dict[str, Any],
) -> Tuple[Dict[int, Dict[str, Any]], List[int], List[str]]:
    """Validate LLM review batch output strictly and return (updates_by_id, missing_ids, warnings)."""
    raw_results = parsed.get("results")
    if not isinstance(raw_results, list):
        return {}, [tid for tid, _ in targets], ["LLM review response missing 'results' list."]

    target_map = {tid: seg for tid, seg in targets}
    updates: Dict[int, Dict[str, Any]] = {}
    warnings: List[str] = []

    for item in raw_results:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if isinstance(raw_id, bool):
            continue
        if isinstance(raw_id, int):
            parsed_id = raw_id
        elif isinstance(raw_id, str) and raw_id.strip().isdigit():
            parsed_id = int(raw_id.strip())
        else:
            continue
        if parsed_id not in target_map or parsed_id in updates:
            continue

        orig_seg = target_map[parsed_id]
        orig_text = normalize_transcript_text(str(orig_seg.get("text", "")))
        raw_corr = item.get("corrected_text")
        is_meaningful_raw = item.get("is_meaningful")
        is_meaningful = bool(is_meaningful_raw) if isinstance(is_meaningful_raw, bool) else True
        reason = normalize_transcript_text(str(item.get("reason", "") or ""))

        if not isinstance(raw_corr, str):
            warnings.append(f"Sentence id={parsed_id}: non-string corrected_text; keeping original.")
            continue
        corr_text = normalize_transcript_text(raw_corr)
        if not corr_text and orig_text:
            warnings.append(f"Sentence id={parsed_id}: LLM returned empty correction; keeping original.")
            continue
        # Guard against hallucinated runaway expansion (e.g., dumping an explanation inside corrected_text)
        max_allowed = max(120, int(len(orig_text) * 3.5))
        if orig_text and len(corr_text) > max_allowed:
            warnings.append(f"Sentence id={parsed_id}: correction exceeded length guard ({len(corr_text)} > {max_allowed}); keeping original.")
            continue

        changed = corr_text != orig_text
        new_seg = dict(orig_seg)
        new_seg["text"] = corr_text
        new_seg["llm_reviewed"] = True
        new_seg["llm_is_meaningful"] = is_meaningful
        new_seg["llm_changed"] = changed or bool(orig_seg.get("llm_changed", False))
        if changed:
            new_seg.setdefault("original_text", orig_text)
            new_seg["llm_reason"] = reason or "Contextual semantic/terminology repair"
        elif reason:
            new_seg["llm_reason"] = reason
        updates[parsed_id] = new_seg

    missing_ids = [tid for tid, _ in targets if tid not in updates]
    return updates, missing_ids, warnings


def _build_review_payload(
    *,
    targets: List[Tuple[int, Dict[str, Any]]],
    context_before: List[str],
    context_after: List[str],
    language: Optional[str],
    topic_hint: Optional[str],
) -> str:
    payload: Dict[str, Any] = {
        "language_hint": language or "auto (likely Persian/Farsi with embedded English technical terms)",
        "topic_hint": (topic_hint or "").strip(),
        "context_before": context_before,
        "targets": [{"id": tid, "text": normalize_transcript_text(str(seg.get("text", "")))} for tid, seg in targets],
        "context_after": context_after,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def review_segments(
    segments: Sequence[Dict[str, Any]],
    config: LLMConfig,
    *,
    language: Optional[str] = "fa",
    topic_hint: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    only_unreviewed: bool = False,
    on_batch_done: Optional[Callable[[int, int], None]] = None,
    on_batch_updates: Optional[Callable[[Dict[int, Dict[str, Any]], List[str]], None]] = None,
    on_revision: Optional[Callable[[Dict[str, Any]], None]] = None,
    generate_json_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    client: Any = None,
) -> Tuple[List[Dict[str, Any]], ReviewStats]:
    """Verify every sentence for contextual meaning and bilingual FA/EN accuracy using an LLM.

    `generate_json_fn(system_instruction, user_prompt) -> dict` can be injected for deterministic testing.
    When `only_unreviewed=True`, segments already marked `llm_reviewed=True` are skipped as targets
    while still supplying surrounding context for adjacent unreviewed sentences.
    """
    t0 = time.time()
    result_segs = [dict(s) for s in segments]
    stats = ReviewStats(total_sentences=len(result_segs))
    if not result_segs:
        return result_segs, stats

    # Only review non-empty text segments while keeping exact index positions.
    reviewable_indices = [
        idx for idx, s in enumerate(result_segs)
        if normalize_transcript_text(str(s.get("text", "")))
        and (not only_unreviewed or s.get("llm_reviewed") is not True)
    ]
    if not reviewable_indices:
        if only_unreviewed:
            for s in result_segs:
                if s.get("llm_reviewed") is True:
                    stats.reviewed_sentences += 1
                    if not s.get("llm_is_meaningful", True):
                        stats.flagged_non_meaningful += 1
                    if s.get("llm_changed", False):
                        stats.changed_sentences += 1
        return result_segs, stats

    resolved_secret = resolve_api_key(config.provider, config.api_key)
    effective_cancel = LinkedCancelEvent(cancel_event)

    if generate_json_fn is None:
        config.validate(require_api_key=True)
        api_key = resolved_secret or ""
        model = config.effective_review_model
        thinking_level = config.effective_review_thinking_level
        prov = config.provider.strip().lower()
        gem_client = client
        if prov == "gemini" and gem_client is None:
            gem_client = make_gemini_client(api_key, timeout_seconds=config.timeout_seconds)

        def _real_call(sys_inst: str, user_prompt: str) -> Dict[str, Any]:
            def _do() -> Dict[str, Any]:
                if prov == "gemini":
                    txt = call_gemini_text(
                        client=gem_client,
                        model=model,
                        thinking_level=thinking_level,
                        system_instruction=sys_inst,
                        prompt_text=user_prompt,
                        temperature=0.1,
                        timeout_seconds=config.timeout_seconds,
                    )
                else:
                    txt = call_openai_compat_chat(
                        base_url=config.effective_base_url(),
                        api_key=api_key,
                        model=model,
                        messages=[
                            {"role": "system", "content": sys_inst},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.1,
                        timeout_seconds=config.timeout_seconds,
                    )
                return parse_json_object(txt)

            return call_with_retry(
                _do,
                max_retries=config.max_retries,
                cancel_event=effective_cancel,  # type: ignore[arg-type]
                secret=api_key,
                label=f"LLM review ({model})",
            )

        call_fn = _real_call
    else:
        call_fn = generate_json_fn

    batch_size = max(1, int(config.review_batch_size))
    ctx_b = max(0, int(config.review_context_before))
    ctx_a = max(0, int(config.review_context_after))

    batches: List[Tuple[List[Tuple[int, Dict[str, Any]]], List[str], List[str]]] = []
    for pos in range(0, len(reviewable_indices), batch_size):
        slice_pos = reviewable_indices[pos : pos + batch_size]
        first_idx = slice_pos[0]
        last_idx = slice_pos[-1]
        targets = [(idx, result_segs[idx]) for idx in slice_pos]
        before = [
            normalize_transcript_text(str(result_segs[j].get("text", "")))
            for j in range(max(0, first_idx - ctx_b), first_idx)
            if normalize_transcript_text(str(result_segs[j].get("text", "")))
        ]
        after = [
            normalize_transcript_text(str(result_segs[j].get("text", "")))
            for j in range(last_idx + 1, min(len(result_segs), last_idx + 1 + ctx_a))
            if normalize_transcript_text(str(result_segs[j].get("text", "")))
        ]
        batches.append((targets, before, after))

    stats.batches = len(batches)
    all_updates: Dict[int, Dict[str, Any]] = {}
    batch_warnings: List[str] = []
    completed_batches = 0
    lock = threading.Lock()

    def _run_batch(batch_tuple: Tuple[List[Tuple[int, Dict[str, Any]]], List[str], List[str]]) -> Tuple[Dict[int, Dict[str, Any]], List[str]]:
        if effective_cancel.is_set():
            raise LLMCancelledError("LLM review cancelled by user.")
        targets, before, after = batch_tuple
        prompt = _build_review_payload(
            targets=targets,
            context_before=before,
            context_after=after,
            language=language,
            topic_hint=topic_hint,
        )
        parsed = call_fn(REVIEW_SYSTEM_INSTRUCTION, prompt)
        updates, missing_ids, warns = _validate_and_apply_batch(targets, parsed)

        # Retry missing sentence IDs once so every sentence gets checked.
        if missing_ids and not effective_cancel.is_set():
            missing_targets = [(tid, seg) for tid, seg in targets if tid in missing_ids]
            retry_prompt = _build_review_payload(
                targets=missing_targets,
                context_before=before,
                context_after=after,
                language=language,
                topic_hint=topic_hint,
            )
            try:
                parsed2 = call_fn(REVIEW_SYSTEM_INSTRUCTION, retry_prompt)
                updates2, missing_ids2, warns2 = _validate_and_apply_batch(missing_targets, parsed2)
                updates.update(updates2)
                warns.extend(warns2)
                missing_ids = missing_ids2
            except LLMCancelledError:
                raise
            except Exception as exc:
                warns.append(f"Retry for missing sentence IDs {missing_ids} failed: {redact_secret(str(exc), resolved_secret)}")

        if missing_ids:
            warns.append(f"Kept original text for unreviewed sentence IDs: {missing_ids}")
        return updates, warns

    max_workers = max(1, min(int(config.concurrency), len(batches)))
    if max_workers == 1:
        for b in batches:
            if effective_cancel.is_set():
                raise LLMCancelledError("LLM review cancelled by user.")
            upd, warns = _run_batch(b)
            all_updates.update(upd)
            batch_warnings.extend(warns)
            completed_batches += 1
            if on_batch_updates:
                on_batch_updates(upd, warns)
            if on_batch_done:
                on_batch_done(completed_batches, len(batches))
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_batch, b) for b in batches]
            try:
                for fut in as_completed(futs):
                    upd, warns = fut.result()
                    with lock:
                        all_updates.update(upd)
                        batch_warnings.extend(warns)
                        completed_batches += 1
                        cur_done = completed_batches
                        if on_batch_updates:
                            on_batch_updates(upd, warns)
                    if on_batch_done:
                        on_batch_done(cur_done, len(batches))
            except Exception:
                effective_cancel.set()
                for f in futs:
                    f.cancel()
                raise

    # Merge updates back in deterministic sentence order and emit revision events cleanly.
    reviewable_set = set(reviewable_indices)
    for idx in range(len(result_segs)):
        if idx in reviewable_set:
            if idx in all_updates:
                updated = all_updates[idx]
                result_segs[idx] = updated
                stats.reviewed_sentences += 1
                if not updated.get("llm_is_meaningful", True):
                    stats.flagged_non_meaningful += 1
                if updated.get("llm_changed", False):
                    stats.changed_sentences += 1
                    if on_revision:
                        on_revision(updated)
            else:
                result_segs[idx]["llm_reviewed"] = False
                stats.fallback_unchanged += 1
        elif only_unreviewed and result_segs[idx].get("llm_reviewed") is True:
            stats.reviewed_sentences += 1
            if not result_segs[idx].get("llm_is_meaningful", True):
                stats.flagged_non_meaningful += 1
            if result_segs[idx].get("llm_changed", False):
                stats.changed_sentences += 1

    stats.warnings = batch_warnings
    stats.elapsed_seconds = time.time() - t0
    return result_segs, stats
