"""Local offline TinyASR (INT4 Zipformer) engine wrapper backed by native Rust `tinyasr_rs.exe`."""

from __future__ import annotations

import atexit
import json
import logging
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import weakref

import numpy as np

from .engine import ChunkTranscriptionResult, TranscriptionCancelledError, default_cpu_threads
from .media import register_active_process, unregister_active_process
from .paragraphs import collapse_inline_repetition, normalize_transcript_text

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TINYASR_DIR = _PROJECT_ROOT / "models" / "tinyasr"
_TINYASR_EXE_PATH = _PROJECT_ROOT / "native" / "bin" / ("tinyasr_rs.exe" if os.name == "nt" else "tinyasr_rs")

DEFAULT_TINYASR_MODEL = "fa"
DEFAULT_TINYASR_BEAM = 4
DEFAULT_TINYASR_CONTEXT_SCORE = 1.5
_WRITE_SLICE_BYTES = 64 * 1024
_MAX_CONTEXT_BYTES = 1024 * 1024

TINYASR_MODEL_ALIASES: Dict[str, str] = {
    "fa": "fa.tzf",
    "en-fa": "en-fa.tzf",
}

_KNOWN_ALIAS_LANGS: Dict[str, Tuple[str, ...]] = {
    "fa": ("fa",),
    "en-fa": ("en", "fa"),
}


def known_tinyasr_model_langs(model_name: Optional[str]) -> Optional[Tuple[str, ...]]:
    """Return known language codes for bundled TinyASR aliases, or None for custom models."""
    cleaned = (model_name or "").strip().lower()
    if cleaned in _KNOWN_ALIAS_LANGS:
        return _KNOWN_ALIAS_LANGS[cleaned]
    stem = Path(cleaned).stem if cleaned.endswith(".tzf") else ""
    if stem in _KNOWN_ALIAS_LANGS:
        return _KNOWN_ALIAS_LANGS[stem]
    return None


def _base_lang_tag(language: Optional[str]) -> str:
    return (language or "auto").strip().lower().replace("_", "-").split("-", 1)[0]


def default_tinyasr_model_for_language(language: Optional[str], models_dir: Optional[Path] = None) -> str:
    """Choose the best installed TinyASR model for the requested language.

    Prefers the dedicated Persian model ('fa') for Persian speech (stronger recall on
    noisy lectures than bilingual 'en-fa'), and 'en-fa' for English or auto-detect.
    """
    lang = _base_lang_tag(language)
    installed = set(discover_tinyasr_models(models_dir))
    if lang in ("fa", "fas", "per"):
        if "fa" in installed or not installed:
            return "fa"
        if "en-fa" in installed:
            return "en-fa"
    if "en-fa" in installed or not installed:
        return "en-fa"
    return sorted(installed)[0]


def tinyasr_binary_path() -> Optional[Path]:
    """Return path to the compiled native `tinyasr_rs` executable, or None if missing."""
    return _TINYASR_EXE_PATH if _TINYASR_EXE_PATH.is_file() else None


def resolve_tinyasr_model_path(model_name: str, models_dir: Optional[Path] = None) -> Path:
    """Resolve a TinyASR alias ('en-fa', 'fa') or explicit file path to an uncompressed `.tzf` file."""
    cleaned = (model_name or DEFAULT_TINYASR_MODEL).strip()
    direct = Path(cleaned)
    if direct.is_file():
        return direct.resolve()

    base_dir = Path(models_dir) if models_dir is not None else DEFAULT_TINYASR_DIR
    alias_file = TINYASR_MODEL_ALIASES.get(cleaned.lower())
    if alias_file:
        return (base_dir / alias_file).resolve()
    if cleaned.lower().endswith(".tzf"):
        return (base_dir / cleaned).resolve()
    return (base_dir / f"{cleaned}.tzf").resolve()


def discover_tinyasr_models(models_dir: Optional[Path] = None) -> List[str]:
    """Return sorted list of locally installed TinyASR `.tzf` model names."""
    base_dir = Path(models_dir) if models_dir is not None else DEFAULT_TINYASR_DIR
    if not base_dir.is_dir():
        return []
    found = sorted(p.stem for p in base_dir.glob("*.tzf") if p.is_file() and p.stat().st_size > 0)
    return found


def tinyasr_bundle_status(
    model_name: str = DEFAULT_TINYASR_MODEL,
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inspect whether the native binary and model assets required for TinyASR are present locally."""
    base_dir = Path(models_dir) if models_dir is not None else DEFAULT_TINYASR_DIR
    exe = tinyasr_binary_path()
    model_path = resolve_tinyasr_model_path(model_name, base_dir)
    vad_path = (base_dir / "silero_vad.onnx").resolve()
    para_path = (base_dir / "tinypar.tpar").resolve()
    lid_path = (base_dir / "tinylid.bin").resolve()
    return {
        "binary_present": exe is not None,
        "binary_path": str(exe) if exe is not None else str(_TINYASR_EXE_PATH),
        "model_name": model_name,
        "model_present": model_path.is_file() and model_path.stat().st_size > 0,
        "model_path": str(model_path),
        "vad_present": vad_path.is_file() and vad_path.stat().st_size > 0,
        "vad_path": str(vad_path),
        "para_present": para_path.is_file() and para_path.stat().st_size > 0,
        "para_path": str(para_path),
        "lid_present": lid_path.is_file() and lid_path.stat().st_size > 0,
        "lid_path": str(lid_path),
        "installed_models": discover_tinyasr_models(base_dir),
    }


def _normalize_lang_code(code: str) -> str:
    return code.strip().lower().replace("_", "-")


def _match_model_lang(requested: str, model_langs: List[str]) -> Optional[str]:
    """Mirror TinyASR's single-language matching rules (exact, case/sep-insensitive, or variant base)."""
    req = _normalize_lang_code(requested)
    if not req:
        return None
    for code in model_langs:
        if _normalize_lang_code(code) == req:
            return code
    for code in model_langs:
        if _normalize_lang_code(code).split("-", 1)[0] == req:
            return code
    return None


def _truncate_utf8(data: bytes, max_bytes: int) -> bytes:
    if len(data) <= max_bytes:
        return data
    cut = max_bytes
    while cut > 0 and (data[cut] & 0xC0) == 0x80:
        cut -= 1
    return data[:cut]


def _words_to_segments(
    words: List[Dict[str, Any]],
    *,
    chunk_start_seconds: float,
    chunk_end_seconds: float,
    include_word_timestamps: bool = False,
) -> List[Dict[str, Any]]:
    """Convert one TinyASR decoded piece (word list with optional tinypar breaks) into segment dicts."""
    if not words:
        return []

    groups: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for w in words:
        txt = str(w.get("text", ""))
        if txt in ("\n", "\n\n") or txt.strip() == "":
            if cur:
                groups.append(cur)
                cur = []
            continue
        cur.append(w)
    if cur:
        groups.append(cur)

    segments: List[Dict[str, Any]] = []
    for grp in groups:
        parts: List[str] = []
        for idx, w in enumerate(grp):
            token = str(w.get("text", ""))
            join = bool(w.get("join", False))
            if idx == 0 or join:
                parts.append(token)
            else:
                parts.append(" " + token)
        text = collapse_inline_repetition(normalize_transcript_text("".join(parts)))
        if not text:
            continue

        def _safe_float(val: Any, fallback: float) -> float:
            try:
                f = float(val)
                return f if math.isfinite(f) else fallback
            except (TypeError, ValueError):
                return fallback

        raw_start = _safe_float(grp[0].get("start", 0.0), 0.0)
        raw_end = _safe_float(grp[-1].get("end", raw_start), raw_start)
        abs_start = min(chunk_end_seconds, max(chunk_start_seconds, chunk_start_seconds + raw_start))
        abs_end = min(chunk_end_seconds, max(abs_start, chunk_start_seconds + raw_end))
        if abs_end <= abs_start:
            abs_end = min(chunk_end_seconds, abs_start + 0.05)

        seg_dict: Dict[str, Any] = {
            "start": round(abs_start, 3),
            "end": round(abs_end, 3),
            "text": text,
            "avg_logprob": 0.0,
            "no_speech_prob": 0.0,
        }
        if include_word_timestamps:
            word_entries: List[Dict[str, Any]] = []
            for w in grp:
                w_raw_start = _safe_float(w.get("start", 0.0), 0.0)
                w_raw_end = _safe_float(w.get("end", w_raw_start), w_raw_start)
                w_abs_start = min(chunk_end_seconds, max(chunk_start_seconds, chunk_start_seconds + w_raw_start))
                w_abs_end = min(chunk_end_seconds, max(w_abs_start, chunk_start_seconds + w_raw_end))
                word_entries.append(
                    {
                        "word": str(w.get("text", "")),
                        "start": round(w_abs_start, 3),
                        "end": round(w_abs_end, 3),
                        "probability": 1.0,
                    }
                )
            seg_dict["words"] = word_entries
        segments.append(seg_dict)

    return segments


class TinyASREngine:
    """Lifecycle-managed offline TinyASR engine using a persistent `tinyasr_rs.exe serve` worker."""

    def __init__(
        self,
        model_name: str = DEFAULT_TINYASR_MODEL,
        models_dir: Optional[Path] = None,
        cpu_threads: Optional[int] = None,
        beam_size: int = DEFAULT_TINYASR_BEAM,
        use_para: bool = True,
        use_lid: bool = True,
        word_timestamps: bool = False,
        context_score: float = DEFAULT_TINYASR_CONTEXT_SCORE,
        binary_path: Optional[Path] = None,
    ):
        self.requested_model = (model_name or DEFAULT_TINYASR_MODEL).strip()
        self.models_dir = Path(models_dir) if models_dir is not None else DEFAULT_TINYASR_DIR
        self.model_path = resolve_tinyasr_model_path(self.requested_model, self.models_dir)
        model_label = self.model_path.stem if self.model_path.suffix.lower() == ".tzf" else self.requested_model
        self.model_id = f"tinyasr:{model_label}"

        self.vad_path = (self.models_dir / "silero_vad.onnx").resolve()
        self.para_path = (self.models_dir / "tinypar.tpar").resolve() if use_para else None
        self.lid_path = (self.models_dir / "tinylid.bin").resolve() if use_lid else None
        self.binary_path = Path(binary_path) if binary_path is not None else tinyasr_binary_path()

        self.cpu_threads = max(1, int(cpu_threads)) if cpu_threads is not None else default_cpu_threads()
        self.beam_size = max(1, int(beam_size))
        self.word_timestamps = bool(word_timestamps)
        self.context_score = float(context_score)

        self._proc_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._stdout_queue: Optional["queue.Queue[Optional[str]]"] = None
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_lines: List[str] = []
        self._stderr_thread: Optional[threading.Thread] = None
        self._langs: List[str] = []
        self._para_loaded: bool = False
        self._lid_loaded: bool = False
        self._chunk_ms: int = 0
        self._atexit_cb: Optional[Callable[[], None]] = None

    @property
    def supported_languages(self) -> List[str]:
        return list(self._langs)

    def _start_readers(self, proc: subprocess.Popen) -> None:
        q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stdout_queue = q
        self._stderr_lines = []

        def _read_stdout() -> None:
            try:
                assert proc.stdout is not None
                for raw in iter(proc.stdout.readline, b""):
                    q.put(raw.decode("utf-8", errors="replace"))
            except (OSError, ValueError):
                pass
            finally:
                q.put(None)

        def _read_stderr() -> None:
            try:
                assert proc.stderr is not None
                for raw in iter(proc.stderr.readline, b""):
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line and len(self._stderr_lines) < 50:
                        self._stderr_lines.append(line)
            except Exception:
                pass

        self._stdout_thread = threading.Thread(target=_read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _recent_stderr(self) -> str:
        return " | ".join(self._stderr_lines[-5:]) if self._stderr_lines else ""

    def _ensure_loaded_locked(self, log_fn: Optional[Callable[[str], None]] = None) -> None:
        if self._proc is not None and self._proc.poll() is None and self._stdout_queue is not None:
            return
        self._close_locked(force=True)

        if self.binary_path is None or not self.binary_path.is_file():
            missing_bin = self.binary_path if self.binary_path is not None else _TINYASR_EXE_PATH
            raise FileNotFoundError(
                f"TinyASR native binary not found at {missing_bin}. "
                "Build it with: powershell -ExecutionPolicy Bypass -File native\\build.ps1"
            )
        if not self.model_path.is_file() or self.model_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"TinyASR model file not found or empty: {self.model_path}. "
                "Download the model from HuggingFace 'TelegramMessenger/TinyASR' into models\\tinyasr\\."
            )
        if not self.vad_path.is_file() or self.vad_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Silero VAD ONNX model not found or empty: {self.vad_path}. "
                "Download 'silero_vad.onnx.gz' from HuggingFace 'TelegramMessenger/TinyASR' and extract it."
            )

        cmd = [
            str(self.binary_path),
            "serve",
            "--model", str(self.model_path),
            "--vad", str(self.vad_path),
            "--threads", str(self.cpu_threads),
        ]
        if self.para_path is not None and self.para_path.is_file() and self.para_path.stat().st_size > 0:
            cmd.extend(["--para", str(self.para_path)])
        if self.lid_path is not None and self.lid_path.is_file() and self.lid_path.stat().st_size > 0:
            cmd.extend(["--lid", str(self.lid_path)])

        msg = (
            f"Loading TinyASR model '{self.model_path.name}' "
            f"(beam={self.beam_size}, threads={self.cpu_threads}, offline=True)..."
        )
        if log_fn:
            logger.debug(msg)
            log_fn(msg)
        else:
            logger.info(msg)

        t0 = time.time()
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        self._proc = proc
        self._start_readers(proc)
        assert self._stdout_queue is not None

        try:
            ready_raw = self._stdout_queue.get(timeout=30.0)
        except queue.Empty:
            err = self._recent_stderr()
            self._close_locked(force=True)
            raise RuntimeError(f"Timed out waiting for TinyASR worker startup. {err}".strip())

        if ready_raw is None:
            err = self._recent_stderr()
            rc = proc.poll()
            self._close_locked(force=True)
            raise RuntimeError(f"TinyASR worker exited during startup (code={rc}). {err}".strip())

        try:
            ready = json.loads(ready_raw)
        except json.JSONDecodeError as exc:
            err = self._recent_stderr()
            self._close_locked(force=True)
            raise RuntimeError(f"Invalid TinyASR startup response ({ready_raw!r}): {exc}. {err}".strip())

        if ready.get("type") != "ready":
            self._close_locked(force=True)
            raise RuntimeError(f"TinyASR worker failed to initialize: {ready.get('message', ready)}")

        self._langs = [str(x) for x in ready.get("langs", [])]
        self._para_loaded = bool(ready.get("para_loaded", False))
        self._lid_loaded = bool(ready.get("lid_loaded", False))
        self._chunk_ms = int(ready.get("chunk_ms", 0))

        if self._atexit_cb is None:
            weak_self = weakref.ref(self)

            def _cleanup() -> None:
                inst = weak_self()
                if inst is not None:
                    inst.close()

            self._atexit_cb = _cleanup
            atexit.register(_cleanup)

        done_msg = (
            f"TinyASR loaded in {time.time() - t0:.2f}s "
            f"(langs={', '.join(self._langs)}, tinypar={self._para_loaded}, tinylid={self._lid_loaded})."
        )
        if log_fn:
            logger.debug(done_msg)
            log_fn(done_msg)
        else:
            logger.info(done_msg)

    def load(self, log_fn: Optional[Callable[[str], None]] = None) -> None:
        """Start persistent `tinyasr_rs serve` process and load `.tzf` + VAD (+ optional TinyPar/TinyLID)."""
        with self._proc_lock:
            self._ensure_loaded_locked(log_fn=log_fn)

    def _kill_proc(self, proc: subprocess.Popen) -> None:
        try:
            if os.name == "nt":
                creationflags = subprocess.CREATE_NO_WINDOW
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    capture_output=True,
                    creationflags=creationflags,
                    timeout=5,
                )
            else:
                proc.terminate()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    def _close_locked(self, *, force: bool = False) -> None:
        proc = self._proc
        self._proc = None
        self._stdout_queue = None
        if proc is None:
            return
        try:
            if not force and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    proc.stdin.flush()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        finally:
            if proc.poll() is None:
                self._kill_proc(proc)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

    def close(self) -> None:
        """Cleanly shut down the persistent `tinyasr_rs` worker process."""
        cb = None
        with self._proc_lock:
            self._close_locked(force=False)
            cb = self._atexit_cb
            self._atexit_cb = None
        if cb is not None:
            try:
                atexit.unregister(cb)
            except Exception:
                pass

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
        """Transcribe one mono 16 kHz float32 chunk using TinyASR and return offset-adjusted segments."""
        if cancel_event and cancel_event.is_set():
            raise TranscriptionCancelledError("Transcription cancelled by user.")

        arr = np.ascontiguousarray(audio, dtype="<f4").ravel()
        n_samples = int(arr.size)
        req_lang = (language or "auto").strip()
        ctx_bytes = _truncate_utf8((initial_prompt or "").strip().encode("utf-8"), _MAX_CONTEXT_BYTES)

        t0 = time.time()
        with self._proc_lock:
            self._ensure_loaded_locked()
            if n_samples == 0:
                return ChunkTranscriptionResult(
                    segments=[],
                    detected_language=(req_lang if req_lang.lower() != "auto" else (self._langs[0] if self._langs else "fa")),
                    language_probability=None,
                    elapsed_seconds=0.0,
                )

            if req_lang.lower() != "auto":
                matched = _match_model_lang(req_lang, self._langs)
                if matched is None:
                    raise ValueError(
                        f"TinyASR model '{self.model_path.name}' supports languages: {', '.join(self._langs)}. "
                        f"Requested language '{req_lang}' is not available in this model."
                    )
                wire_lang = matched
            else:
                wire_lang = "auto"

            proc = self._proc
            out_q = self._stdout_queue
            if proc is None or out_q is None or proc.poll() is not None:
                raise RuntimeError("TinyASR worker process is not running.")

            header = json.dumps(
                {
                    "cmd": "transcribe",
                    "samples": n_samples,
                    "lang": wire_lang,
                    "beam": self.beam_size,
                    "context_len": len(ctx_bytes),
                    "context_score": self.context_score,
                },
                separators=(",", ":"),
            ).encode("utf-8") + b"\n"

            if cancel_event is not None:
                register_active_process(cancel_event, proc)

            write_abort = threading.Event()
            write_err: List[BaseException] = []
            pcm_view = memoryview(arr).cast("B")

            def _writer() -> None:
                try:
                    assert proc.stdin is not None
                    proc.stdin.write(header)
                    if ctx_bytes:
                        proc.stdin.write(ctx_bytes)
                    total = len(pcm_view)
                    off = 0
                    while off < total:
                        if write_abort.is_set() or (cancel_event is not None and cancel_event.is_set()):
                            return
                        end = min(total, off + _WRITE_SLICE_BYTES)
                        proc.stdin.write(pcm_view[off:end])
                        off = end
                    proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError) as exc:
                    if not write_abort.is_set():
                        write_err.append(exc)

            writer_thread = threading.Thread(target=_writer, daemon=True)
            writer_thread.start()

            out_segments: List[Dict[str, Any]] = []
            detected_lang: Optional[str] = wire_lang if wire_lang != "auto" else None
            lang_prob: Optional[float] = None
            reset_worker = False

            try:
                while True:
                    if cancel_event and cancel_event.is_set():
                        write_abort.set()
                        reset_worker = True
                        raise TranscriptionCancelledError("Transcription cancelled by user.")
                    try:
                        raw_line = out_q.get(timeout=0.1)
                    except queue.Empty:
                        if proc.poll() is not None:
                            err = self._recent_stderr()
                            reset_worker = True
                            raise RuntimeError(f"TinyASR worker terminated unexpectedly (code={proc.returncode}). {err}".strip())
                        continue

                    if raw_line is None:
                        write_abort.set()
                        reset_worker = True
                        if cancel_event and cancel_event.is_set():
                            raise TranscriptionCancelledError("Transcription cancelled by user.")
                        err = self._recent_stderr()
                        raise RuntimeError(f"TinyASR worker closed stdout unexpectedly. {err}".strip())

                    try:
                        ev = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        reset_worker = True
                        raise RuntimeError(f"Malformed JSON from TinyASR worker: {raw_line!r} ({exc})")

                    ev_type = ev.get("type")
                    if ev_type == "piece":
                        piece_segs = _words_to_segments(
                            ev.get("words") or [],
                            chunk_start_seconds=chunk_start_seconds,
                            chunk_end_seconds=chunk_end_seconds,
                            include_word_timestamps=self.word_timestamps,
                        )
                        for seg_dict in piece_segs:
                            out_segments.append(seg_dict)
                            if on_segment is not None:
                                on_segment(seg_dict)
                    elif ev_type == "done":
                        detected_lang = str(ev.get("lang") or detected_lang or "fa")
                        raw_prob = ev.get("lang_prob")
                        lang_prob = round(float(raw_prob), 4) if raw_prob is not None else None
                        break
                    elif ev_type == "error":
                        msg = str(ev.get("message") or "Unknown TinyASR error")
                        raise RuntimeError(f"TinyASR error: {msg}")
                    else:
                        logger.debug("Ignoring unknown TinyASR event: %r", ev)
            except BaseException:
                write_abort.set()
                reset_worker = True
                raise
            finally:
                if cancel_event is not None:
                    unregister_active_process(cancel_event, proc)
                if reset_worker:
                    # Force-kill without writing '{"cmd":"quit"}' into an active/blocked PCM stream.
                    self._close_locked(force=True)
                writer_thread.join(timeout=2.0)
                if write_err and not reset_worker and not (cancel_event and cancel_event.is_set()):
                    logger.warning("TinyASR stdin write warning: %s", write_err[0])

        elapsed = time.time() - t0
        return ChunkTranscriptionResult(
            segments=out_segments,
            detected_language=detected_lang,
            language_probability=lang_prob,
            elapsed_seconds=elapsed,
        )
