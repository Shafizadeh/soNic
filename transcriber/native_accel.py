"""Native C++20 (AVX2) and Rust acceleration bridge with transparent NumPy/Python fallbacks."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_NATIVE_BIN_DIR = _PROJECT_ROOT / "native" / "bin"
_CPP_DLL_PATH = _NATIVE_BIN_DIR / ("audio_dsp.dll" if os.name == "nt" else "libaudio_dsp.so")
_RUST_EXE_PATH = _NATIVE_BIN_DIR / ("transcriber_rs.exe" if os.name == "nt" else "transcriber_rs")
_TINYASR_EXE_PATH = _NATIVE_BIN_DIR / ("tinyasr_rs.exe" if os.name == "nt" else "tinyasr_rs")

_CPP_LIB: Optional[ctypes.CDLL] = None
_CPP_LOAD_ATTEMPTED = False
_CPP_LOAD_LOCK = threading.Lock()
_CPP_BACKEND_NAME = "numpy-fallback"
_DLL_DIR_HANDLES: List[Any] = []


def _load_cpp_lib() -> Optional[ctypes.CDLL]:
    """Load the compiled C++20 AVX2 audio DSP DLL once, if present."""
    global _CPP_LIB, _CPP_LOAD_ATTEMPTED, _CPP_BACKEND_NAME
    if _CPP_LOAD_ATTEMPTED:
        return _CPP_LIB
    with _CPP_LOAD_LOCK:
        if _CPP_LOAD_ATTEMPTED:
            return _CPP_LIB
        _CPP_LOAD_ATTEMPTED = True
        if not _CPP_DLL_PATH.is_file():
            logger.debug("C++ DSP library not found at %s; using NumPy fallback.", _CPP_DLL_PATH)
            return None
        try:
            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(_CPP_DLL_PATH.parent)))
            lib = ctypes.CDLL(str(_CPP_DLL_PATH))

            lib.vst_backend_info.argtypes = []
            lib.vst_backend_info.restype = ctypes.c_char_p

            lib.vst_int16_to_float32.argtypes = [
                ctypes.POINTER(ctypes.c_int16),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32,
            ]
            lib.vst_int16_to_float32.restype = None

            lib.vst_rms_float32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
            lib.vst_rms_float32.restype = ctypes.c_double

            lib.vst_rms_int16_norm.argtypes = [ctypes.POINTER(ctypes.c_int16), ctypes.c_int32]
            lib.vst_rms_int16_norm.restype = ctypes.c_double

            lib.vst_find_silence_split_i16.argtypes = [
                ctypes.POINTER(ctypes.c_int16),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            lib.vst_find_silence_split_i16.restype = ctypes.c_int32

            info_raw = lib.vst_backend_info()
            _CPP_BACKEND_NAME = info_raw.decode("utf-8", errors="replace") if info_raw else "cpp"
            _CPP_LIB = lib
            logger.info("Loaded native C++ DSP backend: %s (%s)", _CPP_BACKEND_NAME, _CPP_DLL_PATH)
        except Exception as exc:
            logger.warning("Failed to load native C++ DSP library %s: %s", _CPP_DLL_PATH, exc)
            _CPP_LIB = None
            _CPP_BACKEND_NAME = "numpy-fallback"
        return _CPP_LIB


def cpp_backend_name() -> str:
    """Return active DSP backend name ('cpp-avx2', 'cpp-scalar', or 'numpy-fallback')."""
    _load_cpp_lib()
    return _CPP_BACKEND_NAME


def cpp_library_path() -> Optional[Path]:
    return _CPP_DLL_PATH if _load_cpp_lib() is not None else None


def rust_binary_path() -> Optional[Path]:
    """Return path to the compiled Rust transcriber_rs executable, if available."""
    return _RUST_EXE_PATH if _RUST_EXE_PATH.is_file() else None


def tinyasr_binary_path() -> Optional[Path]:
    """Return path to the compiled Rust tinyasr_rs executable, if available."""
    return _TINYASR_EXE_PATH if _TINYASR_EXE_PATH.is_file() else None


def native_status_summary() -> str:
    """Short human-readable summary of active compiled backends for GUI/CLI."""
    cpp = cpp_backend_name()
    rs = "rust" if rust_binary_path() is not None else "py-fallback"
    ta = "rust" if tinyasr_binary_path() is not None else "missing"
    return f"DSP: {cpp} | Chunker: {rs} | TinyASR: {ta}"


def cpp_int16_to_float32(samples: np.ndarray) -> Optional[np.ndarray]:
    """Convert contiguous int16 samples to float32 [-1, 1] using C++ AVX2, or None if unavailable."""
    lib = _load_cpp_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(samples, dtype=np.int16)
    n = int(arr.size)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if n > 0x7FFF_FFFF:
        return None
    out = np.empty(n, dtype=np.float32)
    lib.vst_int16_to_float32(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int32(n),
    )
    return out


def cpp_rms_float32(samples: np.ndarray) -> Optional[float]:
    """Compute RMS energy of float32 samples using C++ AVX2, or None if unavailable."""
    lib = _load_cpp_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    n = int(arr.size)
    if n == 0:
        return 0.0
    if n > 0x7FFF_FFFF:
        return None
    return float(
        lib.vst_rms_float32(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(n),
        )
    )


def cpp_rms_int16_norm(samples: np.ndarray) -> Optional[float]:
    """Compute normalized [0, 1] RMS energy of int16 samples using C++ AVX2, or None if unavailable."""
    lib = _load_cpp_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(samples, dtype=np.int16)
    n = int(arr.size)
    if n == 0:
        return 0.0
    if n > 0x7FFF_FFFF:
        return None
    return float(
        lib.vst_rms_int16_norm(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_int32(n),
        )
    )


def cpp_find_silence_split_sample(
    samples_int16: np.ndarray,
    target_sample: int,
    search_window_samples: int,
    sample_rate: int,
) -> Optional[int]:
    """Find lowest-energy split sample near target_sample using C++ AVX2, or None if unavailable."""
    lib = _load_cpp_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(samples_int16, dtype=np.int16)
    n = int(arr.size)
    if n == 0:
        return 0
    # Guard int32 range (at 16 kHz, 2^31-1 samples is ~37 hours in a single chunk buffer).
    if n > 0x7FFF_FFFF or target_sample < 0 or target_sample > 0x7FFF_FFFF:
        return None
    return int(
        lib.vst_find_silence_split_i16(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_int32(n),
            ctypes.c_int32(target_sample),
            ctypes.c_int32(max(0, search_window_samples)),
            ctypes.c_int32(max(1, sample_rate)),
        )
    )


@dataclass
class EncodedAudioChunk:
    """Metadata describing one compressed audio chunk prepared by Rust/ffmpeg."""

    chunk_index: int
    start_sample: int
    end_sample: int
    sample_rate: int
    path: Path
    size_bytes: int
    rms: float
    encode_ms: int = 0

    @property
    def start_seconds(self) -> float:
        return self.start_sample / float(self.sample_rate)

    @property
    def end_seconds(self) -> float:
        return self.end_sample / float(self.sample_rate)

    @property
    def duration_seconds(self) -> float:
        return (self.end_sample - self.start_sample) / float(self.sample_rate)


def rust_chunk_encode(
    input_path: Path,
    out_dir: Path,
    *,
    chunk_seconds: float = 300.0,
    search_window_seconds: float = 20.0,
    start_seconds: float = 0.0,
    max_seconds: Optional[float] = None,
    skip_until_sample: int = 0,
    start_chunk_index: int = 0,
    sample_rate: int = 16000,
    audio_format: str = "mp3",
    bitrate_kbps: int = 48,
    workers: int = 4,
    cancel_event: Optional[threading.Event] = None,
    on_register_proc: Optional[Callable[[subprocess.Popen], None]] = None,
    on_unregister_proc: Optional[Callable[[subprocess.Popen], None]] = None,
) -> Optional[Dict[str, Any]]:
    """Run Rust transcriber_rs chunk-encode to stream and compress audio chunks in parallel.

    Returns parsed manifest dict with EncodedAudioChunk objects under 'chunks',
    or None if the Rust executable is not built.
    """
    exe = rust_binary_path()
    if exe is None:
        return None
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    cmd = [
        str(exe),
        "chunk-encode",
        "--input", str(input_path),
        "--out-dir", str(out_dir),
        "--chunk-seconds", f"{chunk_seconds:.3f}",
        "--search-window-seconds", f"{search_window_seconds:.3f}",
        "--start-seconds", f"{start_seconds:.3f}",
        "--skip-until-sample", str(max(0, int(skip_until_sample))),
        "--start-chunk-index", str(max(0, int(start_chunk_index))),
        "--sample-rate", str(int(sample_rate)),
        "--format", audio_format,
        "--bitrate-kbps", str(int(bitrate_kbps)),
        "--workers", str(max(1, int(workers))),
        "--ffmpeg", ffmpeg,
    ]
    if max_seconds is not None:
        cmd.extend(["--max-seconds", f"{max_seconds:.3f}"])

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Audio chunk preparation cancelled by user.")

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    if on_register_proc is not None:
        on_register_proc(proc)
    try:
        while True:
            if cancel_event and cancel_event.is_set():
                try:
                    if os.name == "nt":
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
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=2)
                    except Exception:
                        pass
                finally:
                    for pipe in (proc.stdout, proc.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except OSError:
                                pass
                raise InterruptedError("Audio chunk preparation cancelled by user.")
            try:
                stdout, stderr = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if on_unregister_proc is not None:
            on_unregister_proc(proc)

    if proc.returncode != 0:
        err_msg = (stderr or stdout or "").strip()
        try:
            err_json = json.loads(err_msg)
            if isinstance(err_json, dict) and err_json.get("error"):
                err_msg = str(err_json["error"])
        except Exception:
            pass
        raise RuntimeError(err_msg or f"transcriber_rs exited with code {proc.returncode}")

    payload = json.loads((stdout or "").strip())
    chunks = [
        EncodedAudioChunk(
            chunk_index=int(c["chunk_index"]),
            start_sample=int(c["start_sample"]),
            end_sample=int(c["end_sample"]),
            sample_rate=int(c["sample_rate"]),
            path=Path(c["path"]),
            size_bytes=int(c["size_bytes"]),
            rms=float(c.get("rms", 0.0)),
            encode_ms=int(c.get("encode_ms", 0)),
        )
        for c in payload.get("chunks", [])
    ]
    return {
        "backend": payload.get("backend", "rust"),
        "format": payload.get("format", audio_format),
        "workers": int(payload.get("workers", workers)),
        "total_samples": int(payload.get("total_samples", 0)),
        "elapsed_ms": int(payload.get("elapsed_ms", 0)),
        "warnings": [str(w) for w in payload.get("warnings", [])],
        "chunks": chunks,
    }


def rust_info() -> Optional[Dict[str, Any]]:
    """Query transcriber_rs info JSON, or None if unavailable."""
    exe = rust_binary_path()
    if exe is None:
        return None
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    res = subprocess.run(
        [str(exe), "info"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=5,
        creationflags=creationflags,
    )
    if res.returncode != 0:
        return None
    return json.loads(res.stdout.strip())
