"""Media discovery, probing, and constant-memory silence-aware ffmpeg streaming chunker."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import SUPPORTED_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from .native_accel import cpp_find_silence_split_sample, cpp_int16_to_float32

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2  # signed 16-bit PCM mono

# Track active ffmpeg subprocesses keyed by cancel_event id so GUI close can abort promptly.
_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: dict[int, set[subprocess.Popen]] = {}


def register_active_process(cancel_event: Optional[threading.Event], proc: subprocess.Popen) -> None:
    """Register a subprocess (ffmpeg or transcriber_rs) so GUI cancel can abort promptly."""
    if cancel_event is None:
        return
    key = id(cancel_event)
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.setdefault(key, set()).add(proc)


def unregister_active_process(cancel_event: Optional[threading.Event], proc: subprocess.Popen) -> None:
    """Remove a finished subprocess from the cancel_event tracking table."""
    if cancel_event is None:
        return
    key = id(cancel_event)
    with _ACTIVE_PROCS_LOCK:
        bucket = _ACTIVE_PROCS.get(key)
        if bucket is not None:
            bucket.discard(proc)
            if not bucket:
                _ACTIVE_PROCS.pop(key, None)


def terminate_processes_for_event(cancel_event: Optional[threading.Event]) -> None:
    """Force-terminate any active subprocesses (and child trees) associated with cancel_event."""
    if cancel_event is None:
        return
    key = id(cancel_event)
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS.get(key, ()))
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    for proc in procs:
        if proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        capture_output=True,
                        creationflags=creationflags,
                        timeout=3,
                    )
                else:
                    proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


class MediaError(Exception):
    """Base error for media inspection or decoding failures."""


class DependencyMissingError(MediaError):
    """Raised when ffmpeg or ffprobe is not available on PATH."""


class NoAudioStreamError(MediaError):
    """Raised when a media file contains no decodable audio stream."""


class MediaDecodeError(MediaError):
    """Raised when ffmpeg fails to decode audio from a media file."""


class MediaCancelledError(MediaError):
    """Raised when streaming is cancelled via cancel_event."""


@dataclass
class MediaInfo:
    """Metadata probed from an audio or video file."""

    path: Path
    file_name: str
    file_size: int
    mtime_ns: int
    is_video: bool
    format_name: str
    duration_seconds: Optional[float]
    audio_codec: str
    sample_rate: Optional[int]
    channels: Optional[int]
    has_audio: bool


@dataclass
class AudioChunk:
    """A single decoded mono 16kHz float32 audio chunk with exact sample offsets."""

    chunk_index: int
    start_sample: int
    end_sample: int
    sample_rate: int
    audio: np.ndarray  # float32 in [-1.0, 1.0]

    @property
    def start_seconds(self) -> float:
        return self.start_sample / float(self.sample_rate)

    @property
    def end_seconds(self) -> float:
        return self.end_sample / float(self.sample_rate)

    @property
    def duration_seconds(self) -> float:
        return (self.end_sample - self.start_sample) / float(self.sample_rate)


def require_ffmpeg() -> Tuple[str, str]:
    """Verify ffmpeg and ffprobe are available and return their resolved paths."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        missing = []
        if not ffmpeg:
            missing.append("ffmpeg")
        if not ffprobe:
            missing.append("ffprobe")
        raise DependencyMissingError(
            f"Missing required tool(s): {', '.join(missing)}. Please install FFmpeg and add it to PATH."
        )
    return ffmpeg, ffprobe


def _natural_key_str(text: str) -> List[object]:
    parts = re.split(r"(\d+)", text.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def natural_sort_key(path: Path) -> List[object]:
    """Sort filenames naturally so '2.aac' comes before '10.aac'."""
    return _natural_key_str(path.name)


def discover_media_files(inputs: Sequence[Path], recursive: bool = False) -> List[Path]:
    """Expand files and directories into a deduplicated, naturally sorted list of media files."""
    found: List[Path] = []
    seen = set()

    def _add(p: Path) -> None:
        resolved = p.resolve()
        if resolved in seen:
            return
        if not resolved.is_file():
            return
        if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return
        seen.add(resolved)
        found.append(resolved)

    for item in inputs:
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")
        if path.is_file():
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise MediaError(
                    f"Unsupported file extension ({path.suffix}): {path.name}"
                )
            _add(path)
        elif path.is_dir():
            pattern = "**/*" if recursive else "*"
            dir_files = [p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
            dir_files.sort(
                key=lambda p: (
                    tuple(_natural_key_str(part) for part in p.parent.resolve().parts),
                    natural_sort_key(p),
                )
            )
            for p in dir_files:
                _add(p)

    return found


def probe_media(path: Path) -> MediaInfo:
    """Inspect a media file using ffprobe and validate that it has an audio stream."""
    _, ffprobe = require_ffmpeg()
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"File not found: {resolved}")

    stat = resolved.stat()
    if stat.st_size == 0:
        raise MediaError(f"File is empty (0 bytes): {resolved.name}")

    cmd = [
        ffprobe,
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(resolved),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"Timed out while probing file: {resolved.name}") from exc

    if res.returncode != 0:
        detail = (res.stderr or "").strip().splitlines()
        msg = detail[-1] if detail else f"ffprobe exit code {res.returncode}"
        raise MediaError(f"Failed to probe file '{resolved.name}': {msg}")

    try:
        payload = json.loads(res.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError(f"Invalid ffprobe JSON output for '{resolved.name}'") from exc

    streams = payload.get("streams", []) or []
    fmt = payload.get("format", {}) or []
    if isinstance(fmt, list):
        fmt = {}

    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not audio_streams:
        raise NoAudioStreamError(
            f"File '{resolved.name}' contains no audio stream."
        )

    a0 = audio_streams[0]
    dur_raw = fmt.get("duration") or a0.get("duration")
    duration: Optional[float] = None
    if dur_raw not in (None, "", "N/A"):
        try:
            val = float(dur_raw)
            if val > 0 and np.isfinite(val):
                duration = val
        except (TypeError, ValueError):
            duration = None

    sr: Optional[int] = None
    if a0.get("sample_rate") not in (None, "", "N/A"):
        try:
            sr = int(a0["sample_rate"])
        except (TypeError, ValueError):
            sr = None

    channels: Optional[int] = None
    if a0.get("channels") is not None:
        try:
            channels = int(a0["channels"])
        except (TypeError, ValueError):
            channels = None

    is_video = bool(video_streams) or resolved.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS

    return MediaInfo(
        path=resolved,
        file_name=resolved.name,
        file_size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        is_video=is_video,
        format_name=str(fmt.get("format_name", "")),
        duration_seconds=duration,
        audio_codec=str(a0.get("codec_name", "unknown")),
        sample_rate=sr,
        channels=channels,
        has_audio=True,
    )


def find_silence_split_sample(
    samples_int16: np.ndarray,
    target_sample: int,
    search_window_samples: int,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> int:
    """Choose the lowest-energy split sample near target_sample to avoid cutting mid-word."""
    native_split = cpp_find_silence_split_sample(
        samples_int16,
        target_sample=target_sample,
        search_window_samples=search_window_samples,
        sample_rate=sample_rate,
    )
    if native_split is not None:
        return native_split

    n = len(samples_int16)
    if n == 0:
        return 0

    low = max(1, target_sample - search_window_samples)
    high = min(n, target_sample + search_window_samples)
    if high <= low:
        return min(n, max(1, target_sample))

    frame_len = max(1, int(0.20 * sample_rate))  # 200 ms energy window
    hop_len = max(1, int(0.10 * sample_rate))    # 100 ms step

    region = samples_int16[low:high].astype(np.float32)
    if len(region) <= frame_len:
        return min(n, max(1, target_sample))

    # Compute frame RMS via prefix sum of squares (O(window), exact and fast)
    sq = region * region
    csum = np.empty(len(sq) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    starts = np.arange(0, len(region) - frame_len + 1, hop_len)
    energies = (csum[starts + frame_len] - csum[starts]) / float(frame_len)
    min_energy = float(energies.min())

    # On near-ties (e.g. long silence), pick the quiet point closest to target_sample
    tie_thresh = min_energy * 1.15 + 1.0  # tiny epsilon handles digital silence (0.0)
    candidate_indices = np.where(energies <= tie_thresh)[0]
    mids = low + starts[candidate_indices] + frame_len // 2
    best_idx = int(np.argmin(np.abs(mids - target_sample)))
    return int(mids[best_idx])


def _bytes_to_float32(raw: bytes | bytearray) -> np.ndarray:
    """Convert signed 16-bit little-endian PCM bytes into contiguous float32 in [-1.0, 1.0]."""
    usable = len(raw) - (len(raw) % BYTES_PER_SAMPLE)
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    arr = np.frombuffer(raw, dtype=np.int16, count=usable // BYTES_PER_SAMPLE)
    native = cpp_int16_to_float32(arr)
    if native is not None:
        return native
    return arr.astype(np.float32) / 32768.0


def iter_audio_chunks(
    media_path: Path,
    chunk_seconds: float = 300.0,
    search_window_seconds: float = 20.0,
    skip_until_sample: int = 0,
    start_chunk_index: int = 0,
    start_seconds: float = 0.0,
    max_seconds: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    on_decode_warning: Optional[Callable[[str], None]] = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Iterator[AudioChunk]:
    """Stream decoded 16kHz mono float32 chunks from ffmpeg with constant RAM usage.

    Handles raw ADTS .aac streams and huge multi-GB screen recordings (.mkv/.mp4)
    in a single sequential pass while ignoring video/subtitle/data streams.
    """
    ffmpeg, _ = require_ffmpeg()
    if not np.isfinite(chunk_seconds) or chunk_seconds < 1.0:
        raise ValueError("chunk_seconds must be a finite number >= 1.0")
    if not np.isfinite(search_window_seconds) or search_window_seconds < 0.0:
        raise ValueError("search_window_seconds must be a finite number >= 0.0")
    if not np.isfinite(start_seconds) or start_seconds < 0.0:
        raise ValueError("start_seconds must be a finite number >= 0.0")
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0.0):
        raise ValueError("max_seconds must be a finite number > 0.0")

    effective_window = min(search_window_seconds, chunk_seconds * 0.25)
    target_samples = max(sample_rate, int(round(chunk_seconds * sample_rate)))
    window_samples = int(round(effective_window * sample_rate))
    max_buf_samples = target_samples + window_samples
    max_buf_bytes = max_buf_samples * BYTES_PER_SAMPLE

    max_total_samples: Optional[int] = None
    if max_seconds is not None:
        max_total_samples = max(1, int(round(max_seconds * sample_rate)))

    # Build ffmpeg command: place -ss after -i for frame/sample accuracy on raw ADTS .aac,
    # and map the first audio stream explicitly so decoding matches probe_media().
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-i", str(media_path),
    ]
    if start_seconds > 0.0:
        cmd.extend(["-ss", f"{start_seconds:.3f}"])
    if max_seconds is not None:
        cmd.extend(["-t", f"{max_seconds:.3f}"])
    cmd.extend([
        "-map", "0:a:0",
        "-vn", "-sn", "-dn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "s16le",
        "pipe:1",
    ])

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1024 * 1024,
        creationflags=creationflags,
    )
    cancel_key = id(cancel_event) if cancel_event is not None else None
    if cancel_key is not None:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.setdefault(cancel_key, set()).add(proc)
        if cancel_event and cancel_event.is_set():
            proc.terminate()

    stderr_chunks: List[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        total = 0
        while True:
            data = proc.stderr.read(4096)
            if not data:
                break
            if total < 64 * 1024:
                stderr_chunks.append(data)
                total += len(data)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    total_emitted_samples = 0
    total_read_bytes = 0
    chunk_idx = start_chunk_index
    buf = bytearray()
    read_block = 512 * 1024  # 512 KB (~16s of 16kHz int16)
    cancelled = False
    completed_cleanly = False
    hit_max_cap = False

    def _terminate_proc() -> None:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    try:
        assert proc.stdout is not None

        # Step 1: Fast sequential skip for resume (guarantees deterministic offsets even for ADTS .aac)
        bytes_to_skip = max(0, skip_until_sample * BYTES_PER_SAMPLE)
        while bytes_to_skip > 0:
            if cancel_event and cancel_event.is_set():
                cancelled = True
                raise MediaCancelledError("Audio decoding cancelled by user.")
            want = min(read_block, bytes_to_skip)
            discarded = proc.stdout.read(want)
            if cancel_event and cancel_event.is_set():
                cancelled = True
                raise MediaCancelledError("Audio decoding cancelled by user.")
            if not discarded:
                break
            bytes_to_skip -= len(discarded)
            total_read_bytes += len(discarded)

        if skip_until_sample > 0 and bytes_to_skip > 0:
            # File ended before reaching skip_until_sample (unexpected truncation)
            completed_cleanly = True
            return

        current_start_sample = skip_until_sample
        remaining_cap_bytes = (
            max(0, (max_total_samples - current_start_sample) * BYTES_PER_SAMPLE)
            if max_total_samples is not None
            else None
        )

        # Step 2: Stream chunks with silence-aware boundaries
        while True:
            if cancel_event and cancel_event.is_set():
                cancelled = True
                raise MediaCancelledError("Audio decoding cancelled by user.")

            to_read = read_block
            if remaining_cap_bytes is not None:
                if remaining_cap_bytes <= 0:
                    hit_max_cap = True
                    break
                to_read = min(to_read, remaining_cap_bytes)

            data = proc.stdout.read(to_read)
            if cancel_event and cancel_event.is_set():
                cancelled = True
                raise MediaCancelledError("Audio decoding cancelled by user.")
            if not data:
                break

            buf.extend(data)
            if remaining_cap_bytes is not None:
                remaining_cap_bytes -= len(data)
            total_read_bytes += len(data)

            while len(buf) >= max_buf_bytes:
                usable_samples = len(buf) // BYTES_PER_SAMPLE
                samples_i16 = np.frombuffer(buf, dtype=np.int16, count=usable_samples)
                split_sample = find_silence_split_sample(
                    samples_i16,
                    target_sample=target_samples,
                    search_window_samples=window_samples,
                    sample_rate=sample_rate,
                )
                del samples_i16  # Release buffer view before resizing bytearray
                split_bytes = split_sample * BYTES_PER_SAMPLE
                raw_chunk = bytes(buf[:split_bytes])
                del buf[:split_bytes]

                audio_f32 = _bytes_to_float32(raw_chunk)
                end_sample = current_start_sample + len(audio_f32)
                total_emitted_samples += len(audio_f32)
                yield AudioChunk(
                    chunk_index=chunk_idx,
                    start_sample=current_start_sample,
                    end_sample=end_sample,
                    sample_rate=sample_rate,
                    audio=audio_f32,
                )
                chunk_idx += 1
                current_start_sample = end_sample

        # Step 3: Flush final trailing buffer
        if cancel_event and cancel_event.is_set():
            cancelled = True
            raise MediaCancelledError("Audio decoding cancelled by user.")
        usable_bytes = len(buf) - (len(buf) % BYTES_PER_SAMPLE)
        if usable_bytes > 0:
            audio_f32 = _bytes_to_float32(buf[:usable_bytes])
            if len(audio_f32) >= int(0.1 * sample_rate) or (total_emitted_samples == 0 and skip_until_sample == 0):
                end_sample = current_start_sample + len(audio_f32)
                total_emitted_samples += len(audio_f32)
                yield AudioChunk(
                    chunk_index=chunk_idx,
                    start_sample=current_start_sample,
                    end_sample=end_sample,
                    sample_rate=sample_rate,
                    audio=audio_f32,
                )
                current_start_sample = end_sample
        buf.clear()
        completed_cleanly = True
    finally:
        if cancel_key is not None:
            with _ACTIVE_PROCS_LOCK:
                bucket = _ACTIVE_PROCS.get(cancel_key)
                if bucket is not None:
                    bucket.discard(proc)
                    if not bucket:
                        _ACTIVE_PROCS.pop(cancel_key, None)
        if cancel_event and cancel_event.is_set():
            cancelled = True
        if cancelled or not completed_cleanly or hit_max_cap:
            _terminate_proc()
        if proc.stdout:
            proc.stdout.close()
        ret = proc.wait()
        stderr_thread.join(timeout=5)
        if proc.stderr:
            proc.stderr.close()

        if not cancelled and completed_cleanly:
            total_read_samples = total_read_bytes // BYTES_PER_SAMPLE
            stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            if ret != 0 and not hit_max_cap:
                if total_read_samples == 0:
                    raise MediaDecodeError(
                        f"Failed to decode audio from '{media_path.name}': {stderr_text or f'ffmpeg exit code {ret}'}"
                    )
                warn = (
                    f"Decoder warning at end of '{media_path.name}' (code {ret}): "
                    f"{(stderr_text.splitlines()[-1] if stderr_text else 'possible truncated stream')}"
                )
                logger.warning(warn)
                if on_decode_warning:
                    on_decode_warning(warn)
            elif total_read_samples == 0 and skip_until_sample == 0:
                raise MediaDecodeError(
                    f"No decodable audio samples found in '{media_path.name}'."
                )
