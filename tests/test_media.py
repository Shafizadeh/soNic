"""Integration tests for media discovery, probing, and silence-aware ffmpeg streaming."""

from pathlib import Path
import subprocess
import threading
import wave

import numpy as np
import pytest

from transcriber.media import (
    MediaCancelledError,
    MediaDecodeError,
    MediaError,
    NoAudioStreamError,
    discover_media_files,
    find_silence_split_sample,
    iter_audio_chunks,
    natural_sort_key,
    probe_media,
)


def _write_wav_with_silence(path: Path, segments_sec: list[tuple[float, bool]], sr: int = 16000) -> None:
    """Create a mono 16-bit PCM WAV consisting of alternating tones (True) and silence (False)."""
    parts = []
    for dur, is_tone in segments_sec:
        n = int(round(dur * sr))
        if is_tone:
            t = np.arange(n, dtype=np.float32) / sr
            arr = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
        else:
            arr = np.zeros(n, dtype=np.int16)
        parts.append(arr)
    audio = np.concatenate(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.tobytes())


def _ffmpeg_run(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], check=True)


def test_natural_sort_and_discovery(tmp_path: Path):
    for name in ("1.aac", "10.aac", "2.aac", "notes.txt", "slides.pdf"):
        (tmp_path / name).write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "3.mkv").write_bytes(b"y")

    non_rec = discover_media_files([tmp_path], recursive=False)
    assert [p.name for p in non_rec] == ["1.aac", "2.aac", "10.aac"]

    rec = discover_media_files([tmp_path, tmp_path / "1.aac"], recursive=True)
    assert [p.name for p in rec] == ["1.aac", "2.aac", "10.aac", "3.mkv"]

    assert sorted([Path("10.aac"), Path("2.aac"), Path("1.aac")], key=natural_sort_key) == [
        Path("1.aac"), Path("2.aac"), Path("10.aac")
    ]

    with pytest.raises(FileNotFoundError):
        discover_media_files([tmp_path / "does_not_exist.aac"])

    with pytest.raises(MediaError):
        discover_media_files([tmp_path / "notes.txt"])


def test_find_silence_split_sample_picks_quiet_gap():
    sr = 16000
    t = np.arange(sr * 10, dtype=np.float32) / sr
    sig = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    # Place silence between 4.0s and 4.6s, while target is 5.0s with +/- 1.5s window
    sig[int(4.0 * sr) : int(4.6 * sr)] = 0
    split = find_silence_split_sample(sig, target_sample=5 * sr, search_window_samples=int(1.5 * sr), sample_rate=sr)
    assert 4.0 * sr <= split <= 4.6 * sr


def test_iter_audio_chunks_contiguous_and_resume_identical(tmp_path: Path):
    wav_path = tmp_path / "جلسه تستی با فاصله.wav"
    _write_wav_with_silence(
        wav_path,
        [
            (3.0, True),
            (0.8, False),
            (3.2, True),
            (0.8, False),
            (3.2, True),
        ],
    )
    info = probe_media(wav_path)
    assert info.has_audio is True
    assert info.is_video is False
    assert abs((info.duration_seconds or 0.0) - 11.0) < 0.05

    chunks = list(iter_audio_chunks(wav_path, chunk_seconds=4.0, search_window_seconds=1.5))
    assert len(chunks) >= 2
    expected_start = 0
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.start_sample == expected_start
        assert ch.end_sample > ch.start_sample
        expected_start = ch.end_sample
    assert expected_start == 11 * 16000

    # Resume from chunk 1 must yield exact same remainder audio samples
    resumed = list(
        iter_audio_chunks(
            wav_path,
            chunk_seconds=4.0,
            search_window_seconds=1.5,
            skip_until_sample=chunks[0].end_sample,
            start_chunk_index=1,
        )
    )
    assert len(resumed) == len(chunks) - 1
    for r_ch, orig_ch in zip(resumed, chunks[1:]):
        assert r_ch.chunk_index == orig_ch.chunk_index
        assert r_ch.start_sample == orig_ch.start_sample
        assert r_ch.end_sample == orig_ch.end_sample
        np.testing.assert_allclose(r_ch.audio, orig_ch.audio, atol=1e-6)


def test_screen_recording_mkv_and_adts_aac(tmp_path: Path):
    wav_path = tmp_path / "base.wav"
    _write_wav_with_silence(wav_path, [(2.0, True), (0.6, False), (2.4, True)])

    mkv_path = tmp_path / "ضبط صفحه آزمایشی.mkv"
    _ffmpeg_run([
        "-f", "lavfi", "-i", "color=c=black:s=160x120:r=5:d=5",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
        "-shortest", str(mkv_path),
    ])
    mkv_info = probe_media(mkv_path)
    assert mkv_info.is_video is True
    assert mkv_info.has_audio is True
    chunks = list(iter_audio_chunks(mkv_path, chunk_seconds=2.5, search_window_seconds=0.8))
    assert sum(len(c.audio) for c in chunks) > 4.5 * 16000

    # Raw ADTS .aac
    aac_path = tmp_path / "raw_voice.aac"
    _ffmpeg_run(["-i", str(wav_path), "-c:a", "aac", "-f", "adts", str(aac_path)])
    aac_info = probe_media(aac_path)
    assert aac_info.has_audio is True
    aac_chunks = list(iter_audio_chunks(aac_path, chunk_seconds=3.0, start_seconds=1.0, max_seconds=2.0))
    total_dur = sum(c.duration_seconds for c in aac_chunks)
    assert 1.8 <= total_dur <= 2.2


def test_invalid_media_edge_cases(tmp_path: Path):
    # 0-byte empty file
    empty = tmp_path / "empty.aac"
    empty.write_bytes(b"")
    with pytest.raises(MediaError):
        probe_media(empty)

    # Corrupt file
    corrupt = tmp_path / "corrupt.aac"
    corrupt.write_bytes(b"not valid audio data at all" * 50)
    with pytest.raises((MediaError, MediaDecodeError)):
        probe_media(corrupt)

    # Video without audio stream
    silent_vid = tmp_path / "no_audio.mkv"
    _ffmpeg_run([
        "-f", "lavfi", "-i", "color=c=blue:s=160x120:r=5:d=2",
        "-c:v", "libx264", "-preset", "ultrafast",
        str(silent_vid),
    ])
    with pytest.raises(NoAudioStreamError):
        probe_media(silent_vid)


def test_iter_audio_chunks_cancel_event(tmp_path: Path):
    wav_path = tmp_path / "cancel.wav"
    _write_wav_with_silence(wav_path, [(4.0, True)])
    ev = threading.Event()
    ev.set()
    with pytest.raises(MediaCancelledError):
        list(iter_audio_chunks(wav_path, chunk_seconds=2.0, cancel_event=ev))


def test_terminate_processes_during_decode_no_warning_or_partial_chunk(tmp_path: Path):
    from transcriber.media import terminate_processes_for_event

    wav_path = tmp_path / "long_cancel.wav"
    _write_wav_with_silence(wav_path, [(6.0, True)])
    ev = threading.Event()
    warnings = []
    yielded = []

    def _cancel_soon() -> None:
        import time

        time.sleep(0.05)
        ev.set()
        terminate_processes_for_event(ev)

    t = threading.Thread(target=_cancel_soon)
    t.start()
    # Even if first chunk isn't yielded yet or is between chunks, cancelling must raise
    # MediaCancelledError (not return cleanly or emit truncation warnings).
    with pytest.raises(MediaCancelledError):
        for ch in iter_audio_chunks(
            wav_path,
            chunk_seconds=20.0,
            skip_until_sample=32000,
            cancel_event=ev,
            on_decode_warning=warnings.append,
        ):
            yielded.append(ch)
            ev.set()
            terminate_processes_for_event(ev)
    t.join(timeout=5)
    assert warnings == []
    assert yielded == []


def test_iter_audio_chunks_max_seconds_no_warning_and_first_audio_stream(tmp_path: Path):
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    _write_wav_with_silence(wav_a, [(4.0, True)])
    _write_wav_with_silence(wav_b, [(4.0, False)])
    multi_mkv = tmp_path / "multi_audio.mkv"
    # Stream 0: mono 440Hz tone (low bitrate), Stream 1: stereo silence (higher channel count)
    _ffmpeg_run([
        "-f", "lavfi", "-i", "color=c=black:s=160x120:r=5:d=4",
        "-i", str(wav_a),
        "-i", str(wav_b),
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a:0", "aac", "-ac:a:0", "1",
        "-c:a:1", "aac", "-ac:a:1", "2",
        "-shortest", str(multi_mkv),
    ])
    warnings = []
    chunks = list(iter_audio_chunks(multi_mkv, chunk_seconds=2.0, max_seconds=2.5, on_decode_warning=warnings.append))
    assert warnings == []
    assert sum(c.duration_seconds for c in chunks) == pytest.approx(2.5, abs=0.05)
    # Must have selected stream 0 (tone with RMS > 0.1), not stereo silence stream 1
    rms = float(np.sqrt(np.mean(chunks[0].audio ** 2)))
    assert rms > 0.1
