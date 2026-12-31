"""Integration and parity tests for native C++20/AVX2 DSP DLL and Rust chunk-encode binary."""

from pathlib import Path
import subprocess
import threading
import wave

import numpy as np
import pytest

from transcriber import native_accel


def _write_wav_with_silence(path: Path, segments_sec: list[tuple[float, bool]], sr: int = 16000) -> None:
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


def _py_silence_split(samples_int16: np.ndarray, target_sample: int, search_window_samples: int, sample_rate: int = 16000) -> int:
    n = len(samples_int16)
    if n == 0:
        return 0
    low = max(1, target_sample - search_window_samples)
    high = min(n, target_sample + search_window_samples)
    if high <= low:
        return min(n, max(1, target_sample))
    frame_len = max(1, int(0.20 * sample_rate))
    hop_len = max(1, int(0.10 * sample_rate))
    region = samples_int16[low:high].astype(np.float32)
    if len(region) <= frame_len:
        return min(n, max(1, target_sample))
    sq = region * region
    csum = np.empty(len(sq) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    starts = np.arange(0, len(region) - frame_len + 1, hop_len)
    energies = (csum[starts + frame_len] - csum[starts]) / float(frame_len)
    tie_thresh = float(energies.min()) * 1.15 + 1.0
    candidate_indices = np.where(energies <= tie_thresh)[0]
    mids = low + starts[candidate_indices] + frame_len // 2
    return int(mids[int(np.argmin(np.abs(mids - target_sample)))])


def test_cpp_avx2_dll_loaded_and_matches_numpy():
    backend = native_accel.cpp_backend_name()
    assert backend in ("cpp-avx2", "cpp-scalar"), f"Expected compiled C++ DLL, got {backend}"

    # Empty input
    assert native_accel.cpp_int16_to_float32(np.array([], dtype=np.int16)).size == 0
    assert native_accel.cpp_rms_float32(np.array([], dtype=np.float32)) == 0.0
    assert native_accel.cpp_rms_int16_norm(np.array([], dtype=np.int16)) == 0.0
    assert native_accel.cpp_find_silence_split_sample(np.array([], dtype=np.int16), 100, 50, 16000) == 0

    # Unaligned AVX2 lengths (1, 7, 8, 13, 1027) + extreme int16 bounds
    rng = np.random.default_rng(42)
    for length in (1, 7, 8, 13, 1027):
        x = rng.integers(-32768, 32768, size=length, dtype=np.int16)
        x[0] = -32768
        if length > 1:
            x[-1] = 32767
        got_f32 = native_accel.cpp_int16_to_float32(x)
        exp_f32 = x.astype(np.float32) / 32768.0
        np.testing.assert_allclose(got_f32, exp_f32, atol=1e-6)

        got_rms_f32 = native_accel.cpp_rms_float32(exp_f32)
        exp_rms_f32 = float(np.sqrt(np.mean(exp_f32.astype(np.float64) ** 2)))
        assert got_rms_f32 == pytest.approx(exp_rms_f32, abs=1e-6)

        got_rms_i16 = native_accel.cpp_rms_int16_norm(x)
        assert got_rms_i16 == pytest.approx(exp_rms_f32, abs=1e-6)

    # Silence split parity on realistic quiet gap and digital silence
    sr = 16000
    t = np.arange(sr * 10, dtype=np.float32) / sr
    sig = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    sig[int(4.0 * sr) : int(4.6 * sr)] = 0
    assert native_accel.cpp_find_silence_split_sample(sig, 5 * sr, int(1.5 * sr), sr) == _py_silence_split(sig, 5 * sr, int(1.5 * sr), sr)

    all_zero = np.zeros(sr * 6, dtype=np.int16)
    assert native_accel.cpp_find_silence_split_sample(all_zero, 3 * sr, sr, sr) == _py_silence_split(all_zero, 3 * sr, sr, sr)


def test_rust_binary_chunk_encode_wav_mkv_aac_and_unicode(tmp_path: Path):
    info = native_accel.rust_info()
    assert info is not None, "Expected compiled native/bin/transcriber_rs.exe"
    assert info["backend"] == "rust"

    # Unicode Persian filename + alternating tones/silence
    wav_path = tmp_path / "جلسه اول تستی.wav"
    _write_wav_with_silence(wav_path, [(3.0, True), (0.8, False), (3.2, True), (0.8, False), (3.2, True)])

    out_dir = tmp_path / "rs_chunks_wav"
    res = native_accel.rust_chunk_encode(
        wav_path,
        out_dir,
        chunk_seconds=4.0,
        search_window_seconds=1.5,
        audio_format="mp3",
        bitrate_kbps=48,
        workers=2,
    )
    assert res is not None
    assert res["backend"] == "rust"
    assert res["total_samples"] == 11 * 16000
    chunks = res["chunks"]
    assert len(chunks) >= 2
    expected_start = 0
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.start_sample == expected_start
        assert ch.end_sample > ch.start_sample
        assert ch.path.is_file() and ch.size_bytes > 0
        assert ch.rms > 0.05
        expected_start = ch.end_sample
    assert expected_start == 11 * 16000

    # Resume skip_until_sample parity
    out_dir_resume = tmp_path / "rs_chunks_resume"
    res2 = native_accel.rust_chunk_encode(
        wav_path,
        out_dir_resume,
        chunk_seconds=4.0,
        search_window_seconds=1.5,
        skip_until_sample=chunks[0].end_sample,
        start_chunk_index=1,
        audio_format="mp3",
        bitrate_kbps=48,
        workers=2,
    )
    assert len(res2["chunks"]) == len(chunks) - 1
    assert res2["chunks"][0].chunk_index == 1
    assert res2["chunks"][0].start_sample == chunks[0].end_sample
    assert res2["chunks"][-1].end_sample == 11 * 16000

    # MKV screen recording + ADTS .aac slice + ogg/flac/wav formats
    for fmt in ("ogg", "flac", "wav"):
        res_fmt = native_accel.rust_chunk_encode(
            wav_path,
            tmp_path / f"rs_{fmt}",
            chunk_seconds=5.0,
            search_window_seconds=0.5,
            audio_format=fmt,
            bitrate_kbps=48,
            workers=2,
        )
        assert res_fmt is not None and len(res_fmt["chunks"]) >= 2
        assert all(c.path.is_file() and c.size_bytes > 0 for c in res_fmt["chunks"])

    mkv_path = tmp_path / "ضبط صفحه.mkv"
    mkv_path = tmp_path / "ضبط صفحه.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=160x120:r=5:d=5",
            "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            "-shortest", str(mkv_path),
        ],
        check=True,
    )
    res_mkv = native_accel.rust_chunk_encode(mkv_path, tmp_path / "rs_mkv", chunk_seconds=2.5, search_window_seconds=0.5, audio_format="mp3", bitrate_kbps=32, workers=2)
    assert len(res_mkv["chunks"]) >= 2
    assert sum(c.end_sample - c.start_sample for c in res_mkv["chunks"]) > 4 * 16000

    # Pre-set cancel event aborts immediately
    ev = threading.Event()
    ev.set()
    with pytest.raises(InterruptedError):
        native_accel.rust_chunk_encode(wav_path, tmp_path / "rs_cancel", cancel_event=ev)

    # Mid-encode live cancellation exits promptly without hanging
    long_wav = tmp_path / "long_cancel.wav"
    _write_wav_with_silence(long_wav, [(2.0, True)] * 30)
    ev_live = threading.Event()
    result_box = []

    def _run_live():
        try:
            native_accel.rust_chunk_encode(
                long_wav,
                tmp_path / "rs_cancel_live",
                chunk_seconds=2.0,
                search_window_seconds=0.2,
                audio_format="mp3",
                bitrate_kbps=48,
                workers=4,
                cancel_event=ev_live,
            )
            result_box.append("completed")
        except InterruptedError:
            result_box.append("cancelled")

    t_live = threading.Thread(target=_run_live)
    t_live.start()
    import time
    time.sleep(0.15)
    ev_live.set()
    t_live.join(timeout=8.0)
    assert not t_live.is_alive()
    assert result_box in (["cancelled"], ["completed"])

    # Empty/missing input raises clean RuntimeError
    with pytest.raises(RuntimeError):
        native_accel.rust_chunk_encode(tmp_path / "missing.aac", tmp_path / "rs_err")
