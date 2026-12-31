<p align="center">
  <img src="assets/soNic.svg" alt="soNic logo" width="320">
</p>

<p align="center">
  <strong>soNic</strong> — High-speed offline-first Voice &amp; Screen Transcriber with native <strong>Rust + C++20 AVX2</strong> acceleration, optional <strong>Gemini 4 Neon</strong> contextual sentence repair, and publication-quality <strong>RTL/LTR `.docx`</strong> output.
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-223BF5">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-334155">
  <img alt="Engine" src="https://img.shields.io/badge/default%20engine-TinyASR%20(offline)-059669">
  <img alt="Native" src="https://img.shields.io/badge/native-Rust%20%2B%20C%2B%2B20%20AVX2-9A14C7">
</p>

---

## Highlights

1. **TinyASR Offline Engine (Default — Zero API Key Required)**:
   - Powered by vendored **`tinyasr`** (`native/tinyasr_vendor` + `native/tinyasr_rs` -> `native/bin/tinyasr_rs.exe`), pure Rust stdlib with zero external crate dependencies.
   - Uses quantized INT4 Zipformer models (`models/tinyasr/fa.tzf` default for Persian, `en-fa.tzf` for English/auto-detect) + `silero_vad.onnx` + `tinypar.tpar` (automatic paragraphing) + `tinylid.bin` (78-language auto-detection).
   - Persistent `serve` subprocess streams 16 kHz `f32le` PCM in 64 KiB slices with bounded memory, live piece streaming into the GUI preview tab, and instant cancellation.
   - Measured on real lecture recordings (`1.aac–5.aac`, `10:00–11:00`): dedicated `fa.tzf` achieved **743 vs 621 words** over bilingual `en-fa.tzf` at **16×–22× realtime** on CPU (vs ~0.6×–2.2× realtime for `faster-whisper large-v3-turbo`).
   - *Tradeoff*: TinyASR is an offline ASR model (not an LLM sentence editor), so embedded English technical terms in Persian speech are transcribed phonetically in Persian script unless you switch to `gemini` or `hybrid` mode with an API key (or run `--review-checkpoint`).

2. **Modern Desktop GUI with System / Light / Dark Theme Switcher (`transcriber/gui.py`)**:
   - Features the **soNic** brand identity, crisp header wordmark, tri-color wave accent ribbon, two-column workspace (Media Queue + Glossary alongside tabbed `Engine & Model` / `Word Output (.docx)` / `LLM & API` settings), progress dock with percentage readouts, and theme-matched `Live Transcript Preview`, `Execution Log`, and `LLM Revisions` tabs.
   - **OS-aware theme switcher (`System | Light | Dark`)** in the top-right header bar:
     - Defaults to **`System`** (automatically follows Windows `AppsUseLightTheme` / macOS appearance and updates live when the OS switches, including Windows 10/11 DWM titlebar dark mode).
     - Clicking `Light` or `Dark` overrides the theme immediately and persists the preference per user under `%APPDATA%\soNic\settings.json` (or `$XDG_CONFIG_HOME/sonic/settings.json`).
   - In Dark mode, the transparent `soNic_wordmark_header_dark.png` logo sits directly on the dark header surface (no white plate).
   - While processing, the header logo smoothly swaps to a 24-frame animated 3-wave voice mark (`soNic_processing_strip.png`), and Windows taskbar/titlebar icons use the transparent 3-wave `soNic.ico` mark with an explicit `AppUserModelID`.
   - 100% English UI chrome, defaulting to **TinyASR (Offline, Fast - No API Key)**.

3. **Hybrid Native Acceleration (C++20 AVX2 + Rust + Python)**:
   - **C++20 SIMD DSP (`native/audio_dsp.cpp` -> `native/bin/audio_dsp.dll`)**: Statically linked MinGW-w64 library with runtime AVX2 dispatch (`__builtin_cpu_supports("avx2")`) accelerating `int16 -> float32` PCM conversion, RMS energy checks, and silence-aware chunk boundary search.
   - **Rust Streaming Chunker & Parallel Encoder (`native/transcriber_rs/` -> `native/bin/transcriber_rs.exe`)**: Zero external crate dependencies. Streams 16 kHz mono PCM from `ffmpeg` in bounded memory, detects silence boundaries, and compresses chunks in parallel (`mp3`, `ogg`, `flac`, `wav`) for fast LLM uploads.
   - **Rust TinyASR Worker (`native/tinyasr_rs/` -> `native/bin/tinyasr_rs.exe`)**: Zero-dependency Rust worker wrapping vendored `tinyasr`.
   - **Python Orchestration & SDK**: `google-genai` Interactions API, `faster-whisper` offline fallback, `python-docx` RTL/BiDi OpenXML writer, and pure-stdlib Tkinter/ttk GUI.

4. **Optional LLM Transcription & Contextual Sentence Repair (`gemini-4-neon`, `thinking_level="high"`)**:
   - **Four Engine Modes**:
     - `tinyasr` (**default**, offline, zero API key): Fast INT4 Zipformer (`fa.tzf` for Persian, `en-fa.tzf` for English/auto) with Silero VAD, TinyPar paragraphing, TinyLID auto language detection, and shallow-fusion glossary biasing.
     - `local` (offline, zero API key): Local `faster-whisper` accelerated by the C++20 AVX2 DSP library.
     - `gemini` (API key required): Parallel compressed audio chunk transcription using **`gemini-4-neon`** (`thinking_level="high"`, supporting `low | medium | high | xhigh`; `minimal` is rejected), followed by explicit sentence-by-sentence contextual verification & repair.
     - `hybrid` (API key required): Offline local `faster-whisper` transcription followed by LLM sentence-by-sentence verification & repair.
   - Also supports OpenAI-compatible endpoints (`--llm-provider openai-compat --llm-base-url ...`).
   - Bilingual Persian + English code-switching preservation, contiguous parallel checkpointing, atomic review batch saving, and strict secret redaction (API keys are never written to checkpoints or logs).
   - Standalone checkpoint repair via `--review-checkpoint <path>`.

## Measured Benchmarks (Intel Core i3-1315U, 23.7 GB RAM, No NVIDIA GPU)

- **C++20 AVX2 (`audio_dsp.dll`) vs NumPy** (4.8M samples = 5 min @ 16 kHz, avg over 10 runs):
  - `int16 -> float32`: `8.86 ms` -> **`4.69 ms` (`1.89x` faster)**
  - `rms_float32`: `7.23 ms` -> **`1.10 ms` (`6.56x` faster, diff `3.88e-09`)**
  - `silence_split`: `4.77 ms` -> **`0.09 ms` (`51.86x` faster, exact sample match)**
- **Rust Parallel Streaming Chunker (`transcriber_rs.exe`)** on real `2. Final/1.aac` (`10:00–13:00`, 180s -> 3 silence-split MP3 chunks @ 48 kbps, `workers=4`):
  - **`3.22 s` total (`56.0x` realtime)**
  - **`1.03 MB` compressed MP3 vs `5.49 MB` raw PCM (`5.3x` smaller upload payload)**

## Prerequisites

- Python 3.10+ (`faster-whisper`, `google-genai`, `python-docx`, `numpy`; `pytest` for tests)
- `ffmpeg` and `ffprobe` on `PATH`
- For rebuilding native binaries: MinGW-w64 `g++` (C++20) and Rust (`rustup` `stable-x86_64-pc-windows-gnu`)
- For TinyASR offline models (uncompressed under `models/tinyasr/`): download `fa.tzf`, `en-fa.tzf`, `silero_vad.onnx`, `tinypar.tpar`, and `tinylid.bin` from [HuggingFace `TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR)
- For Gemini / Hybrid mode (optional): `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), or enter the key in the GUI's **LLM & API** tab

## Build Native Binaries

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\native\build.ps1
```

## Usage

### 1. Desktop GUI
Double-click `launch.bat`, or run:
```powershell
.venv\Scripts\python.exe -m transcriber.gui
```

### 2. CLI
Check native backends, TinyASR bundle status, and API key env detection:
```powershell
.venv\Scripts\python.exe transcribe_cli.py --native-info
```

Transcribe with TinyASR offline (default — no API key required; auto-picks `fa.tzf` for Persian, `en-fa.tzf` for English/auto):
```powershell
.venv\Scripts\python.exe transcribe_cli.py "D:\path\to\recordings" -o ".\output_docx" --language fa
```

Override TinyASR model/beam (e.g. bilingual `en-fa`, greedy `beam=1`):
```powershell
.venv\Scripts\python.exe transcribe_cli.py "D:\path\to\recordings" -o ".\output_docx" --engine tinyasr --tinyasr-model en-fa --tinyasr-beam 1
```

Transcribe with Gemini 4 Neon (High) + contextual sentence review (API key required):
```powershell
$env:GEMINI_API_KEY = "YOUR_KEY"
.venv\Scripts\python.exe transcribe_cli.py "D:\path\to\recordings" -o ".\output_docx" --engine gemini --llm-model gemini-4-neon --thinking-level high --llm-concurrency 4
```

Hybrid mode (offline Whisper + Gemini 4 Neon sentence repair):
```powershell
.venv\Scripts\python.exe transcribe_cli.py "D:\path\to\recordings" -o ".\output_docx" --engine hybrid --llm-model gemini-4-neon --thinking-level high
```

Repair an existing checkpoint JSON directly into a new `.docx`:
```powershell
.venv\Scripts\python.exe transcribe_cli.py --review-checkpoint "path\to\file.checkpoint.json" -o ".\reviewed_docx" --llm-model gemini-4-neon --thinking-level high
```

Fully offline local Whisper mode (no API key required):
```powershell
.venv\Scripts\python.exe transcribe_cli.py "D:\path\to\recordings" -o ".\output_docx" --engine local --language fa
```

## Testing

Python test suite:
```powershell
.venv\Scripts\python.exe -m pytest -v
```

Rust unit tests (`transcriber_rs` and `tinyasr_rs`):
```powershell
cd native\transcriber_rs
cargo test
cd ..\tinyasr_rs
cargo test
```

## License

**soNic** is licensed under the **[Apache License 2.0](LICENSE)**, matching the license of the vendored [`tinyasr`](https://github.com/dkaraush/tinyasr) library (`native/tinyasr_vendor/LICENSE`).

See [NOTICE](NOTICE) for third-party attributions (`tinyasr` — Apache-2.0, TinyASR models trained primarily on YODAS v3 — CC BY 3.0, and `Silero VAD` — MIT).

## Repository Brand Assets

The finalized **soNic** logo assets live in `assets/`:
- `assets/soNic.svg` & `assets/soNic_dark.svg` (primary & dark-mode transparent wordmarks); `assets/soNic_only.png` (legacy white-background raster wordmark)
- `assets/soNic_mark.svg`, `assets/soNic_icon.svg` & `assets/soNic_icon_dark.svg` (transparent 3-wave mark & rounded-square app icons)
- Rendered GUI PNGs, `assets/soNic_processing_strip.png`, & multi-resolution transparent `assets/soNic.ico` (regenerable via `scripts/render_gui_assets.py`); `assets/soNic_wordmark_plate.png` is kept for legacy compatibility
