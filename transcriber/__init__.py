"""soNic — Voice & Screen Transcriber (TinyASR, Whisper, Gemini 4 Neon, Rust/C++20 AVX2, RTL/LTR DOCX)."""

__version__ = "2.0.0"

SUPPORTED_AUDIO_EXTENSIONS = {
    ".aac",
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".opus",
    ".flac",
    ".wma",
    ".amr",
    ".aiff",
    ".aif",
    ".3gp",
}

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mkv",
    ".mp4",
    ".mov",
    ".avi",
    ".webm",
    ".wmv",
    ".flv",
    ".m4v",
    ".ts",
    ".mts",
    ".m2ts",
    ".mpg",
    ".mpeg",
}

SUPPORTED_EXTENSIONS = SUPPORTED_AUDIO_EXTENSIONS | SUPPORTED_VIDEO_EXTENSIONS
