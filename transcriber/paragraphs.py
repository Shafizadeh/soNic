"""Text post-processing, paragraph grouping, timestamp formatting, and BiDi run splitting."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Persian/Arabic Unicode blocks (including Arabic Presentation Forms and Extended)
_RTL_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF\u0590-\u05FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")

# Contiguous LTR technical/English span inside an RTL sentence.
# Handles:
#   - Standard Latin terms & multi-word phrases: "Capillary Electrophoresis", "LC-MS/MS", "A260/A280"
#   - Digit-prefixed identifiers & prime notation: "10x Genomics Chromium", "5'-prime", "3'-O-azidomethyl", "30°C", "5 prime"
#   - Numbers tightly or space-coupled with scientific/data units: "100 µL", "25 °C", "2.5 mM", "10% SDS", "1,000 bp", "132.24 MB"
#   - Windows/POSIX/UNC paths & digit-prefixed filenames: "D:\test\1.aac", ".\out\2.mkv", "1.aac"
#   - Contractions/possessives: "Sanger's method", "Alzheimer's disease"
#   - Internal ASCII commas inside English lists: "diversity, and body, receptor", "PCR, qPCR"
_SCI_UNIT_PATTERN = (
    r"(?:µ[A-Za-z]+|μ[A-Za-z]+|°[CFK]?|%"
    r"|(?:KiB|MiB|GiB|TiB|PiB|KB|kB|MB|GB|TB|PB|B|dBFS|dBm|dB|THz|GHz|kbps|Kbps|Mbps|Gbps|Tbps|SDS|Tris|EDTA|PBS|BSA|DNA|RNA|PCR|ELISA|kDa)(?![A-Za-z])"
    r"|[kKmMnNpPfFdDcC]?(?:mol|M|L|l|g|m|s|Hz|Pa|eV|V|A|W|Da|bp|kb|Mb|Gb|rpm|bar|prime)(?![A-Za-z]))"
)
_NEG_PREFIX = r"(?:(?<![A-Za-z0-9\u0600-\u06FF])[\-\u2212])?"
_PATH_CHAR = r"[A-Za-z0-9_.\-\\/+:#%&~@]"
_PATH_PAREN = r"\([A-Za-z0-9_.\-+ ]+\)(?=[\\/]|\.[A-Za-z][A-Za-z0-9]*)"
_PATH_PART = r"(?:" + _PATH_PAREN + r"|" + _PATH_CHAR + r")"
_WIN_OR_REL_PATH = r"(?:[A-Za-z]:[\\/]" + _PATH_PART + r"*|(?:\\\\|\.{1,2}[\\/])" + _PATH_PART + r"+)"
_DIGIT_FILENAME = r"[0-9]+(?:[._\-][A-Za-z0-9]+)*\.[A-Za-z][A-Za-z0-9]*"
_PATH_CONT = (
    r"(?:\s+"
    r"(?:"
    + _WIN_OR_REL_PATH
    + r"|" + _PATH_PAREN + _PATH_PART + r"*"
    + r"|[0-9]+[\\/]" + _PATH_PART + r"*"
    + r"|" + _DIGIT_FILENAME
    + r"|[A-Za-z][A-Za-z0-9_.\-/\\+:#%µμ°'’]*"
    + r"))"
)
_FULL_PATH_SPAN = _WIN_OR_REL_PATH + _PATH_CONT + r"*"
_LTR_ATOM = (
    r"(?:"
    + _NEG_PREFIX + r"[0-9]+(?:[.,][0-9]+)*\s*['’](?:[\-–]\s*|\s*)[A-Za-z][A-Za-z0-9_.\-/\\+:#%µμ°'’]*"
    r"|" + _NEG_PREFIX + r"[0-9]+(?:[.,][0-9]+)*\s*(?:°[CFK]?|µ[A-Za-z]+|μ[A-Za-z]+)"
    r"|" + _DIGIT_FILENAME
    + r"|[0-9]+(?:[.,][0-9]+)*[A-Za-z][A-Za-z0-9_.\-/\\+:#%µμ°'’]*"
    r"|" + _NEG_PREFIX + r"[0-9]+(?:[.,][0-9]+)*%?(?=\s+" + _SCI_UNIT_PATTERN + r")\s+" + _SCI_UNIT_PATTERN + r"(?:[./\-][A-Za-z0-9µμ°]+)*"
    r"|[A-Za-z][A-Za-z0-9_.\-/\\+:#%µμ°'’]*"
    r")"
)
_LTR_CONT = (
    r"(?:"
    + _FULL_PATH_SPAN
    + r"|[A-Za-z][A-Za-z0-9_.\-/\\+:#%µμ°'’]*"
    r"|" + _NEG_PREFIX + r"[0-9]+(?:[.,][0-9]+)*\s*['’](?:[\-–]\s*|\s*)[A-Za-z][A-Za-z0-9_.\-/\\+:#%µμ°'’]*"
    r"|" + _NEG_PREFIX + r"[0-9]+(?:[.,][0-9]+)*\s*(?:°[CFK]?|µ[A-Za-z]+|μ[A-Za-z]+)"
    r"|" + _DIGIT_FILENAME
    + r"|" + _NEG_PREFIX + r"[0-9]+(?:[.,][0-9]+)*%?(?=\s+" + _SCI_UNIT_PATTERN + r")\s+" + _SCI_UNIT_PATTERN + r"(?:[./\-][A-Za-z0-9µμ°]+)*"
    r"|[0-9]+(?:[.,/x×\-][0-9]+)*[A-Za-z%µμ°]*"
    r")"
)
_PATH_PREFIX_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|\.{1,2}[\\/])")
_LTR_EMBED_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:" + _FULL_PATH_SPAN + r"|" + _LTR_ATOM + r")"
    + r"(?:(?:\s+|,\s+|\s*=\s*)" + _LTR_CONT + r")*",
)

# Standalone ASCII number expressions inside RTL text (e.g., "12.5", "2024", "100-200")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?،؛؟])")


def format_timestamp(seconds: float, include_hours: bool = True) -> str:
    """Format seconds as HH:MM:SS (or MM:SS if under an hour and include_hours=False)."""
    if not math.isfinite(seconds) or seconds < 0:
        return "00:00:00" if include_hours else "00:00"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if include_hours or hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_duration_human(seconds: Optional[float]) -> str:
    """Format duration cleanly for document metadata tables."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "نامشخص / Unknown"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_file_size(num_bytes: int) -> str:
    """Format byte count as human-readable KB/MB/GB."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def normalize_transcript_text(text: str) -> str:
    """Clean whitespace and punctuation spacing without altering words or script."""
    cleaned = text.replace("\u200b", "").replace("\r", " ").replace("\n", " ").strip()
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned


def is_rtl_text(text: str, default_rtl: bool = False) -> bool:
    """Detect whether text is predominantly RTL (Persian/Arabic/Hebrew)."""
    rtl_count = len(_RTL_CHAR_RE.findall(text))
    latin_count = len(_LATIN_CHAR_RE.findall(text))
    if rtl_count == 0 and latin_count == 0:
        return default_rtl
    if rtl_count == 0:
        return False
    # If >= 25% of alphabetic characters are RTL, treat paragraph as RTL
    # (bilingual Persian lectures often contain lots of English technical nouns).
    return (rtl_count / (rtl_count + latin_count)) >= 0.25


def is_rtl_language(language_code: Optional[str], sample_text: str = "") -> bool:
    """Determine document direction from language code and/or sample transcript text."""
    code = (language_code or "").lower().strip()
    if code in {"fa", "fas", "per", "ar", "ara", "he", "heb", "ur", "urd", "ps", "ckb", "sd", "yi"}:
        return True
    if sample_text:
        return is_rtl_text(sample_text, default_rtl=False)
    return False


_INTRA_WORD_REPEAT_RE = re.compile(r"((?:[^\W\d_]|\u200c){2,12}?)\1{4,}")


def collapse_inline_repetition(text: str, max_phrase_words: int = 5, min_repeats: int = 6) -> str:
    """Trim runaway Whisper n-gram and intra-word syllable repetition loops inside a segment.

    Preserves legitimate short repetition (up to 2 occurrences) when a word/phrase
    repeats >= min_repeats consecutive times, and collapses intra-word letter
    loops (2-12 letter unit repeated >= 5 consecutive times).
    """
    text = _INTRA_WORD_REPEAT_RE.sub(r"\1", text)
    words = text.split()
    if len(words) < min_repeats:
        return text

    i = 0
    out: List[str] = []
    n = len(words)
    while i < n:
        collapsed = False
        for k in range(1, min(max_phrase_words, (n - i) // min_repeats) + 1):
            phrase = [w.lower().strip(",.;:!?،؛؟") for w in words[i : i + k]]
            if not any(phrase):
                continue
            repeats = 1
            while i + (repeats + 1) * k <= n:
                nxt = [w.lower().strip(",.;:!?،؛؟") for w in words[i + repeats * k : i + (repeats + 1) * k]]
                if nxt == phrase:
                    repeats += 1
                else:
                    break
            if repeats >= min_repeats:
                out.extend(words[i : i + k])
                out.extend(words[i + k : i + 2 * k])
                i += repeats * k
                collapsed = True
                break
        if not collapsed:
            out.append(words[i])
            i += 1
    return " ".join(out)


def deduplicate_segments(segments: Sequence[Dict[str, Any]], max_consecutive_identical: int = 2) -> List[Dict[str, Any]]:
    """Filter empty segments, trim inline loops, and drop runaway duplicate consecutive segments."""
    cleaned: List[Dict[str, Any]] = []
    last_norm = ""
    run_count = 0

    for seg in segments:
        raw_text = str(seg.get("text", ""))
        text = normalize_transcript_text(raw_text)
        if not text:
            continue
        text = collapse_inline_repetition(text)
        if not text:
            continue

        norm = re.sub(r"[\s,.;:!?،؛؟\-–—]+", "", text.lower())
        if norm and norm == last_norm:
            run_count += 1
            if run_count > max_consecutive_identical:
                continue
        else:
            last_norm = norm
            run_count = 1

        new_seg = dict(seg)
        new_seg["text"] = text
        cleaned.append(new_seg)

    return cleaned


def split_bidi_runs(text: str, paragraph_rtl: bool) -> List[Tuple[str, bool]]:
    """Split text into (substring, is_rtl) tuples for clean OpenXML rendering.

    For LTR paragraphs, returns a single LTR run.
    For RTL paragraphs, isolates contiguous English/Latin technical spans as LTR runs
    while keeping surrounding punctuation in the RTL run so Word mirrors brackets properly.
    """
    if not text:
        return []
    if not paragraph_rtl:
        return [(text, False)]

    runs: List[Tuple[str, bool]] = []
    pos = 0
    for match in _LTR_EMBED_RE.finditer(text):
        start, end = match.span()
        # Trim trailing sentence punctuation so RTL punctuation remains mirrored/RTL
        span_text = text[start:end]
        if _PATH_PREFIX_RE.match(span_text):
            trimmed = span_text.rstrip(".,;:!?’'")
        else:
            trimmed = span_text.rstrip(".,;:!?/\\-_:’'")
        if not trimmed or not _LATIN_CHAR_RE.search(trimmed):
            continue
        end = start + len(trimmed)

        if start > pos:
            runs.append((text[pos:start], True))
        runs.append((text[start:end], False))
        pos = end

    if pos < len(text):
        runs.append((text[pos:], True))

    return runs if runs else [(text, True)]


@dataclass
class TranscriptParagraph:
    """A grouped block of consecutive transcript segments."""

    start: float
    end: float
    text: str
    segment_count: int


def group_segments_into_paragraphs(
    segments: Sequence[Dict[str, Any]],
    pause_threshold_seconds: float = 2.0,
    max_paragraph_seconds: float = 75.0,
    max_paragraph_chars: int = 900,
) -> List[TranscriptParagraph]:
    """Group Whisper segments into readable paragraphs for DOCX output.

    Starts a new paragraph when:
      - silence gap >= pause_threshold_seconds, OR
      - paragraph duration would exceed max_paragraph_seconds, OR
      - paragraph character length would exceed max_paragraph_chars (preferring sentence boundaries).
    """
    valid = [s for s in segments if normalize_transcript_text(str(s.get("text", "")))]
    if not valid:
        return []

    paragraphs: List[TranscriptParagraph] = []
    cur_texts: List[str] = []
    cur_start = float(valid[0].get("start", 0.0))
    cur_end = float(valid[0].get("end", cur_start))
    cur_chars = 0

    def _flush() -> None:
        if not cur_texts:
            return
        joined = normalize_transcript_text(" ".join(cur_texts))
        if joined:
            paragraphs.append(
                TranscriptParagraph(
                    start=cur_start,
                    end=cur_end,
                    text=joined,
                    segment_count=len(cur_texts),
                )
            )

    for seg in valid:
        text = normalize_transcript_text(str(seg.get("text", "")))
        start = float(seg.get("start", cur_end))
        end = float(seg.get("end", start))

        if not cur_texts:
            cur_texts = [text]
            cur_start = start
            cur_end = max(start, end)
            cur_chars = len(text)
            continue

        gap = start - cur_end
        projected_duration = max(end, cur_end) - cur_start
        projected_chars = cur_chars + 1 + len(text)
        prev_ended_sentence = cur_texts[-1].endswith((".", "!", "?", "؟", "؛"))

        should_break = (
            gap >= pause_threshold_seconds
            or projected_duration > max_paragraph_seconds
            or projected_chars > max_paragraph_chars
            or (prev_ended_sentence and projected_chars > int(max_paragraph_chars * 0.65))
        )

        if should_break:
            _flush()
            cur_texts = [text]
            cur_start = start
            cur_end = max(start, end)
            cur_chars = len(text)
        else:
            cur_texts.append(text)
            cur_end = max(cur_end, end)
            cur_chars = projected_chars

    _flush()
    return paragraphs
