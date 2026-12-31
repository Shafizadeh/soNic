"""Unit tests for paragraphs, BiDi splitting, repetition guard, and formatting helpers."""

from transcriber.paragraphs import (
    collapse_inline_repetition,
    deduplicate_segments,
    format_duration_human,
    format_file_size,
    format_timestamp,
    group_segments_into_paragraphs,
    is_rtl_language,
    is_rtl_text,
    split_bidi_runs,
)


def test_format_timestamp_and_duration():
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(65.4) == "00:01:05"
    assert format_timestamp(3661.2) == "01:01:01"
    assert format_timestamp(-10) == "00:00:00"
    assert format_timestamp(float("nan")) == "00:00:00"
    assert format_timestamp(float("inf"), include_hours=False) == "00:00"
    assert format_timestamp(float("-inf")) == "00:00:00"
    assert format_timestamp(65, include_hours=False) == "01:05"
    assert format_timestamp(3665, include_hours=False) == "01:01:05"

    assert format_duration_human(None) == "نامشخص / Unknown"
    assert format_duration_human(float("nan")) == "نامشخص / Unknown"
    assert format_duration_human(float("inf")) == "نامشخص / Unknown"
    assert format_duration_human(float("-inf")) == "نامشخص / Unknown"
    assert format_duration_human(125) == "02:05"
    assert format_duration_human(5699.68) == "1:35:00"


def test_format_file_size():
    assert format_file_size(0) == "0 B"
    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2.00 KB"
    assert format_file_size(132 * 1024 * 1024) == "132.00 MB"
    assert format_file_size(3 * 1024**3) == "3.00 GB"


def test_rtl_detection():
    assert is_rtl_text("سلام به همه دانشجویان عزیز") is True
    assert is_rtl_text("Hello everyone welcome to the lecture") is False
    # Bilingual Persian lecture heavy on English biotech terms should still be RTL
    mixed = "در روش Capillary Electrophoresis یا Illumina SBS از ddNTP و adapter ligation استفاده می‌شود."
    assert is_rtl_text(mixed) is True
    assert is_rtl_text("12345 67890", default_rtl=True) is True
    assert is_rtl_text("12345 67890", default_rtl=False) is False

    assert is_rtl_language("fa") is True
    assert is_rtl_language("en") is False
    assert is_rtl_language(None, "این یک تست فارسی است") is True
    assert is_rtl_language(None, "This is an English test") is False


def test_split_bidi_runs_mixed_persian_english():
    text = "در روش Capillary Electrophoresis از (ddNTP) و دستگاه HPLC-MS/MS استفاده می‌کنیم."
    runs = split_bidi_runs(text, paragraph_rtl=True)
    # Reconstructing must reproduce the exact original string
    assert "".join(chunk for chunk, _ in runs) == text

    ltr_spans = [chunk for chunk, rtl in runs if not rtl]
    assert "Capillary Electrophoresis" in ltr_spans
    assert "ddNTP" in ltr_spans
    assert "HPLC-MS/MS" in ltr_spans

    # Parentheses around (ddNTP) stay in RTL runs so Word mirrors them correctly
    for chunk, rtl in runs:
        if "(" in chunk or ")" in chunk:
            assert rtl is True

    # Pure LTR paragraph stays as a single LTR run
    eng = "We use Illumina SBS with ddNTP."
    assert split_bidi_runs(eng, paragraph_rtl=False) == [(eng, False)]


def test_split_bidi_runs_numeric_prefixes_and_trailing_punct():
    text = "پلتفرم 10x Genomics Chromium در pH 7.4 کار می‌کند، یعنی عالی است."
    runs = split_bidi_runs(text, paragraph_rtl=True)
    assert "".join(c for c, _ in runs) == text
    ltr_spans = [c for c, rtl in runs if not rtl]
    assert "10x Genomics Chromium" in ltr_spans
    assert "pH 7.4" in ltr_spans


def test_split_bidi_runs_biotech_units_primes_lists_and_equations():
    cases = [
        ("مقدار 100 µL با دمای 25 °C و غلظت 2.5 mM اضافه شد.", ["100 µL", "25 °C", "2.5 mM"]),
        ("سر 5'-prime و 3'-O-azidomethyl و 5' end را بررسی کردیم.", ["5'-prime", "3'-O-azidomethyl", "5' end"]),
        ("از (PCR, qPCR) و diversity, and body, receptor استفاده شد.", ["PCR, qPCR", "diversity, and body, receptor"]),
        ("در شرایط 30°C و 10% SDS محلول پایدار است.", ["30°C", "10% SDS"]),
        ("روش Sanger's method با 1,000 bp و 50 nM کار می‌کند.", ["Sanger's method", "1,000 bp", "50 nM"]),
        ("در این روش IC50 = 12 nM و 5 primeش مهم است.", ["IC50 = 12 nM", "5 prime"]),
        ("حجم 100 µL، 200 µL است.", ["100 µL", "200 µL"]),
        ("متن ABC = سلام.", ["ABC"]),
    ]
    for text, expected_ltr in cases:
        runs = split_bidi_runs(text, paragraph_rtl=True)
        assert "".join(c for c, _ in runs) == text
        ltr_spans = [c for c, rtl in runs if not rtl]
        for exp in expected_ltr:
            assert exp in ltr_spans, f"Missing {exp!r} in {runs!r} for {text!r}"

    # Pure Persian numbers without scientific units remain RTL
    assert split_bidi_runs("این 2 روش برای 3 مرحله و 100% عالی است.", paragraph_rtl=True) == [
        ("این 2 روش برای 3 مرحله و 100% عالی است.", True)
    ]
    # Outer parentheses around English list stay RTL for Word bracket mirroring
    paren_runs = split_bidi_runs("از (PCR, qPCR) استفاده شد.", paragraph_rtl=True)
    for chunk, rtl in paren_runs:
        if "(" in chunk or ")" in chunk:
            assert rtl is True


def test_split_bidi_runs_data_sizes_filenames_and_paths():
    cases = [
        ("حجم: \u200e132.24 MB\u200e", ["132.24 MB"]),
        (
            "حجم: \u200e512 B\u200e | \u200e2.5 KB\u200e | \u200e3.14 GB\u200e | \u200e1.2 TB\u200e | \u200e10 MiB\u200e | \u200e64 KiB\u200e",
            ["512 B", "2.5 KB", "3.14 GB", "1.2 TB", "10 MiB", "64 KiB"],
        ),
        ("سرعت 100 Mb/s و حافظه 64 GB و فرکانس 2.4 GHz", ["100 Mb/s", "64 GB", "2.4 GHz"]),
        ("فایل 1.aac در مسیر D:\\test\\1.aac قرار دارد.", ["1.aac", "D:\\test\\1.aac"]),
        ("مسیر D:\\University\\PhD\\2. Final\\1.aac عالی است.", ["D:\\University\\PhD\\2. Final\\1.aac"]),
        ("فایل 1.aac و 2.mkv و 2026_01.tar.gz و 1.2.aac.", ["1.aac", "2.mkv", "2026_01.tar.gz", "1.2.aac"]),
        (
            "مسیر C:/Users/user/test/file_1.docx و ./output/1.docx یا ..\\out\\2.mp4",
            ["C:/Users/user/test/file_1.docx", "./output/1.docx", "..\\out\\2.mp4"],
        ),
        ("مسیر \\\\server\\share\\rec.mkv یا D:\\test\\ یا C:\\", ["\\\\server\\share\\rec.mkv", "D:\\test\\", "C:\\"]),
        ("در پرانتز (1.aac) و (D:\\test\\1.aac) قرار دارد.", ["1.aac", "D:\\test\\1.aac"]),
        ("مسیر D:\\University\\PhD\\My Folder 1\\1.aac عالی است.", ["D:\\University\\PhD\\My Folder 1\\1.aac"]),
        ("در مسیر \\\\server\\my share 1\\1.aac است.", ["\\\\server\\my share 1\\1.aac"]),
        ("مسیر D:\\test\\lecture (1).aac عالی است.", ["D:\\test\\lecture (1).aac"]),
        ("مسیر C:\\Program Files (x86)\\app\\run.exe است.", ["C:\\Program Files (x86)\\app\\run.exe"]),
        ("مسیر D:\\test\\file (v2)\\1.aac است.", ["D:\\test\\file (v2)\\1.aac"]),
        ("حجم 10 kB و 250 kbps و 1.5 THz و 100 MB/s است.", ["10 kB", "250 kbps", "1.5 THz", "100 MB/s"]),
        ("سطح -31.1 dBFS و دما -5 °C و −20.5 °C و (-1.2 mM) است.", ["-31.1 dBFS", "-5 °C", "−20.5 °C", "-1.2 mM"]),
    ]
    for text, expected_ltr in cases:
        runs = split_bidi_runs(text, paragraph_rtl=True)
        assert "".join(c for c, _ in runs) == text
        ltr_spans = [c for c, rtl in runs if not rtl]
        for exp in expected_ltr:
            assert exp in ltr_spans, f"Missing {exp!r} in {runs!r} for {text!r}"

    # Parentheses around filenames/paths stay in RTL runs
    for chunk, rtl in split_bidi_runs("در پرانتز (1.aac) و (D:\\test\\1.aac) قرار دارد.", paragraph_rtl=True):
        if "(" in chunk or ")" in chunk:
            assert rtl is True

    # Exact regression assertions for metadata line and Windows path sentence
    assert split_bidi_runs("حجم: \u200e132.24 MB\u200e", paragraph_rtl=True) == [
        ("حجم: \u200e", True),
        ("132.24 MB", False),
        ("\u200e", True),
    ]
    assert split_bidi_runs("فایل 1.aac در مسیر D:\\test\\1.aac قرار دارد.", paragraph_rtl=True) == [
        ("فایل ", True),
        ("1.aac", False),
        (" در مسیر ", True),
        ("D:\\test\\1.aac", False),
        (" قرار دارد.", True),
    ]

    # Plain decimals, ranges, and timestamps stay RTL
    plain = "فایل 1000.0 و 3.14 و 10-20 و 10:00–11:00 و مقدار -5 نباید جدا شوند."
    assert split_bidi_runs(plain, paragraph_rtl=True) == [(plain, True)]
    # Minus signs right after Persian letters or digits remain RTL
    assert split_bidi_runs("سطح-31.1 dBFS و بازه 10-20 °C", paragraph_rtl=True) == [
        ("سطح-", True),
        ("31.1 dBFS", False),
        (" و بازه 10-", True),
        ("20 °C", False),
    ]


def test_collapse_inline_repetition():
    loop = "بله " * 10 + "ادامه بحث."
    collapsed = collapse_inline_repetition(loop)
    assert collapsed.count("بله") == 2
    assert "ادامه بحث." in collapsed

    multi_word = "خب پس اینطور " * 8 + "تمام."
    collapsed2 = collapse_inline_repetition(multi_word)
    assert collapsed2.count("خب پس اینطور") == 2
    assert "تمام." in collapsed2

    normal = "خیلی خیلی خوب توضیح دادیم."
    assert collapse_inline_repetition(normal) == normal

    # Intra-word syllable hallucination loop (observed on 1.aac gap retry)
    syllable_loop = "مگه استراندی" + "سپلی" * 30 + "سپل"
    assert collapse_inline_repetition(syllable_loop) == "مگه استراندیسپل"
    assert collapse_inline_repetition("مگه استراند" + "یسپل" * 10) == "مگه استراندیسپل"
    # Digits and punctuation must not be collapsed
    assert collapse_inline_repetition("عدد 10000000000 و خط ----------.") == "عدد 10000000000 و خط ----------."


def test_deduplicate_segments():
    segs = [
        {"start": 0.0, "end": 1.0, "text": "   "},
        {"start": 1.0, "end": 2.0, "text": "بله."},
        {"start": 2.0, "end": 3.0, "text": "بله"},
        {"start": 3.0, "end": 4.0, "text": "بله."},
        {"start": 4.0, "end": 5.0, "text": "بله."},
        {"start": 5.0, "end": 7.0, "text": "موضوع جدید."},
    ]
    out = deduplicate_segments(segs, max_consecutive_identical=2)
    assert [s["text"] for s in out] == ["بله.", "بله", "موضوع جدید."]


def test_group_segments_into_paragraphs():
    assert group_segments_into_paragraphs([]) == []

    segs = [
        {"start": 0.0, "end": 2.0, "text": "جمله اول."},
        {"start": 2.5, "end": 5.0, "text": "جمله دوم."},
        {"start": 9.0, "end": 12.0, "text": "بعد از مکث."},
        {"start": 12.2, "end": 95.0, "text": "بخش خیلی طولانی."},
    ]
    paras = group_segments_into_paragraphs(
        segs,
        pause_threshold_seconds=2.0,
        max_paragraph_seconds=60.0,
        max_paragraph_chars=500,
    )
    assert len(paras) == 3
    assert paras[0].text == "جمله اول. جمله دوم."
    assert paras[0].start == 0.0
    assert paras[0].end == 5.0
    assert paras[1].text == "بعد از مکث."
    assert paras[2].text == "بخش خیلی طولانی."
