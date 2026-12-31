"""Tests for RTL/LTR OpenXML DOCX output writer."""

from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from docx import Document
import pytest

from transcriber.docx_writer import DocxOptions, FileTranscript, write_transcripts_docx

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _read_xml(docx_path: Path, inner: str = "word/document.xml") -> ET.Element:
    with zipfile.ZipFile(docx_path, "r") as zf:
        return ET.fromstring(zf.read(inner))


def test_persian_mixed_rtl_openxml_tags(tmp_path: Path):
    out = tmp_path / "خروجی جلسه اول.docx"
    ft = FileTranscript(
        file_name="1.aac",
        file_path="D:/records/1.aac",
        file_size_bytes=132 * 1024 * 1024,
        duration_seconds=5699.68,
        model_name="deepdml/faster-whisper-large-v3-turbo-ct2",
        language="fa",
        segments=[
            {"start": 0.0, "end": 4.5, "text": "در روش Capillary Electrophoresis از (ddNTP) استفاده می‌کنیم.\x07"},
            {"start": 5.0, "end": 10.0, "text": "مدل Illumina SBS سرعت بالایی دارد."},
        ],
    )

    write_transcripts_docx([ft], out, DocxOptions(layout="paragraphs"))
    assert out.exists()

    root = _read_xml(out)
    xml_text = ET.tostring(root, encoding="unicode")
    # Control char \x07 must be stripped
    assert "\x07" not in xml_text
    assert "Capillary Electrophoresis" in xml_text
    assert "ddNTP" in xml_text
    assert "استفاده می‌کنیم" in xml_text

    # Confirm RTL paragraph direction (w:bidi) and complex script font/size/lang tags
    bidi_paras = root.findall(f".//{W_NS}pPr/{W_NS}bidi")
    assert len(bidi_paras) > 0

    cs_fonts = root.findall(f".//{W_NS}rPr/{W_NS}rFonts")
    assert any(el.get(f"{W_NS}cs") == "B Nazanin" for el in cs_fonts)
    assert len(root.findall(f".//{W_NS}rPr/{W_NS}szCs")) > 0
    assert any(el.get(f"{W_NS}bidi") == "fa-IR" for el in root.findall(f".//{W_NS}rPr/{W_NS}lang"))

    # Confirm RTL runs for Persian and LTR runs (val=0) for English spans & timestamps
    rtl_vals = [el.get(f"{W_NS}val") for el in root.findall(f".//{W_NS}rPr/{W_NS}rtl")]
    assert "1" in rtl_vals
    assert "0" in rtl_vals

    # Check timestamp LRM isolation
    assert "\u200e[00:00:00]\u200e" in xml_text

    # CRITICAL: No <w:jc w:val="right"/> may appear inside any <w:bidi/> paragraph
    # (Word compatibilityMode=14 flips it to visual LEFT alignment!).
    for pPr in root.findall(f".//{W_NS}pPr"):
        if pPr.find(f"{W_NS}bidi") is not None:
            jc = pPr.find(f"{W_NS}jc")
            if jc is not None:
                assert jc.get(f"{W_NS}val") != "right"

    # Strict ECMA-376 element ordering checks for pPr, rPr, tblPr
    ppr_order = [
        "pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl",
        "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens",
        "kinsoku", "wordWrap", "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN",
        "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind", "contextualSpacing",
        "mirrorIndents", "suppressOverlap", "jc", "textDirection", "textAlignment",
        "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange",
    ]
    rpr_order = [
        "rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike", "dstrike",
        "outline", "shadow", "emboss", "imprint", "noProof", "snapToGrid", "vanish", "webHidden",
        "color", "spacing", "w", "kern", "position", "sz", "szCs", "highlight", "u", "effect",
        "bdr", "shd", "fitText", "vertAlign", "rtl", "cs", "em", "lang", "eastAsianLayout",
        "specVanish", "oMath", "rPrChange",
    ]
    tblpr_order = [
        "tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
        "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
        "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription",
    ]

    def _assert_order(el, order):
        ranks = [order.index(c.tag.replace(W_NS, "")) for c in el]
        assert ranks == sorted(ranks), f"Invalid order in {el.tag}: {[c.tag.replace(W_NS, '') for c in el]}"

    for pPr in root.findall(f".//{W_NS}pPr"):
        _assert_order(pPr, ppr_order)
    for rPr in root.findall(f".//{W_NS}rPr"):
        _assert_order(rPr, rpr_order)
        # No redundant <w:b w:val="0"/> or <w:i w:val="0"/>
        for tag in ("b", "i"):
            el = rPr.find(f"{W_NS}{tag}")
            if el is not None:
                assert el.get(f"{W_NS}val") != "0"
    for tblPr in root.findall(f".//{W_NS}tblPr"):
        _assert_order(tblPr, tblpr_order)


def test_combined_docx_modes_and_english_ltr(tmp_path: Path):
    items = [
        FileTranscript(
            file_name="1.aac",
            file_path="D:/1.aac",
            file_size_bytes=1000,
            duration_seconds=30.0,
            model_name="large-v3-turbo",
            language="fa",
            segments=[{"start": 0.0, "end": 5.0, "text": "جلسه اول درباره HPLC است."}],
        ),
        FileTranscript(
            file_name="2.mkv",
            file_path="D:/2.mkv",
            file_size_bytes=2000,
            duration_seconds=45.0,
            model_name="large-v3-turbo",
            language="fa",
            is_video=True,
            segments=[],  # empty speech case
        ),
        FileTranscript(
            file_name="3.mkv",
            file_path="D:/3.mkv",
            file_size_bytes=500,
            duration_seconds=None,
            model_name="large-v3-turbo",
            language="fa",
            error="No audio stream",
        ),
    ]
    out_combined = tmp_path / "combined.docx"
    write_transcripts_docx(items, out_combined, DocxOptions(layout="segments"))
    root = _read_xml(out_combined)
    xml_text = ET.tostring(root, encoding="unicode")
    assert "فهرست فایل‌ها" in xml_text
    assert "گفتار قابل تشخیصی" in xml_text
    assert "No audio stream" in xml_text
    assert "→" in xml_text
    assert len(root.findall(f".//{W_NS}tblPr/{W_NS}bidiVisual")) >= 2
    assert len(root.findall(f".//{W_NS}trPr/{W_NS}tblHeader")) >= 1

    # Verify synchronized fixed column widths via tblGrid + tcW (File Name column wider than # column)
    tables = root.findall(f".//{W_NS}tbl")
    summary_tbl = tables[1]
    assert summary_tbl.find(f"{W_NS}tblPr/{W_NS}tblLayout").get(f"{W_NS}type") == "fixed"
    grid_ws = [int(gc.get(f"{W_NS}w")) for gc in summary_tbl.findall(f"{W_NS}tblGrid/{W_NS}gridCol")]
    row0_ws = [int(tc.find(f"{W_NS}tcPr/{W_NS}tcW").get(f"{W_NS}w")) for tc in summary_tbl.find(f"{W_NS}tr").findall(f"{W_NS}tc")]
    assert grid_ws == row0_ws
    assert grid_ws[1] > grid_ws[0] * 3

    # Footer should include dynamic PAGE / NUMPAGES fields and RTL bidi paragraph direction
    for footer_name in ("word/footer1.xml", "word/footer2.xml"):
        try:
            footer_xml = _read_xml(out_combined, footer_name)
        except KeyError:
            continue
        ftext = ET.tostring(footer_xml, encoding="unicode")
        assert "PAGE" in ftext
        assert "NUMPAGES" in ftext
        assert footer_xml.find(f".//{W_NS}pPr/{W_NS}bidi") is not None

    # Plain layout has no timestamp badges
    out_plain = tmp_path / "plain_en.docx"
    en_item = FileTranscript(
        file_name="talk.mp4",
        file_path="D:/talk.mp4",
        file_size_bytes=5000,
        duration_seconds=12.0,
        model_name="large-v3-turbo",
        language="en",
        segments=[{"start": 0.0, "end": 3.0, "text": "Welcome to the spectroscopy talk."}],
    )
    write_transcripts_docx([en_item], out_plain, DocxOptions(layout="plain"))
    en_root = _read_xml(out_plain)
    en_text = ET.tostring(en_root, encoding="unicode")
    assert "[00:" not in en_text
    assert "Welcome to the spectroscopy talk." in en_text
    assert len(en_root.findall(f".//{W_NS}pPr/{W_NS}bidi")) == 0

    # Readable by python-docx round-trip
    doc = Document(str(out_plain))
    assert any("spectroscopy" in p.text for p in doc.paragraphs)


def test_empty_transcripts_list_raises(tmp_path: Path):
    with pytest.raises(ValueError):
        write_transcripts_docx([], tmp_path / "empty.docx")


def test_slice_label_rendered_in_metadata(tmp_path: Path):
    out = tmp_path / "slice.docx"
    ft1 = FileTranscript(
        file_name="1.aac",
        file_path="D:/1.aac",
        file_size_bytes=132 * 1024 * 1024,
        duration_seconds=60.0,
        model_name="large-v3-turbo",
        language="fa",
        slice_label="10:00–11:00",
        segments=[{"start": 600.0, "end": 605.0, "text": "سلام."}],
    )
    ft2 = FileTranscript(
        file_name="2.aac",
        file_path="D:/2.aac",
        file_size_bytes=108 * 1024 * 1024,
        duration_seconds=60.0,
        model_name="large-v3-turbo",
        language="fa",
        slice_label="10:00–11:00",
        segments=[{"start": 600.0, "end": 605.0, "text": "دوم."}],
    )
    write_transcripts_docx([ft1, ft2], out)
    doc = Document(str(out))
    assert any("10:00–11:00" in p.text for p in doc.paragraphs)

    # Doc-level metadata table clarifies sliced duration vs full source file size
    meta_tbl = doc.tables[0]
    meta_keys = [r.cells[0].text for r in meta_tbl.rows]
    assert any("بخش انتخابی" in k for k in meta_keys)
    assert any("فایل‌های اصلی" in k for k in meta_keys)

    # Summary table header and Duration cell reflect the partial slice
    sum_tbl = doc.tables[1]
    assert "بازه" in sum_tbl.rows[0].cells[3].text
    dur_cell_text = sum_tbl.rows[1].cells[3].text
    assert "01:00" in dur_cell_text
    assert "10:00–11:00" in dur_cell_text

    # Pure non-RTL filename heading 1.aac is a single LTR run wrapped in LRM (not split across RTL/LTR)
    root = _read_xml(out)
    heading_paras = [p for p in root.findall(f".//{W_NS}p") if "".join(t.text or "" for t in p.findall(f".//{W_NS}t")) == "\u200e1.aac\u200e"]
    assert heading_paras, "Expected LRM-wrapped 1.aac heading or table cell"
    for hp in heading_paras:
        runs = hp.findall(f"{W_NS}r")
        assert len(runs) == 1
        rtl_el = runs[0].find(f"{W_NS}rPr/{W_NS}rtl")
        assert rtl_el is not None and rtl_el.get(f"{W_NS}val") == "0"

    # Per-file metadata keeps "132.00 MB" inside a single LTR run
    meta_paras = [
        p for p in root.findall(f".//{W_NS}p")
        if "132.00 MB" in "".join(t.text or "" for t in p.findall(f".//{W_NS}t"))
        and "بازه:" in "".join(t.text or "" for t in p.findall(f".//{W_NS}t"))
    ]
    assert len(meta_paras) == 1
    size_runs = [
        (r.findtext(f"{W_NS}t") or "", r.find(f"{W_NS}rPr/{W_NS}rtl").get(f"{W_NS}val"))
        for r in meta_paras[0].findall(f"{W_NS}r")
    ]
    assert ("132.00 MB", "0") in size_runs

    # Also verify LTR combined slice summary table
    out_en = tmp_path / "slice_en.docx"
    en1 = FileTranscript(
        file_name="a.aac", file_path="D:/a.aac", file_size_bytes=1024 * 1024,
        duration_seconds=30.0, model_name="m", language="en", slice_label="05:00–05:30",
        segments=[{"start": 300.0, "end": 305.0, "text": "Hello world."}],
    )
    en2 = FileTranscript(
        file_name="b.aac", file_path="D:/b.aac", file_size_bytes=2048 * 1024,
        duration_seconds=30.0, model_name="m", language="en", slice_label="05:00–05:30",
        segments=[{"start": 300.0, "end": 305.0, "text": "Second clip."}],
    )
    write_transcripts_docx([en1, en2], out_en)
    doc_en = Document(str(out_en))
    assert "Slice" in doc_en.tables[1].rows[0].cells[3].text
    assert "00:30" in doc_en.tables[1].rows[1].cells[3].text
    assert "05:00–05:30" in doc_en.tables[1].rows[1].cells[3].text

    # RTL sliced row with unknown (None) duration keeps Persian label in an RTL run
    out_none = tmp_path / "slice_none_dur.docx"
    ft_none = FileTranscript(
        file_name="u.aac", file_path="D:/u.aac", file_size_bytes=1024,
        duration_seconds=None, model_name="m", language="fa", slice_label="10:00–11:00",
        segments=[{"start": 600.0, "end": 605.0, "text": "سلام."}],
    )
    write_transcripts_docx([ft_none, ft2], out_none)
    none_root = _read_xml(out_none)
    none_cell = none_root.findall(f".//{W_NS}tbl")[1].findall(f"{W_NS}tr")[1].findall(f"{W_NS}tc")[3]
    none_runs = [
        (r.findtext(f"{W_NS}t") or "", r.find(f"{W_NS}rPr/{W_NS}rtl").get(f"{W_NS}val"))
        for r in none_cell.findall(f".//{W_NS}r")
    ]
    assert ("نامشخص / ", "1") in none_runs
    assert ("Unknown", "0") in none_runs
    assert ("\u200e(10:00–11:00)\u200e", "0") in none_runs
