"""Publication-quality DOCX writer with true OpenXML RTL/BiDi support for Persian & mixed FA/EN transcripts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence
import uuid
import xml.etree.ElementTree as ET
import zipfile

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from .paragraphs import (
    deduplicate_segments,
    format_duration_human,
    format_file_size,
    format_timestamp,
    group_segments_into_paragraphs,
    is_rtl_language,
    is_rtl_text,
    split_bidi_runs,
)

# Color palette (clean academic slate/navy)
HEX_PRIMARY = "1B365D"      # Deep navy headings
HEX_ACCENT = "2C5E8A"       # Muted steel blue timestamps & rules
HEX_MUTED = "5C6B7A"        # Captions, headers, footers
HEX_HEADER_BG = "EDF2F7"    # Soft table header / info card tint
HEX_ROW_ALT = "F8FAFC"      # Subtle zebra stripe
HEX_BORDER = "CBD5E1"       # Light cool-gray border
HEX_WARN_BG = "FFF8E6"      # Amber warning box
HEX_WARN_BORDER = "D97706"  # Amber border

COLOR_PRIMARY = RGBColor(0x1B, 0x36, 0x5D)
COLOR_ACCENT = RGBColor(0x2C, 0x5E, 0x8A)
COLOR_BODY = RGBColor(0x1F, 0x29, 0x37)
COLOR_MUTED = RGBColor(0x5C, 0x6B, 0x7A)
COLOR_WARN = RGBColor(0x92, 0x40, 0x0E)

# Traditional Iranian Word fonts render ~1.5-2pt smaller visually than Segoe UI / Calibri / Tahoma.
_COMPACT_PERSIAN_FONTS = {"b nazanin", "b mitra", "b zar", "b koodak", "b yekan", "b lotus", "nazanin"}

# Illegal XML 1.0 control chars
_INVALID_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class DocxOptions:
    """Formatting options for generated DOCX output."""

    title: Optional[str] = None
    layout: str = "paragraphs"  # "paragraphs" | "segments" | "plain"
    font_persian: str = "B Nazanin"
    font_latin: str = "Segoe UI"
    body_size_pt: float = 11.0
    direction: str = "auto"  # "auto" | "rtl" | "ltr"
    pause_threshold_seconds: float = 2.0
    max_paragraph_seconds: float = 75.0
    max_paragraph_chars: int = 900
    include_metadata: bool = True
    include_summary_table: bool = True
    page_break_between_files: bool = True


@dataclass
class FileTranscript:
    """Transcript payload for one media file passed to the DOCX writer."""

    file_name: str
    file_path: str
    file_size_bytes: int
    duration_seconds: Optional[float]
    model_name: str
    language: Optional[str]
    segments: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    elapsed_seconds: Optional[float] = None
    is_video: bool = False
    error: Optional[str] = None
    slice_label: Optional[str] = None


# ECMA-376 strict child element sequences for CT_PPr, CT_RPr, and CT_TblPrBase
_PPR_ORDER = (
    "pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl",
    "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens",
    "kinsoku", "wordWrap", "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN",
    "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind", "contextualSpacing",
    "mirrorIndents", "suppressOverlap", "jc", "textDirection", "textAlignment",
    "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange",
)
_RPR_ORDER = (
    "rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike", "dstrike",
    "outline", "shadow", "emboss", "imprint", "noProof", "snapToGrid", "vanish", "webHidden",
    "color", "spacing", "w", "kern", "position", "sz", "szCs", "highlight", "u", "effect",
    "bdr", "shd", "fitText", "vertAlign", "rtl", "cs", "em", "lang", "eastAsianLayout",
    "specVanish", "oMath", "rPrChange",
)
_TBLPR_ORDER = (
    "tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
    "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
    "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription",
)


def _insert_ordered(parent, child, order: tuple) -> None:
    """Insert an OpenXML child element at its ECMA-376 schema-valid position."""
    child_local = child.tag.rsplit("}", 1)[-1]
    order_map = {name: idx for idx, name in enumerate(order)}
    target_rank = order_map.get(child_local, len(order))
    for i, existing in enumerate(parent):
        ex_local = existing.tag.rsplit("}", 1)[-1]
        ex_rank = order_map.get(ex_local, len(order))
        if ex_rank > target_rank:
            parent.insert(i, child)
            return
    parent.append(child)


def _sanitize_xml(text: str) -> str:
    return _INVALID_XML_RE.sub("", text)


def _cs_font_size(font_persian: str, base_pt: float) -> float:
    if font_persian.strip().lower() in _COMPACT_PERSIAN_FONTS:
        return base_pt + 2.0
    return base_pt


def _set_paragraph_bidi(paragraph, rtl: bool, *, center: bool = False) -> None:
    """Configure paragraph direction and alignment cleanly for Microsoft Word & LibreOffice.

    CRITICAL: In Word OpenXML (compatibilityMode=14), setting <w:jc w:val="right"/> inside
    a <w:bidi/> paragraph flips alignment to VISUAL LEFT (wdAlignParagraphLeft). Omitting
    <w:jc/> on a <w:bidi/> paragraph gives true RIGHT alignment (wdAlignParagraphRight)
    across Word, LibreOffice Writer, and Google Docs.
    """
    pPr = paragraph._p.get_or_add_pPr()
    for tag in ("w:bidi", "w:jc"):
        for existing in pPr.findall(qn(tag)):
            pPr.remove(existing)
    if rtl:
        bidi = OxmlElement("w:bidi")
        bidi.set(qn("w:val"), "1")
        _insert_ordered(pPr, bidi, _PPR_ORDER)
    if center:
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "center")
        _insert_ordered(pPr, jc, _PPR_ORDER)
    elif not rtl:
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "left")
        _insert_ordered(pPr, jc, _PPR_ORDER)


def _set_paragraph_bottom_border(paragraph, color_hex: str = HEX_ACCENT, sz: str = "12", space: str = "4") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    for existing in pPr.findall(qn("w:pBdr")):
        pPr.remove(existing)
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="{space}" w:color="{color_hex}"/>'
        f"</w:pBdr>"
    )
    _insert_ordered(pPr, pBdr, _PPR_ORDER)


def _set_paragraph_shading(paragraph, fill_hex: str, border_hex: Optional[str] = None) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    for existing in pPr.findall(qn("w:shd")):
        pPr.remove(existing)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    _insert_ordered(pPr, shd, _PPR_ORDER)
    if border_hex:
        for existing in pPr.findall(qn("w:pBdr")):
            pPr.remove(existing)
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="4" w:space="6" w:color="{border_hex}"/>'
            f'  <w:left w:val="single" w:sz="12" w:space="8" w:color="{border_hex}"/>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="6" w:color="{border_hex}"/>'
            f'  <w:right w:val="single" w:sz="12" w:space="8" w:color="{border_hex}"/>'
            f"</w:pBdr>"
        )
        _insert_ordered(pPr, pBdr, _PPR_ORDER)


def _style_run(
    run,
    *,
    is_rtl: bool,
    font_persian: str,
    font_latin: str,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    color: Optional[RGBColor] = None,
) -> None:
    """Apply complete ASCII + Complex Script OpenXML formatting in strict CT_RPr order."""
    cs_pt = _cs_font_size(font_persian, size_pt)
    half_pt_latin = str(int(round(size_pt * 2)))
    half_pt_cs = str(int(round(cs_pt * 2)))

    if color is not None:
        run.font.color.rgb = color

    rPr = run._r.get_or_add_rPr()

    for tag in ("w:rFonts", "w:b", "w:bCs", "w:i", "w:iCs", "w:sz", "w:szCs", "w:rtl", "w:lang"):
        for old in rPr.findall(qn(tag)):
            rPr.remove(old)

    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), font_latin)
    rFonts.set(qn("w:hAnsi"), font_latin)
    rFonts.set(qn("w:eastAsia"), font_latin)
    rFonts.set(qn("w:cs"), font_persian)
    _insert_ordered(rPr, rFonts, _RPR_ORDER)

    if bold:
        _insert_ordered(rPr, OxmlElement("w:b"), _RPR_ORDER)
        _insert_ordered(rPr, OxmlElement("w:bCs"), _RPR_ORDER)
    if italic:
        _insert_ordered(rPr, OxmlElement("w:i"), _RPR_ORDER)
        _insert_ordered(rPr, OxmlElement("w:iCs"), _RPR_ORDER)

    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), half_pt_latin)
    _insert_ordered(rPr, sz, _RPR_ORDER)

    szCs = OxmlElement("w:szCs")
    szCs.set(qn("w:val"), half_pt_cs)
    _insert_ordered(rPr, szCs, _RPR_ORDER)

    rtl_el = OxmlElement("w:rtl")
    rtl_el.set(qn("w:val"), "1" if is_rtl else "0")
    _insert_ordered(rPr, rtl_el, _RPR_ORDER)

    lang = OxmlElement("w:lang")
    lang.set(qn("w:val"), "en-US")
    lang.set(qn("w:bidi"), "fa-IR")
    _insert_ordered(rPr, lang, _RPR_ORDER)


def _add_bidi_text(
    paragraph,
    text: str,
    *,
    paragraph_rtl: bool,
    options: DocxOptions,
    size_pt: Optional[float] = None,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = COLOR_BODY,
) -> None:
    """Append text split into directional runs so mixed Persian/English renders cleanly."""
    clean = _sanitize_xml(text)
    if not clean:
        return
    sz = size_pt if size_pt is not None else options.body_size_pt
    for chunk_text, chunk_rtl in split_bidi_runs(clean, paragraph_rtl=paragraph_rtl):
        run = paragraph.add_run(chunk_text)
        _style_run(
            run,
            is_rtl=chunk_rtl,
            font_persian=options.font_persian,
            font_latin=options.font_latin,
            size_pt=sz,
            bold=bold,
            italic=italic,
            color=color,
        )


def _add_timestamp_badge(paragraph, label: str, *, paragraph_rtl: bool, options: DocxOptions) -> None:
    """Add an LTR-isolated timestamp badge so brackets never mirror in RTL paragraphs."""
    # Surround with LRM markers so Word's BiDi algorithm keeps [00:12:34] intact
    badge_text = f"\u200e[{label}]\u200e"
    r_badge = paragraph.add_run(badge_text)
    _style_run(
        r_badge,
        is_rtl=False,
        font_persian=options.font_persian,
        font_latin="Consolas",
        size_pt=max(8.0, options.body_size_pt - 1.5),
        bold=True,
        color=COLOR_ACCENT,
    )
    spacer = paragraph.add_run("  ")
    _style_run(
        spacer,
        is_rtl=paragraph_rtl,
        font_persian=options.font_persian,
        font_latin=options.font_latin,
        size_pt=options.body_size_pt,
        color=COLOR_BODY,
    )


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'  <w:top w:w="{top}" w:type="dxa"/>'
        f'  <w:left w:w="{left}" w:type="dxa"/>'
        f'  <w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'  <w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def _set_table_borders(table, border_hex: str = HEX_BORDER, total_dxa: int = 9605) -> None:
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblW")):
        tblPr.remove(old)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(total_dxa)))
    tblW.set(qn("w:type"), "dxa")
    _insert_ordered(tblPr, tblW, _TBLPR_ORDER)

    for old in tblPr.findall(qn("w:tblLayout")):
        tblPr.remove(old)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    _insert_ordered(tblPr, layout, _TBLPR_ORDER)

    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'  <w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    _insert_ordered(tblPr, borders, _TBLPR_ORDER)


def _set_table_col_widths(table, col_widths_dxa: Sequence[int]) -> None:
    """Keep w:tblGrid and every cell's w:tcW synchronized in exact dxa units."""
    tbl = table._tbl
    old_grid = tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w in col_widths_dxa:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(w)))
        new_grid.append(gc)
    tblPr = tbl.find(qn("w:tblPr"))
    if tblPr is not None:
        tblPr.addnext(new_grid)
    else:
        tbl.insert(0, new_grid)

    for row in table.rows:
        for col_idx, w in enumerate(col_widths_dxa):
            tcPr = row.cells[col_idx]._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcW")):
                tcPr.remove(old)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(int(w)))
            tcW.set(qn("w:type"), "dxa")
            tcPr.insert(0, tcW)


def _set_table_rtl(table, rtl: bool) -> None:
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:bidiVisual")):
        tblPr.remove(old)
    if rtl:
        _insert_ordered(tblPr, OxmlElement("w:bidiVisual"), _TBLPR_ORDER)


def _printable_width_dxa(doc: Document) -> int:
    sec = doc.sections[0]
    twips = (sec.page_width - sec.left_margin - sec.right_margin) / 635.0
    return max(2880, int(round(twips)))


def _fractions_to_dxa(total_dxa: int, fractions: Sequence[float]) -> List[int]:
    widths = [int(round(total_dxa * f)) for f in fractions]
    if widths:
        widths[-1] += total_dxa - sum(widths)
    return widths


def _mark_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))


def _mark_row_no_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _add_xml_field(paragraph, field_name: str, options: DocxOptions, size_pt: float = 9.0) -> None:
    """Insert a Word dynamic field such as PAGE or NUMPAGES."""
    r_begin = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)
    _style_run(r_begin, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=size_pt, color=COLOR_MUTED)

    r_instr = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_name} "
    r_instr._r.append(instr)
    _style_run(r_instr, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=size_pt, color=COLOR_MUTED)

    r_sep = paragraph.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)
    _style_run(r_sep, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=size_pt, color=COLOR_MUTED)

    r_val = paragraph.add_run("1")
    _style_run(r_val, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=size_pt, color=COLOR_MUTED)

    r_end = paragraph.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)
    _style_run(r_end, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=size_pt, color=COLOR_MUTED)


def _resolve_doc_rtl(transcripts: Sequence[FileTranscript], options: DocxOptions) -> bool:
    if options.direction == "rtl":
        return True
    if options.direction == "ltr":
        return False
    for t in transcripts:
        sample = " ".join(str(s.get("text", "")) for s in t.segments[:15])
        if is_rtl_language(t.language, sample):
            return True
    return False


def _resolve_item_rtl(transcript: FileTranscript, options: DocxOptions, default_rtl: bool) -> bool:
    if options.direction == "rtl":
        return True
    if options.direction == "ltr":
        return False
    sample = " ".join(str(s.get("text", "")) for s in transcript.segments[:20])
    if sample.strip():
        return is_rtl_text(sample, default_rtl=is_rtl_language(transcript.language))
    return is_rtl_language(transcript.language) if transcript.language else default_rtl


def _count_words(segments: Sequence[Dict[str, Any]]) -> int:
    return sum(len(str(s.get("text", "")).split()) for s in segments)


def _verify_docx_archive(path: Path) -> None:
    """Confirm the generated .docx is a valid ZIP archive containing parseable word/document.xml."""
    if not path.exists() or path.stat().st_size == 0:
        raise IOError(f"Generated DOCX is missing or empty: {path}")
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        if "word/document.xml" not in names:
            raise IOError(f"Invalid DOCX archive (missing word/document.xml): {path}")
        xml_bytes = zf.read("word/document.xml")
        ET.fromstring(xml_bytes)


def _save_document_atomically(doc: Document, output_path: Path) -> Path:
    """Save DOCX atomically via temp file + os.replace and verify ZIP/XML integrity."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(
        f"{output_path.stem}.tmp.{os.getpid()}_{uuid.uuid4().hex[:8]}.docx"
    )
    try:
        doc.save(str(tmp_path))
        _verify_docx_archive(tmp_path)
        try:
            os.replace(tmp_path, output_path)
        except PermissionError as exc:
            raise PermissionError(
                f"امکان ذخیره روی «{output_path.name}» وجود ندارد؛ احتمالاً فایل در Microsoft Word باز است. "
                f"لطفاً آن را ببندید و دوباره تلاش کنید. / Cannot overwrite '{output_path}' (is it open in Word?)."
            ) from exc
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return output_path


def _add_meta_kv_table(doc: Document, rows: List[tuple], *, rtl: bool, options: DocxOptions) -> None:
    total_dxa = _printable_width_dxa(doc)
    col_widths = _fractions_to_dxa(total_dxa, (0.28, 0.72))
    table = doc.add_table(rows=len(rows), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_rtl(table, rtl)
    _set_table_borders(table, HEX_BORDER, total_dxa=total_dxa)
    _set_table_col_widths(table, col_widths)

    for idx, (label, value) in enumerate(rows):
        row = table.rows[idx]
        _mark_row_no_split(row)
        c_key, c_val = row.cells[0], row.cells[1]
        _set_cell_shading(c_key, HEX_HEADER_BG)
        _set_cell_shading(c_val, "FFFFFF" if idx % 2 == 0 else HEX_ROW_ALT)
        _set_cell_margins(c_key, top=65, bottom=65, left=110, right=110)
        _set_cell_margins(c_val, top=65, bottom=65, left=110, right=110)
        c_key.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c_val.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        pk = c_key.paragraphs[0]
        pk.paragraph_format.space_before = Pt(0)
        pk.paragraph_format.space_after = Pt(0)
        _set_paragraph_bidi(pk, rtl)
        _add_bidi_text(pk, label, paragraph_rtl=rtl, options=options, size_pt=max(9.0, options.body_size_pt - 1.0), bold=True, color=COLOR_PRIMARY)

        pv = c_val.paragraphs[0]
        pv.paragraph_format.space_before = Pt(0)
        pv.paragraph_format.space_after = Pt(0)
        # Keep pure filenames/paths/numbers crisp without mirroring
        val_rtl = rtl and is_rtl_text(value, default_rtl=False)
        _set_paragraph_bidi(pv, rtl)
        if val_rtl:
            _add_bidi_text(pv, value, paragraph_rtl=True, options=options, size_pt=max(9.0, options.body_size_pt - 1.0), color=COLOR_BODY)
        else:
            r = pv.add_run(f"\u200e{_sanitize_xml(value)}\u200e" if rtl else _sanitize_xml(value))
            _style_run(
                r,
                is_rtl=False,
                font_persian=options.font_persian,
                font_latin=options.font_latin,
                size_pt=max(9.0, options.body_size_pt - 1.0),
                color=COLOR_BODY,
            )


def _add_summary_table(doc: Document, transcripts: Sequence[FileTranscript], *, rtl: bool, options: DocxOptions) -> None:
    has_slices = any(t.slice_label for t in transcripts)
    if has_slices:
        headers = (
            ["ردیف", "نام فایل", "نوع", "مدت (بازه)", "حجم فایل", "تعداد کلمات", "وضعیت"]
            if rtl
            else ["#", "File Name", "Type", "Duration (Slice)", "File Size", "Words", "Status"]
        )
        col_fractions = (0.06, 0.28, 0.07, 0.20, 0.13, 0.12, 0.14)
    else:
        headers = (
            ["ردیف", "نام فایل", "نوع", "مدت", "حجم", "تعداد کلمات", "وضعیت"]
            if rtl
            else ["#", "File Name", "Type", "Duration", "Size", "Words", "Status"]
        )
        col_fractions = (0.07, 0.33, 0.08, 0.12, 0.13, 0.13, 0.14)
    total_dxa = _printable_width_dxa(doc)
    col_widths = _fractions_to_dxa(total_dxa, col_fractions)
    table = doc.add_table(rows=1 + len(transcripts), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_rtl(table, rtl)
    _set_table_borders(table, HEX_BORDER, total_dxa=total_dxa)
    _set_table_col_widths(table, col_widths)

    hdr_row = table.rows[0]
    _mark_row_header(hdr_row)
    for col_idx, label in enumerate(headers):
        cell = hdr_row.cells[col_idx]
        _set_cell_shading(cell, HEX_HEADER_BG)
        _set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        _set_paragraph_bidi(p, rtl)
        _add_bidi_text(p, label, paragraph_rtl=rtl, options=options, size_pt=9.5, bold=True, color=COLOR_PRIMARY)

    for idx, t in enumerate(transcripts, start=1):
        row = table.rows[idx]
        _mark_row_no_split(row)
        bg = "FFFFFF" if idx % 2 == 1 else HEX_ROW_ALT
        type_label = ("ویدیو" if t.is_video else "صوت") if rtl else ("Video" if t.is_video else "Audio")
        words = _count_words(deduplicate_segments(t.segments)) if not t.error else 0
        if t.error:
            status = "خطا" if rtl else "Error"
        elif not t.segments:
            status = "بدون گفتار" if rtl else "No speech"
        else:
            status = "تکمیل‌شده" if rtl else "Completed"

        dur_human = format_duration_human(t.duration_seconds)
        values = [
            str(idx),
            t.file_name,
            type_label,
            dur_human,
            format_file_size(t.file_size_bytes),
            f"{words:,}",
            status,
        ]
        for col_idx, val in enumerate(values):
            cell = row.cells[col_idx]
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            _set_paragraph_bidi(p, rtl)
            if col_idx == 3 and t.slice_label:
                if rtl:
                    if is_rtl_text(val, default_rtl=False):
                        _add_bidi_text(p, val, paragraph_rtl=True, options=options, size_pt=9.0, color=COLOR_BODY)
                        p.runs[-1].add_break()
                    else:
                        r1 = p.add_run(f"\u200e{_sanitize_xml(val)}\u200e")
                        _style_run(r1, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=9.0, color=COLOR_BODY)
                        r1.add_break()
                    r2 = p.add_run(f"\u200e({_sanitize_xml(t.slice_label)})\u200e")
                    _style_run(r2, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=8.0, color=COLOR_MUTED)
                else:
                    r1 = p.add_run(_sanitize_xml(val))
                    _style_run(r1, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=9.0, color=COLOR_BODY)
                    r1.add_break()
                    r2 = p.add_run(f"({_sanitize_xml(t.slice_label)})")
                    _style_run(r2, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=8.0, color=COLOR_MUTED)
            elif col_idx in (1, 3, 4, 5) and rtl and not is_rtl_text(val, default_rtl=False):
                r = p.add_run(f"\u200e{_sanitize_xml(val)}\u200e")
                _style_run(r, is_rtl=False, font_persian=options.font_persian, font_latin=options.font_latin, size_pt=9.0, color=COLOR_BODY)
            else:
                color = COLOR_WARN if (col_idx == 6 and t.error) else COLOR_BODY
                _add_bidi_text(p, val, paragraph_rtl=rtl, options=options, size_pt=9.0, color=color)


def _render_file_body(doc: Document, transcript: FileTranscript, *, options: DocxOptions, default_rtl: bool, heading_level: int) -> None:
    item_rtl = _resolve_item_rtl(transcript, options, default_rtl)
    cleaned_segments = deduplicate_segments(transcript.segments)

    # Section Heading
    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(10 if heading_level == 1 else 6)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    _set_paragraph_bidi(h, item_rtl)
    _set_paragraph_bottom_border(h, HEX_ACCENT, sz="8", space="3")
    heading_size = 14.0 if heading_level == 1 else 12.5
    if item_rtl and not is_rtl_text(transcript.file_name, default_rtl=False):
        r_heading = h.add_run(f"\u200e{_sanitize_xml(transcript.file_name)}\u200e")
        _style_run(
            r_heading,
            is_rtl=False,
            font_persian=options.font_persian,
            font_latin=options.font_latin,
            size_pt=heading_size,
            bold=True,
            color=COLOR_PRIMARY,
        )
    else:
        _add_bidi_text(
            h,
            transcript.file_name,
            paragraph_rtl=item_rtl,
            options=options,
            size_pt=heading_size,
            bold=True,
            color=COLOR_PRIMARY,
        )

    # Per-file metadata line
    if options.include_metadata:
        dur_text = format_duration_human(transcript.duration_seconds)
        if transcript.slice_label:
            dur_display = (
                f"{'بازه' if item_rtl else 'Slice'}: \u200e{transcript.slice_label}\u200e ({dur_text})"
                if item_rtl
                else f"Slice: {transcript.slice_label} ({dur_text})"
            )
        else:
            dur_display = (
                f"{'مدت' if item_rtl else 'Duration'}: \u200e{dur_text}\u200e"
                if item_rtl
                else f"Duration: {dur_text}"
            )
        meta_parts = [
            dur_display,
            f"{'حجم' if item_rtl else 'Size'}: \u200e{format_file_size(transcript.file_size_bytes)}\u200e"
            if item_rtl
            else f"Size: {format_file_size(transcript.file_size_bytes)}",
            f"{'تعداد کلمات' if item_rtl else 'Words'}: \u200e{_count_words(cleaned_segments):,}\u200e"
            if item_rtl
            else f"Words: {_count_words(cleaned_segments):,}",
            f"{'قطعات' if item_rtl else 'Segments'}: \u200e{len(cleaned_segments):,}\u200e"
            if item_rtl
            else f"Segments: {len(cleaned_segments):,}",
        ]
        if transcript.language:
            meta_parts.append(
                f"{'زبان' if item_rtl else 'Language'}: \u200e{transcript.language}\u200e"
                if item_rtl
                else f"Language: {transcript.language}"
            )
        pm = doc.add_paragraph()
        pm.paragraph_format.space_before = Pt(2)
        pm.paragraph_format.space_after = Pt(8)
        pm.paragraph_format.keep_with_next = True
        _set_paragraph_bidi(pm, item_rtl)
        _add_bidi_text(
            pm,
            "  |  ".join(meta_parts),
            paragraph_rtl=item_rtl,
            options=options,
            size_pt=max(8.5, options.body_size_pt - 1.5),
            color=COLOR_MUTED,
        )

    # Error notice
    if transcript.error:
        pe = doc.add_paragraph()
        pe.paragraph_format.space_before = Pt(4)
        pe.paragraph_format.space_after = Pt(8)
        _set_paragraph_bidi(pe, item_rtl)
        _set_paragraph_shading(pe, HEX_WARN_BG, HEX_WARN_BORDER)
        label = "خطا در پردازش این فایل: " if item_rtl else "Error processing file: "
        _add_bidi_text(pe, label + transcript.error, paragraph_rtl=item_rtl, options=options, size_pt=options.body_size_pt - 0.5, bold=True, color=COLOR_WARN)
        return

    # Decode warnings (e.g. truncated recording)
    for warn in transcript.warnings:
        pw = doc.add_paragraph()
        pw.paragraph_format.space_before = Pt(2)
        pw.paragraph_format.space_after = Pt(6)
        _set_paragraph_bidi(pw, item_rtl)
        _set_paragraph_shading(pw, HEX_WARN_BG, HEX_WARN_BORDER)
        _add_bidi_text(pw, warn, paragraph_rtl=item_rtl, options=options, size_pt=max(8.5, options.body_size_pt - 1.5), color=COLOR_WARN)

    # Empty speech guard
    if not cleaned_segments:
        pempty = doc.add_paragraph()
        pempty.paragraph_format.space_before = Pt(8)
        pempty.paragraph_format.space_after = Pt(8)
        _set_paragraph_bidi(pempty, item_rtl)
        msg = "گفتار قابل تشخیصی در این فایل یافت نشد." if item_rtl else "No recognizable speech was detected in this file."
        _add_bidi_text(pempty, msg, paragraph_rtl=item_rtl, options=options, italic=True, color=COLOR_MUTED)
        return

    include_hours = (transcript.duration_seconds or 0.0) >= 3600.0 or float(cleaned_segments[-1].get("end", 0.0)) >= 3600.0

    # Body rendering by layout mode
    if options.layout == "segments":
        for seg in cleaned_segments:
            seg_text = str(seg.get("text", ""))
            seg_rtl = (
                options.direction == "rtl"
                if options.direction in ("rtl", "ltr")
                else is_rtl_text(seg_text, default_rtl=item_rtl)
            )
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(3.5)
            p.paragraph_format.line_spacing = 1.25
            _set_paragraph_bidi(p, seg_rtl)
            ts = f"{format_timestamp(float(seg.get('start', 0.0)), include_hours)} → {format_timestamp(float(seg.get('end', 0.0)), include_hours)}"
            _add_timestamp_badge(p, ts, paragraph_rtl=seg_rtl, options=options)
            _add_bidi_text(p, seg_text, paragraph_rtl=seg_rtl, options=options, color=COLOR_BODY)
    else:
        grouped = group_segments_into_paragraphs(
            cleaned_segments,
            pause_threshold_seconds=options.pause_threshold_seconds,
            max_paragraph_seconds=options.max_paragraph_seconds,
            max_paragraph_chars=options.max_paragraph_chars,
        )
        for blk in grouped:
            blk_rtl = (
                options.direction == "rtl"
                if options.direction in ("rtl", "ltr")
                else is_rtl_text(blk.text, default_rtl=item_rtl)
            )
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(7)
            p.paragraph_format.line_spacing = 1.38
            _set_paragraph_bidi(p, blk_rtl)
            if options.layout == "paragraphs":
                ts = format_timestamp(blk.start, include_hours)
                _add_timestamp_badge(p, ts, paragraph_rtl=blk_rtl, options=options)
            _add_bidi_text(p, blk.text, paragraph_rtl=blk_rtl, options=options, color=COLOR_BODY)


def write_transcripts_docx(
    transcripts: Sequence[FileTranscript],
    output_path: Path,
    options: Optional[DocxOptions] = None,
) -> Path:
    """Build and atomically save a polished single-file or multi-file DOCX transcript."""
    opts = options or DocxOptions()
    if opts.layout not in {"paragraphs", "segments", "plain"}:
        raise ValueError(f"Unsupported layout mode: {opts.layout}")

    items = list(transcripts)
    if not items:
        raise ValueError("No transcripts provided to write_transcripts_docx.")

    doc_rtl = _resolve_doc_rtl(items, opts)
    is_combined = len(items) > 1
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    doc_title = opts.title
    if not doc_title:
        if is_combined:
            doc_title = "متن پیاده‌سازی‌شده فایل‌های صوتی و ویدیویی" if doc_rtl else "Combined Audio & Video Transcript"
        else:
            stem = Path(items[0].file_name).stem
            doc_title = f"متن پیاده‌سازی‌شده: {stem}" if doc_rtl else f"Transcript: {stem}"

    doc = Document()

    # Core document metadata
    doc.core_properties.title = _sanitize_xml(doc_title)
    doc.core_properties.author = "soNic"
    doc.core_properties.subject = "Automated Speech-to-Text Transcription"
    doc.core_properties.comments = f"Generated {generated_at} using {items[0].model_name}"

    # Page layout
    section = doc.sections[0]
    section.page_width = Inches(8.27)   # A4
    section.page_height = Inches(11.69) # A4
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    section.different_first_page_header_footer = True

    # Running Header (pages 2+)
    header_p = section.header.paragraphs[0]
    header_p.paragraph_format.space_after = Pt(2)
    _set_paragraph_bidi(header_p, doc_rtl)
    _set_paragraph_bottom_border(header_p, HEX_BORDER, sz="4", space="2")
    _add_bidi_text(header_p, doc_title, paragraph_rtl=doc_rtl, options=opts, size_pt=8.5, color=COLOR_MUTED)

    # Running Footer (pages 1 & 2+) with PAGE / NUMPAGES and proper RTL run order
    def _populate_footer(fp) -> None:
        _set_paragraph_bidi(fp, doc_rtl, center=True)
        lbl_page = "صفحه " if doc_rtl else "Page "
        lbl_of = " از " if doc_rtl else " of "
        _add_bidi_text(fp, lbl_page, paragraph_rtl=doc_rtl, options=opts, size_pt=8.5, color=COLOR_MUTED)
        _add_xml_field(fp, "PAGE", opts, size_pt=8.5)
        _add_bidi_text(fp, lbl_of, paragraph_rtl=doc_rtl, options=opts, size_pt=8.5, color=COLOR_MUTED)
        _add_xml_field(fp, "NUMPAGES", opts, size_pt=8.5)

    _populate_footer(section.footer.paragraphs[0])
    _populate_footer(section.first_page_footer.paragraphs[0])

    # Normal base style defaults
    normal = doc.styles["Normal"]
    normal.font.name = opts.font_latin
    normal.font.size = Pt(opts.body_size_pt)
    normal.font.color.rgb = COLOR_BODY

    # Title Banner
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(8)
    _set_paragraph_bidi(p_title, doc_rtl)
    _set_paragraph_bottom_border(p_title, HEX_PRIMARY, sz="18", space="6")
    _add_bidi_text(p_title, doc_title, paragraph_rtl=doc_rtl, options=opts, size_pt=20.0, bold=True, color=COLOR_PRIMARY)

    # Document-level Metadata Card
    if opts.include_metadata:
        total_dur = sum(t.duration_seconds or 0.0 for t in items)
        has_all_dur = all(t.duration_seconds is not None for t in items)
        total_bytes = sum(t.file_size_bytes for t in items)
        total_words = sum(_count_words(deduplicate_segments(t.segments)) for t in items if not t.error)
        langs = sorted({t.language for t in items if t.language})
        models = sorted({t.model_name for t in items if t.model_name})

        has_slices = any(t.slice_label for t in items)
        if doc_rtl:
            kv_rows = [
                ("تعداد فایل‌ها", str(len(items))),
                ("مجموع مدت زمان (بخش انتخابی)" if has_slices else "مجموع مدت زمان", format_duration_human(total_dur) if (has_all_dur or total_dur > 0) else "نامشخص"),
                ("مجموع حجم فایل‌های اصلی" if has_slices else "مجموع حجم فایل‌ها", format_file_size(total_bytes)),
                ("مجموع تعداد کلمات", f"{total_words:,}"),
                ("زبان تشخیص / انتخاب‌شده", ", ".join(langs) if langs else "نامشخص"),
                ("مدل پردازش", ", ".join(models) if models else "Whisper"),
                ("تاریخ تولید سند", generated_at),
            ]
        else:
            kv_rows = [
                ("Files", str(len(items))),
                ("Total Duration (Slice)" if has_slices else "Total Duration", format_duration_human(total_dur) if (has_all_dur or total_dur > 0) else "Unknown"),
                ("Total Source File Size" if has_slices else "Total File Size", format_file_size(total_bytes)),
                ("Total Words", f"{total_words:,}"),
                ("Language", ", ".join(langs) if langs else "Unknown"),
                ("ASR Model", ", ".join(models) if models else "Whisper"),
                ("Generated On", generated_at),
            ]
        _add_meta_kv_table(doc, kv_rows, rtl=doc_rtl, options=opts)

    # Summary Table for multi-file combined documents
    if is_combined and opts.include_summary_table:
        p_sum = doc.add_paragraph()
        p_sum.paragraph_format.space_before = Pt(14)
        p_sum.paragraph_format.space_after = Pt(6)
        p_sum.paragraph_format.keep_with_next = True
        _set_paragraph_bidi(p_sum, doc_rtl)
        sum_title = "فهرست فایل‌ها" if doc_rtl else "File Summary"
        _add_bidi_text(p_sum, sum_title, paragraph_rtl=doc_rtl, options=opts, size_pt=13.0, bold=True, color=COLOR_PRIMARY)
        _add_summary_table(doc, items, rtl=doc_rtl, options=opts)

    # Content Sections
    for idx, t in enumerate(items):
        if is_combined and (idx > 0 or opts.include_summary_table) and opts.page_break_between_files:
            doc.add_page_break()
        elif idx == 0:
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_before = Pt(8)
            spacer.paragraph_format.space_after = Pt(4)
        elif not opts.page_break_between_files:
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_before = Pt(10)
            spacer.paragraph_format.space_after = Pt(4)

        _render_file_body(doc, t, options=opts, default_rtl=doc_rtl, heading_level=1)

    return _save_document_atomically(doc, Path(output_path))
