"""Render crisp transparent PNG, animated processing strip, & multi-resolution ICO assets from soNic SVGs."""

from __future__ import annotations

import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

# Processing animation: 24 seamless looping frames (56x56 each, 20 fps = 1.2s voice cycle)
ANIM_FRAMES = 24
ANIM_FRAME_SIZE = 56


def _find_edge() -> Path:
    for p in EDGE_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError("Microsoft Edge executable not found for SVG rasterization.")


def _render_html_png(edge: Path, html: str, out_png: Path, width: int, height: int) -> None:
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "asset.html"
        html_path.write_text(html, encoding="utf-8")
        cmd = [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--default-background-color=00000000",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=1",
            f"--screenshot={out_png}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode != 0 or not out_png.is_file():
            raise RuntimeError(f"Failed to render {out_png.name}: {res.stderr}")


def _render_svg_png(edge: Path, svg_text: str, out_png: Path, width: int, height: int) -> None:
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "*{margin:0;padding:0;box-sizing:border-box}"
        f"html,body{{width:{width}px;height:{height}px;background:transparent;overflow:hidden}}"
        f"svg{{width:{width}px;height:{height}px;display:block}}"
        f"</style></head><body>{svg_text}</body></html>"
    )
    _render_html_png(edge, html, out_png, width, height)


def _write_png_ico(out_ico: Path, frames: list[tuple[int, bytes]]) -> None:
    """Write a standard PNG-compressed Windows .ico container (supported on Windows Vista+)."""
    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = 6 + 16 * len(frames)
    entries = bytearray()
    payload = bytearray()
    for size, png_bytes in frames:
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_bytes), offset)
        payload += png_bytes
        offset += len(png_bytes)
    out_ico.write_bytes(header + bytes(entries) + bytes(payload))


def _wave_petal_path(cx: float, cy: float, half_w: float, half_h: float) -> str:
    """Generate the exact soNic tapered teardrop/lens wave path centered at (cx, cy)."""
    # Proportional control points extracted from finalized soNic.svg / soNic_icon.svg petals
    top = cy - half_h
    bot = cy + half_h
    return (
        f"M {cx:.1f},{top:.1f} "
        f"C {cx + half_w * 1.12:.1f},{cy - half_h * 0.72:.1f} "
        f"{cx + half_w * 1.05:.1f},{cy - half_h * 0.16:.1f} "
        f"{cx + half_w * 0.90:.1f},{cy + half_h * 0.24:.1f} "
        f"C {cx + half_w * 0.70:.1f},{cy + half_h * 0.68:.1f} "
        f"{cx + half_w * 0.44:.1f},{cy + half_h * 0.92:.1f} "
        f"{cx:.1f},{bot:.1f} "
        f"C {cx - half_w * 0.44:.1f},{cy + half_h * 0.92:.1f} "
        f"{cx - half_w * 0.70:.1f},{cy + half_h * 0.68:.1f} "
        f"{cx - half_w * 0.90:.1f},{cy + half_h * 0.24:.1f} "
        f"C {cx - half_w * 1.05:.1f},{cy - half_h * 0.16:.1f} "
        f"{cx - half_w * 1.12:.1f},{cy - half_h * 0.72:.1f} "
        f"{cx:.1f},{top:.1f} Z"
    )


def _extract_defs_block(svg_text: str) -> str:
    m = re.search(r"<defs>.*?</defs>", svg_text, flags=re.DOTALL)
    if not m:
        raise ValueError("Missing <defs> block in source SVG.")
    return m.group(0)


def _namespace_svg_ids(svg_text: str, suffix: str) -> str:
    """Append a unique suffix to SVG gradient/filter IDs so multiple SVGs can share one HTML page."""
    ids = re.findall(r'id="([^"]+)"', svg_text)
    out = svg_text
    for ident in ids:
        out = out.replace(f'id="{ident}"', f'id="{ident}_{suffix}"')
        out = out.replace(f"url(#{ident})", f"url(#{ident}_{suffix})")
    return out


def _build_dark_wordmark_svg(wordmark_svg: str) -> str:
    """Lift royal-blue wordmark gradient slightly for crisp readability on dark #0F172A headers."""
    dark_svg = re.sub(
        r'(<linearGradient id="gBlue"[^>]*>\s*<stop offset="0%" stop-color=")#[0-9A-Fa-f]{6}("/>\s*<stop offset="100%" stop-color=")#[0-9A-Fa-f]{6}("/>)',
        r"\g<1>#607DFF\g<2>#3B5BFF\g<3>",
        wordmark_svg,
        count=1,
    )
    if dark_svg == wordmark_svg:
        raise RuntimeError("Failed to replace gBlue gradient in soNic.svg for dark variant.")
    return dark_svg


def _build_transparent_mark_svg(icon_light_svg: str) -> str:
    """Build transparent 3-wave icon mark (no rounded box, no text) with balanced shadow margins in 232x232."""
    defs = _extract_defs_block(icon_light_svg)
    # Original 3 wave paths inside soNic_icon.svg span x in [9..187] (center 98), y in [0..200] (center 100).
    g_match = re.search(r'(<g filter="url\(#cardGlow\)">.*?</g>)', icon_light_svg, flags=re.DOTALL)
    if not g_match:
        raise ValueError("Missing cardGlow wave group in soNic_icon.svg.")
    waves_group = g_match.group(1)
    # Center horizontally on 116 (98 + 18) and leave extra bottom room for cardGlow's dy=1 drop shadow (14 top / 18 bottom).
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 232 232" width="232" height="232">\n'
        f"  {defs}\n"
        f'  <g transform="translate(18, 14)">{waves_group}</g>\n'
        "</svg>"
    )


def _build_processing_frame_svg(defs: str, frame_idx: int, total_frames: int) -> str:
    """Render one frame of the seamless voice-waveform pulse of the 3 slender soNic wave petals."""
    t = 2.0 * math.pi * frame_idx / total_frames
    # Harmonically closed integer frequencies (1x, 2x, 3x) yield a lively speech-like cadence,
    # start near the signature soNic mark silhouette at frame 0, stay unclipped within [29.5, 93.6],
    # and keep every petal slender (hh/hw >= 1.64) across all 24 frames.
    specs = [
        # (cx, base_hh, a1, p1, a2, p2, a3, p3, max_hw, min_hw, grad_id)
        (44.0, 52.0, 17.0, 0.0, 7.0, 0.4, 4.0, 0.2, 24.5, 16.5, "gOrange"),
        (108.0, 66.0, 18.0, 1.4, 6.0, 1.1, 5.0, 2.0, 27.5, 18.0, "gPink"),
        (172.0, 56.0, 17.0, 3.0, 7.0, 3.8, 4.0, 1.2, 25.0, 16.5, "gPurple"),
    ]
    paths = []
    for cx, base_hh, a1, p1, a2, p2, a3, p3, max_hw, min_hw, gid in specs:
        hh = base_hh + a1 * math.sin(t + p1) + a2 * math.sin(2.0 * t + p2) + a3 * math.sin(3.0 * t + p3)
        norm = max(0.0, min(1.0, (hh - 26.0) / (94.0 - 26.0)))
        hw = min_hw + (max_hw - min_hw) * (0.15 + 0.85 * norm)
        d = _wave_petal_path(cx, 108.0, hw, hh)
        paths.append(f'  <path d="{d}" fill="url(#{gid})"/>')
    body = "\n".join(paths)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 216 216" width="216" height="216">\n'
        f"  {defs}\n"
        '  <g filter="url(#cardGlow)">\n'
        f"{body}\n"
        "  </g>\n"
        "</svg>"
    )
    return _namespace_svg_ids(svg, f"f{frame_idx}")


def _render_processing_strip(edge: Path, icon_light_svg: str, out_png: Path) -> None:
    defs = _extract_defs_block(icon_light_svg)
    svgs = [_build_processing_frame_svg(defs, i, ANIM_FRAMES) for i in range(ANIM_FRAMES)]
    strip_w = ANIM_FRAME_SIZE * ANIM_FRAMES
    strip_h = ANIM_FRAME_SIZE
    cells = "".join(f"<div class='cell'>{s}</div>" for s in svgs)
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "*{margin:0;padding:0;box-sizing:border-box}"
        f"html,body{{width:{strip_w}px;height:{strip_h}px;background:transparent;overflow:hidden}}"
        f".strip{{display:flex;width:{strip_w}px;height:{strip_h}px}}"
        f".cell{{width:{ANIM_FRAME_SIZE}px;height:{ANIM_FRAME_SIZE}px;flex:0 0 {ANIM_FRAME_SIZE}px}}"
        f".cell svg{{width:{ANIM_FRAME_SIZE}px;height:{ANIM_FRAME_SIZE}px;display:block}}"
        f"</style></head><body><div class='strip'>{cells}</div></body></html>"
    )
    _render_html_png(edge, html, out_png, strip_w, strip_h)


def main() -> int:
    edge = _find_edge()
    wordmark_svg = (ASSETS / "soNic.svg").read_text(encoding="utf-8")
    icon_light_svg = (ASSETS / "soNic_icon.svg").read_text(encoding="utf-8")
    icon_dark_svg = (ASSETS / "soNic_icon_dark.svg").read_text(encoding="utf-8")

    dark_wordmark_svg = _build_dark_wordmark_svg(wordmark_svg)
    (ASSETS / "soNic_dark.svg").write_text(dark_wordmark_svg, encoding="utf-8")

    mark_svg = _build_transparent_mark_svg(icon_light_svg)
    (ASSETS / "soNic_mark.svg").write_text(mark_svg, encoding="utf-8")

    # Exact 684:300 = 2.28:1 aspect ratio for crisp transparent header wordmarks (no resampling in Tk)
    _render_svg_png(edge, wordmark_svg, ASSETS / "soNic_wordmark_header.png", 128, 56)
    _render_svg_png(edge, dark_wordmark_svg, ASSETS / "soNic_wordmark_header_dark.png", 128, 56)
    _render_svg_png(edge, wordmark_svg, ASSETS / "soNic_wordmark_plate.png", 119, 52)

    # Transparent 3-wave icon mark PNGs (no box, no text) for window/taskbar & fallback
    _render_svg_png(edge, mark_svg, ASSETS / "soNic_mark_32.png", 32, 32)
    _render_svg_png(edge, mark_svg, ASSETS / "soNic_mark_64.png", 64, 64)

    # Legacy rounded-square light/dark PNG icons (kept on disk for compatibility)
    for name, svg in (("light", icon_light_svg), ("dark", icon_dark_svg)):
        _render_svg_png(edge, svg, ASSETS / f"soNic_icon_{name}_32.png", 32, 32)
        _render_svg_png(edge, svg, ASSETS / f"soNic_icon_{name}_64.png", 64, 64)

    # Animated 24-frame voice-waveform processing strip (transparent RGBA, 3-wave mark only)
    _render_processing_strip(edge, icon_light_svg, ASSETS / "soNic_processing_strip.png")

    # Multi-resolution transparent Windows .ico built from exact soNic_mark.svg (all standard Win11 sizes)
    frames: list[tuple[int, bytes]] = []
    with tempfile.TemporaryDirectory() as td:
        for sz in (16, 24, 32, 48, 64, 128, 256):
            p = Path(td) / f"ico_{sz}.png"
            _render_svg_png(edge, mark_svg, p, sz, sz)
            frames.append((sz, p.read_bytes()))
    _write_png_ico(ASSETS / "soNic.ico", frames)

    for fname in (
        "soNic_dark.svg",
        "soNic_mark.svg",
        "soNic_wordmark_header.png",
        "soNic_wordmark_header_dark.png",
        "soNic_mark_32.png",
        "soNic_mark_64.png",
        "soNic_processing_strip.png",
        "soNic.ico",
    ):
        p = ASSETS / fname
        print(f"{fname}: {p.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
