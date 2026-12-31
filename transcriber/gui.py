"""soNic — Professional English desktop GUI with OS-aware Light/Dark theme switcher."""

from __future__ import annotations

from datetime import datetime
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional

from . import SUPPORTED_EXTENSIONS, __version__
from .docx_writer import DocxOptions
from .engine import DEFAULT_MODEL, DEFAULT_VAD_THRESHOLD, default_cpu_threads, detect_default_device
from .llm_review import (
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_OPENAI_COMPAT_BASE_URL,
    DEFAULT_THINKING_LEVEL,
    VALID_LLM_PROVIDERS,
    VALID_THINKING_LEVELS,
    LLMConfig,
    has_api_key_in_env,
    redact_secret,
    resolve_api_key,
)
from .media import discover_media_files, terminate_processes_for_event
from .native_accel import native_status_summary
from .paragraphs import _LATIN_CHAR_RE, _RTL_CHAR_RE, is_rtl_language
from .pipeline import PipelineConfig, ProgressEvent, _safe_combined_filename, run_pipeline
from .theme import (
    BRAND_BLUE,
    BRAND_ORANGE,
    BRAND_PINK,
    BRAND_PURPLE,
    ThemePalette,
    apply_windows_titlebar_theme,
    apply_windows_window_icon,
    configure_ttk_styles,
    destroy_windows_icons,
    detect_system_theme,
    get_palette,
    load_theme_preference,
    normalize_theme_mode,
    save_theme_preference,
    set_windows_app_user_model_id,
)
from .tinyasr_engine import (
    DEFAULT_TINYASR_BEAM,
    DEFAULT_TINYASR_MODEL,
    _match_model_lang,
    default_tinyasr_model_for_language,
    discover_tinyasr_models,
    known_tinyasr_model_langs,
    tinyasr_bundle_status,
)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
APP_DISPLAY_NAME = "soNic"
_LOGO_ANIM_INTERVAL_MS = 50


def _ensure_std_streams() -> None:
    """Prevent tqdm/logging crashes when launched via pythonw.exe (where stdout/stderr are None)."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


ENGINE_MODES = [
    ("TinyASR (Offline, Fast - No API Key)", "tinyasr"),
    ("Local Whisper Only (Offline)", "local"),
    ("Gemini 4 Neon (LLM Transcribe + Review)", "gemini"),
    ("Hybrid (Local Whisper + LLM Review)", "hybrid"),
]

THEME_MODES = [
    ("System", "system"),
    ("Light", "light"),
    ("Dark", "dark"),
]


def _tinyasr_model_choices() -> List[str]:
    found = discover_tinyasr_models()
    choices: List[str] = []
    for name in [DEFAULT_TINYASR_MODEL, *found]:
        if name and name not in choices:
            choices.append(name)
    return choices


LLM_MODELS = [
    "gemini-4-neon",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-transcribe",
]

WHISPER_MODELS = [
    "large-v3-turbo",
    "large-v3",
    "medium",
    "small",
    "base",
    "tiny",
]

LANGUAGES = [
    ("fa (Persian)", "fa"),
    ("auto (Auto-detect)", "auto"),
    ("en (English)", "en"),
    ("de (German)", "de"),
    ("fr (French)", "fr"),
    ("ar (Arabic)", "ar"),
    ("tr (Turkish)", "tr"),
]

PERSIAN_FONTS = [
    "B Nazanin",
    "B Mitra",
    "B Zar",
    "Tahoma",
    "Vazirmatn",
    "Arial",
    "Segoe UI",
]

LATIN_FONTS = [
    "Segoe UI",
    "Calibri",
    "Arial",
    "Tahoma",
    "Times New Roman",
]


def _english_ui_message(text: str) -> str:
    """Strip bilingual ' / <RTL>' tails so GUI chrome remains strictly English."""
    raw = str(text or "")
    if " / " in raw:
        parts = [p.strip() for p in raw.split(" / ") if p.strip()]
        english_parts = [p for p in parts if not _RTL_CHAR_RE.search(p)]
        if english_parts:
            return " - ".join(english_parts)
    return raw


def _format_eta(seconds: Optional[float]) -> str:
    if seconds is None:
        return "Calculating..."
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _draw_rounded_rect(canvas: tk.Canvas, x1: int, y1: int, x2: int, y2: int, r: int, **kwargs) -> int:
    """Draw a smooth rounded rectangle polygon on a Tk Canvas."""
    points = [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, splinesteps=24, **kwargs)


def _format_bidi_line(text: str) -> str:
    """Wrap each RTL line in Unicode RLE..PDF so Tcl/Tk 8.6 orders mixed Persian/English accurately."""
    if not _RTL_CHAR_RE.search(text):
        return text
    out: List[str] = []
    for part in text.splitlines(keepends=True):
        stripped = part.rstrip("\r\n")
        eol = part[len(stripped):]
        if _RTL_CHAR_RE.search(stripped):
            out.append(f"\u202b{stripped}\u202c{eol}")
        else:
            out.append(part)
    return "".join(out)


def _make_scrolled_text(parent: tk.Misc, **text_kwargs) -> tuple[tk.Frame, tk.Text, ttk.Scrollbar]:
    """Create a tk.Text paired with a theme-aware ttk.Scrollbar inside a hairline-bordered frame."""
    wrapper = tk.Frame(parent, bd=0, highlightthickness=1)
    text_widget = tk.Text(wrapper, bd=0, relief="flat", highlightthickness=0, **text_kwargs)
    scrollbar = ttk.Scrollbar(wrapper, orient=tk.VERTICAL, command=text_widget.yview)
    text_widget.configure(yscrollcommand=scrollbar.set)
    text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    return wrapper, text_widget, scrollbar


class TranscriberApp(tk.Tk):
    """soNic desktop GUI for batch transcribing voice and screen recordings to DOCX."""

    def __init__(
        self,
        theme_mode: Optional[str] = None,
        settings_path: Optional[Path] = None,
    ) -> None:
        _ensure_std_streams()
        # Must run before creating the Tk window so Windows taskbar groups under soNic, not pythonw.exe.
        set_windows_app_user_model_id()
        super().__init__()
        self.title(f"{APP_DISPLAY_NAME} — Voice & Screen Transcriber")
        self.geometry("1100x768")
        self.minsize(860, 720)

        self._settings_path = settings_path
        self._theme_mode: str = (
            normalize_theme_mode(theme_mode)
            if theme_mode is not None
            else load_theme_preference(settings_path)
        )
        self._last_system_theme: str = detect_system_theme()
        self._palette: ThemePalette = get_palette(self._theme_mode, self._last_system_theme)
        self._theme_poll_counter: int = 0

        self._ui_queue: "queue.Queue[ProgressEvent | tuple]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._cancel_event: Optional[threading.Event] = None
        self._selected_files: List[Path] = []
        self._last_output_dir: Optional[Path] = None
        self._printed_preview_file: Optional[str] = None
        self._revision_count: int = 0
        self._poll_job: Optional[str] = None
        self._anim_job: Optional[str] = None
        self._anim_frame_idx: int = 0
        self._is_running: bool = False
        self._api_key_visible: bool = False

        # Brand image & Win32 icon references (kept alive for Tk / window lifetime)
        self._logo_header_img: Optional[tk.PhotoImage] = None
        self._logo_header_dark_img: Optional[tk.PhotoImage] = None
        self._icon_mark_img: Optional[tk.PhotoImage] = None
        self._icon_mark_32_img: Optional[tk.PhotoImage] = None
        self._processing_frames: List[tk.PhotoImage] = []
        self._ico_path: Optional[Path] = None
        self._win_hicons: tuple[int, int] = (0, 0)
        self._last_icon_hwnd: int = 0
        self._load_brand_assets()

        self._style = ttk.Style(self)
        self._bordered_containers: List[tk.Widget] = []
        self._text_widgets: List[tk.Text] = []
        self.theme_buttons: Dict[str, ttk.Button] = {}
        self.theme_mode_var = tk.StringVar(value=self._theme_mode)
        self.active_theme_var = tk.StringVar(value="")
        self._api_key_trace_id: Optional[str] = None

        configure_ttk_styles(self, self._style, self._palette)
        self._build_ui()
        self._api_key_trace_id = self.api_key_var.trace_add("write", lambda *_a: self._sync_api_key_indicators())
        self._apply_theme(self._palette, update_window_chrome=True)
        self._sync_engine_state()
        self.bind("<FocusIn>", self._on_focus_in, add="+")
        self.bind("<Map>", self._on_map, add="+")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_job = self.after(120, self._poll_queue)

    # ---- Assets & Theme ----
    def _load_brand_assets(self) -> None:
        try:
            wm_hdr = ASSETS_DIR / "soNic_wordmark_header.png"
            wm_hdr_dark = ASSETS_DIR / "soNic_wordmark_header_dark.png"
            mark_64 = ASSETS_DIR / "soNic_mark_64.png"
            mark_32 = ASSETS_DIR / "soNic_mark_32.png"
            if not mark_64.is_file():
                mark_64 = ASSETS_DIR / "soNic_icon_light_64.png"
            if not mark_32.is_file():
                mark_32 = ASSETS_DIR / "soNic_icon_light_32.png"
            if wm_hdr.is_file():
                self._logo_header_img = tk.PhotoImage(file=str(wm_hdr))
            if wm_hdr_dark.is_file():
                self._logo_header_dark_img = tk.PhotoImage(file=str(wm_hdr_dark))
            if mark_64.is_file():
                self._icon_mark_img = tk.PhotoImage(file=str(mark_64))
            if mark_32.is_file():
                self._icon_mark_32_img = tk.PhotoImage(file=str(mark_32))
            ico_path = ASSETS_DIR / "soNic.ico"
            if sys.platform == "win32" and ico_path.is_file():
                self._ico_path = ico_path
                self.iconbitmap(default=str(ico_path))
        except Exception:
            pass

        try:
            strip_path = ASSETS_DIR / "soNic_processing_strip.png"
            if strip_path.is_file():
                strip = tk.PhotoImage(file=str(strip_path))
                fw = fh = strip.height()
                count = (strip.width() // fw) if fw > 0 else 0
                frames: List[tk.PhotoImage] = []
                for idx in range(count):
                    frame = tk.PhotoImage(width=fw, height=fh)
                    frame.tk.call(frame, "copy", strip, "-from", idx * fw, 0, (idx + 1) * fw, fh, "-to", 0, 0)
                    frames.append(frame)
                self._processing_frames = frames
        except Exception:
            self._processing_frames = []

    def _current_outer_hwnd(self) -> int:
        if sys.platform != "win32":
            return 0
        try:
            import ctypes

            get_parent = ctypes.windll.user32.GetParent
            get_parent.argtypes = [ctypes.c_void_p]
            get_parent.restype = ctypes.c_void_p
            wid = self.winfo_id()
            return int(get_parent(ctypes.c_void_p(wid)) or wid)
        except Exception:
            return 0

    def _sync_windows_icon(self, force: bool = False) -> None:
        if sys.platform != "win32" or self._ico_path is None:
            return
        hwnd = self._current_outer_hwnd()
        if not force and hwnd and hwnd == self._last_icon_hwnd and all(self._win_hicons):
            return
        new_big, new_small = apply_windows_window_icon(self, self._ico_path)
        if not (new_big or new_small):
            return
        old_big, old_small = self._win_hicons
        # Replace and free each icon slot independently so a partial LoadImageW failure
        # never destroys an HICON that the HWND is still referencing.
        kept_big = new_big if new_big else old_big
        kept_small = new_small if new_small else old_small
        to_destroy = tuple(
            h
            for new_h, old_h in ((new_big, old_big), (new_small, old_small))
            if new_h and old_h and old_h != new_h
            for h in (old_h,)
        )
        self._win_hicons = (kept_big, kept_small)
        self._last_icon_hwnd = self._current_outer_hwnd() or hwnd
        destroy_windows_icons(to_destroy)

    def _on_map(self, _event: tk.Event) -> None:
        self._sync_windows_icon(force=False)

    def _update_logo_display(self) -> None:
        p = self._palette
        logo_bg = p.logo_plate_bg if p.logo_plate_bg is not None else p.surface
        if self._is_running and self._processing_frames:
            frame = self._processing_frames[self._anim_frame_idx % len(self._processing_frames)]
            self.logo_label.configure(image=frame, bg=logo_bg, fg=p.accent, text="")
            return
        img = self._logo_header_dark_img if (p.is_dark and self._logo_header_dark_img is not None) else self._logo_header_img
        if img is not None:
            self.logo_label.configure(image=img, bg=logo_bg, fg=p.accent if p.is_dark else BRAND_BLUE, text="")
        else:
            self.logo_label.configure(image="", text=APP_DISPLAY_NAME, bg=logo_bg, fg=p.accent if p.is_dark else BRAND_BLUE)

    def _cancel_anim_job(self) -> None:
        job = getattr(self, "_anim_job", None)
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
            self._anim_job = None

    def _start_logo_animation(self) -> None:
        self._cancel_anim_job()
        self._anim_frame_idx = 0
        self._update_logo_display()
        if self._processing_frames and self.winfo_exists():
            self._anim_job = self.after(_LOGO_ANIM_INTERVAL_MS, self._step_logo_animation)

    def _step_logo_animation(self) -> None:
        self._cancel_anim_job()
        if not self._is_running or not self._processing_frames or not self.winfo_exists():
            return
        self._anim_frame_idx = (self._anim_frame_idx + 1) % len(self._processing_frames)
        self._update_logo_display()
        self._anim_job = self.after(_LOGO_ANIM_INTERVAL_MS, self._step_logo_animation)

    def _stop_logo_animation(self) -> None:
        self._cancel_anim_job()
        self._anim_frame_idx = 0
        self._update_logo_display()

    @property
    def theme_mode(self) -> str:
        return self._theme_mode

    @property
    def active_theme_name(self) -> str:
        return self._palette.name

    def set_theme_mode(self, mode: str, persist: bool = True) -> None:
        normalized = normalize_theme_mode(mode)
        self._theme_mode = normalized
        self.theme_mode_var.set(normalized)
        if persist:
            save_theme_preference(normalized, self._settings_path)
        self._last_system_theme = detect_system_theme()
        palette = get_palette(normalized, self._last_system_theme)
        self._apply_theme(palette, update_window_chrome=True)

    def _on_focus_in(self, _event: tk.Event) -> None:
        if self._theme_mode == "system":
            self._check_system_theme_change()

    def _check_system_theme_change(self) -> None:
        if self._theme_mode != "system":
            return
        current = detect_system_theme()
        if current != self._last_system_theme:
            self._last_system_theme = current
            self._apply_theme(get_palette("system", current), update_window_chrome=True)

    def _apply_theme(self, palette: ThemePalette, update_window_chrome: bool = False) -> None:
        self._palette = palette
        p = palette
        configure_ttk_styles(self, self._style, p)
        self.configure(background=p.bg)

        # Fixed-size header logo canvas (zero layout jump between Light/Dark and idle/processing)
        self.logo_plate.configure(bg=p.surface)
        self.logo_plate.delete("plate_bg")
        if p.logo_plate_bg is not None:
            _draw_rounded_rect(
                self.logo_plate,
                1, 1, 133, 57, 9,
                fill=p.logo_plate_bg,
                outline=p.logo_plate_border or p.border,
                width=1,
                tags="plate_bg",
            )
            self.logo_plate.tag_lower("plate_bg")
        self._update_logo_display()

        # Update segmented theme button states
        for mode_code, btn in self.theme_buttons.items():
            btn.configure(style="SegActive.TButton" if mode_code == self._theme_mode else "Seg.TButton")

        # Update bordered tk.Frame wrappers & classic tk widgets
        for box in self._bordered_containers:
            box.configure(bg=p.input_bg, highlightbackground=p.border_strong, highlightcolor=p.accent)

        self.files_listbox.configure(
            bg=p.input_bg,
            fg=p.fg,
            selectbackground=p.select_bg,
            selectforeground=p.select_fg,
            highlightthickness=0,
            bd=0,
        )
        self.empty_queue_lbl.configure(bg=p.input_bg, fg=p.fg_muted)

        for tw in self._text_widgets:
            tw.configure(
                bg=p.input_bg,
                fg=p.fg,
                insertbackground=p.fg,
                selectbackground=p.select_bg,
                selectforeground=p.select_fg,
            )

        self.preview_box.tag_configure("file_hdr", foreground=p.accent_soft_fg, font=("Segoe UI", 9, "bold"))
        self.preview_box.tag_configure("rtl_line", justify=tk.RIGHT)
        self.preview_box.tag_configure("ts_tag", foreground=p.fg_muted, font=("Consolas", 8))

        self.log_box.configure(fg=p.log_fg)
        self.log_box.tag_configure("log_ts", foreground=p.log_ts_fg)
        self.log_box.tag_configure("log_err", foreground=p.log_err_fg)

        self.revisions_box.tag_configure("rev_hdr", foreground=p.accent_soft_fg, font=("Segoe UI", 9, "bold"))
        self.revisions_box.tag_configure("rev_lbl", foreground=p.fg_muted, font=("Segoe UI", 8, "bold"))
        self.revisions_box.tag_configure("rev_old", foreground=p.diff_old)
        self.revisions_box.tag_configure("rev_new", foreground=p.diff_new)
        self.revisions_box.tag_configure("rev_reason", foreground=p.fg_muted, font=("Segoe UI", 8))
        self.revisions_box.tag_configure("rtl_line", justify=tk.RIGHT)

        # Status text in footer
        if self._theme_mode == "system":
            self.active_theme_var.set(f"Theme: System ({p.name.capitalize()})")
        else:
            self.active_theme_var.set(f"Theme: {p.name.capitalize()}")

        self._draw_brand_ribbon()
        self._sync_api_key_indicators()

        if update_window_chrome:
            if sys.platform == "win32" and self._ico_path is not None:
                # Attach crisp multi-res transparent soNic.ico via WM_SETICON; don't clobber with iconphoto.
                self._sync_windows_icon(force=True)
            else:
                valid_icons = tuple(img for img in (self._icon_mark_img, self._icon_mark_32_img) if img is not None)
                if valid_icons:
                    try:
                        self.iconphoto(True, *valid_icons)
                    except Exception:
                        pass
            apply_windows_titlebar_theme(self, p.is_dark)

    def _draw_brand_ribbon(self, _event: Optional[tk.Event] = None) -> None:
        w = max(4, self.brand_ribbon.winfo_width())
        self.brand_ribbon.delete("all")
        # Proportional brand accent echoing the 3 flowing waves + royal blue N
        stops = [
            (0.00, 0.22, BRAND_ORANGE),
            (0.22, 0.48, BRAND_PINK),
            (0.48, 0.72, BRAND_PURPLE),
            (0.72, 1.00, BRAND_BLUE),
        ]
        for x0, x1, color in stops:
            self.brand_ribbon.create_rectangle(int(w * x0), 0, int(w * x1) + 1, 3, fill=color, outline="")

    # ---- UI Construction ----
    def _build_ui(self) -> None:
        # 3px tri-color brand accent ribbon at very top
        self.brand_ribbon = tk.Canvas(self, height=3, bd=0, highlightthickness=0)
        self.brand_ribbon.pack(fill=tk.X, side=tk.TOP)
        self.brand_ribbon.bind("<Configure>", self._draw_brand_ribbon)

        # Elevated Header Bar
        header_outer = ttk.Frame(self, style="Header.TFrame", padding=(12, 6))
        header_outer.pack(fill=tk.X, side=tk.TOP)
        ttk.Frame(self, height=1, style="Divider.TFrame").pack(fill=tk.X, side=tk.TOP)

        hdr_left = ttk.Frame(header_outer, style="Header.TFrame")
        hdr_left.pack(side=tk.LEFT, fill=tk.Y)

        self.logo_plate = tk.Canvas(hdr_left, width=134, height=58, bd=0, highlightthickness=0)
        self.logo_plate.pack(side=tk.LEFT, pady=1)
        self.logo_label = tk.Label(self.logo_plate, text=APP_DISPLAY_NAME, font=("Segoe UI Black", 16, "bold"), bd=0)
        self.logo_plate.create_window(67, 29, window=self.logo_label, anchor="center")

        ttk.Frame(hdr_left, width=1, style="Divider.TFrame").pack(side=tk.LEFT, fill=tk.Y, padx=(10, 10), pady=4)

        tagline_col = ttk.Frame(hdr_left, style="Header.TFrame")
        tagline_col.pack(side=tk.LEFT, fill=tk.Y, pady=2)
        ttk.Label(tagline_col, text="Voice & Screen Transcriber", style="Header.TLabel").pack(anchor="w")
        ttk.Label(tagline_col, text="TinyASR  ·  Rust/C++20  ·  DOCX", style="Tagline.TLabel").pack(anchor="w")

        hdr_right = ttk.Frame(header_outer, style="Header.TFrame")
        hdr_right.pack(side=tk.RIGHT)

        dev, ct = detect_default_device()
        self._device_summary = f"Whisper: {dev.upper()} ({ct})"
        ttk.Label(hdr_right, text=native_status_summary(), style="Chip.TLabel").pack(side=tk.LEFT, padx=(0, 8))

        seg_track = ttk.Frame(hdr_right, style="SegTrack.TFrame", padding=2)
        seg_track.pack(side=tk.LEFT)
        for label, code in THEME_MODES:
            btn = ttk.Button(
                seg_track,
                text=label,
                style="Seg.TButton",
                command=lambda m=code: self.set_theme_mode(m),
            )
            btn.pack(side=tk.LEFT, padx=1)
            self.theme_buttons[code] = btn

        # Footer strip packed at bottom first so main area gets remaining height cleanly
        ttk.Frame(self, height=1, style="Divider.TFrame").pack(fill=tk.X, side=tk.BOTTOM)
        footer = ttk.Frame(self, style="StatusBar.TFrame", padding=(12, 3))
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(footer, text=f"{APP_DISPLAY_NAME} v{__version__}  ·  Apache-2.0 License", style="Footer.TLabel").pack(side=tk.LEFT)
        ttk.Label(footer, textvariable=self.active_theme_var, style="Footer.TLabel").pack(side=tk.RIGHT)
        ttk.Label(footer, text=f"{self._device_summary}   ·   ", style="Footer.TLabel").pack(side=tk.RIGHT)

        # Main workspace container
        body = ttk.Frame(self, style="App.TFrame", padding=(10, 8, 10, 8))
        body.pack(fill=tk.BOTH, expand=True)

        # Top 2-column row: Media Queue + Glossary (Left) | Tabbed Settings (Right)
        top_grid = ttk.Frame(body, style="App.TFrame")
        top_grid.pack(fill=tk.X, pady=(0, 8))
        top_grid.columnconfigure(0, weight=10, minsize=340)
        top_grid.columnconfigure(1, weight=11, minsize=395)

        left_col = ttk.Frame(top_grid, style="App.TFrame")
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        right_col = ttk.Frame(top_grid, style="App.TFrame")
        right_col.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        # --- Card 1: Media Queue ---
        files_card = ttk.Frame(left_col, style="Card.TFrame", padding=(10, 8))
        files_card.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        f_hdr = ttk.Frame(files_card, style="CardInner.TFrame")
        f_hdr.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(f_hdr, text="Input Media Queue", style="CardTitle.TLabel").pack(side=tk.LEFT)
        self.file_count_lbl = ttk.Label(f_hdr, text="0 files", style="CountBadge.TLabel")
        self.file_count_lbl.pack(side=tk.RIGHT)

        btn_row = ttk.Frame(files_card, style="CardInner.TFrame")
        btn_row.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(btn_row, text="Add Files...", style="Toolbar.TButton", command=self._add_files).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(btn_row, text="Add Folder...", style="Toolbar.TButton", command=self._add_folder).pack(side=tk.LEFT, padx=(0, 4))
        self.recursive_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(btn_row, text="Subfolders", variable=self.recursive_var).pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(btn_row, text="Clear", style="Toolbar.TButton", command=self._clear_files).pack(side=tk.RIGHT)
        ttk.Button(btn_row, text="Remove", style="Toolbar.TButton", command=self._remove_selected).pack(side=tk.RIGHT, padx=(0, 4))

        list_wrap = tk.Frame(files_card, bd=0, highlightthickness=1)
        list_wrap.pack(fill=tk.BOTH, expand=True)
        self._bordered_containers.append(list_wrap)

        self.files_listbox = tk.Listbox(list_wrap, height=5, selectmode=tk.EXTENDED, activestyle="none")
        list_scroll = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.files_listbox.yview)
        self.files_listbox.configure(yscrollcommand=list_scroll.set)
        self.files_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.files_listbox.bind("<Delete>", lambda _e: self._remove_selected())

        self.empty_queue_lbl = tk.Label(
            self.files_listbox,
            text="No files queued.\nClick 'Add Files...' or 'Add Folder...' (.aac, .mp3, .wav, .mp4, .mkv, ...)",
            font=("Segoe UI", 8),
            justify=tk.CENTER,
            wraplength=280,
        )
        self.empty_queue_lbl.place(relx=0.5, rely=0.5, anchor="center")
        self.files_listbox.bind(
            "<Configure>",
            lambda e: self.empty_queue_lbl.configure(wraplength=max(140, e.width - 28)),
            add="+",
        )

        # --- Card 2: Glossary / Context Hint ---
        prompt_card = ttk.Frame(left_col, style="Card.TFrame", padding=(10, 7))
        prompt_card.pack(fill=tk.X)
        p_hdr = ttk.Frame(prompt_card, style="CardInner.TFrame")
        p_hdr.pack(fill=tk.X, pady=(0, 3))
        ttk.Label(p_hdr, text="Glossary / Context Hint", style="CardTitle.TLabel").pack(side=tk.LEFT)
        ttk.Label(p_hdr, text="Optional — e.g. HPLC, PCR, ...", style="Caption.TLabel").pack(side=tk.RIGHT)

        prompt_wrap, self.prompt_text, _ = _make_scrolled_text(prompt_card, width=20, height=2, wrap=tk.WORD, padx=6, pady=4)
        prompt_wrap.pack(fill=tk.X)
        self._bordered_containers.append(prompt_wrap)
        self._text_widgets.append(self.prompt_text)

        # --- Card 3: Tabbed Configuration Settings ---
        settings_card = ttk.Frame(right_col, style="Card.TFrame", padding=(8, 6))
        settings_card.pack(fill=tk.BOTH, expand=True)

        self.settings_notebook = ttk.Notebook(settings_card, style="Settings.TNotebook")
        self.settings_notebook.pack(fill=tk.BOTH, expand=True)

        eng_tab = ttk.Frame(self.settings_notebook, style="CardInner.TFrame", padding=(6, 7))
        out_tab = ttk.Frame(self.settings_notebook, style="CardInner.TFrame", padding=(6, 7))
        llm_tab = ttk.Frame(self.settings_notebook, style="CardInner.TFrame", padding=(6, 7))
        self.settings_notebook.add(eng_tab, text="Engine & Model")
        self.settings_notebook.add(out_tab, text="Word Output (.docx)")
        self.settings_notebook.add(llm_tab, text="LLM & API")

        # -- Settings Tab 0: Engine & Model --
        ttk.Label(eng_tab, text="Engine", style="FormLabel.TLabel").grid(row=0, column=0, sticky="w", pady=3)
        self.engine_display_var = tk.StringVar(value=ENGINE_MODES[0][0])
        eng_cb = ttk.Combobox(eng_tab, textvariable=self.engine_display_var, values=[x[0] for x in ENGINE_MODES], state="readonly", width=26)
        eng_cb.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=3)
        eng_cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_engine_state())

        badge_row = ttk.Frame(eng_tab, style="CardInner.TFrame")
        badge_row.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=(0, 4))
        self.engine_badge_lbl = ttk.Label(badge_row, text="Offline · Zero API Key", style="BadgeOk.TLabel")
        self.engine_badge_lbl.pack(side=tk.LEFT)
        self.llm_shortcut_btn = ttk.Button(
            badge_row,
            text="Open LLM & API",
            style="Link.TButton",
            command=lambda: self.settings_notebook.select(2),
        )
        # Packed dynamically in _sync_engine_state when gemini/hybrid mode is active

        ttk.Label(eng_tab, text="Language", style="FormLabel.TLabel").grid(row=2, column=0, sticky="w", pady=3)
        lang_row = ttk.Frame(eng_tab, style="CardInner.TFrame")
        lang_row.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=3)
        self.lang_display_var = tk.StringVar(value=LANGUAGES[0][0])
        self.lang_cb = ttk.Combobox(lang_row, textvariable=self.lang_display_var, values=[x[0] for x in LANGUAGES], state="readonly", width=19)
        self.lang_cb.pack(side=tk.LEFT)
        self.lang_cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_tinyasr_model_for_lang())
        self.resume_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(lang_row, text="Resume checkpoint", variable=self.resume_var).pack(side=tk.RIGHT)

        ttk.Frame(eng_tab, height=1, style="Divider.TFrame").grid(row=3, column=0, columnspan=3, sticky="ew", pady=(5, 4))

        ttk.Label(eng_tab, text="TinyASR", style="FormLabel.TLabel").grid(row=4, column=0, sticky="w", pady=3)
        ta_row = ttk.Frame(eng_tab, style="CardInner.TFrame")
        ta_row.grid(row=4, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=3)
        self.tinyasr_model_var = tk.StringVar(value=DEFAULT_TINYASR_MODEL)
        self.tinyasr_model_cb = ttk.Combobox(ta_row, textvariable=self.tinyasr_model_var, values=_tinyasr_model_choices(), width=9)
        self.tinyasr_model_cb.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(ta_row, text="Beam", style="Caption.TLabel").pack(side=tk.LEFT, padx=(0, 2))
        self.tinyasr_beam_var = tk.StringVar(value=str(DEFAULT_TINYASR_BEAM))
        self.tinyasr_beam_spin = ttk.Spinbox(ta_row, from_=1, to=10, textvariable=self.tinyasr_beam_var, width=2)
        self.tinyasr_beam_spin.pack(side=tk.LEFT, padx=(0, 5))
        self.tinyasr_para_var = tk.BooleanVar(value=True)
        self.tinyasr_para_cb = ttk.Checkbutton(ta_row, text="TinyPar", variable=self.tinyasr_para_var)
        self.tinyasr_para_cb.pack(side=tk.LEFT, padx=(0, 3))
        self.tinyasr_lid_var = tk.BooleanVar(value=True)
        self.tinyasr_lid_cb = ttk.Checkbutton(ta_row, text="Auto-LID", variable=self.tinyasr_lid_var)
        self.tinyasr_lid_cb.pack(side=tk.LEFT)

        ttk.Label(eng_tab, text="Whisper", style="FormLabel.TLabel").grid(row=5, column=0, sticky="w", pady=3)
        wc_row = ttk.Frame(eng_tab, style="CardInner.TFrame")
        wc_row.grid(row=5, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=3)
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        self.whisper_model_cb = ttk.Combobox(wc_row, textvariable=self.model_var, values=WHISPER_MODELS, width=14)
        self.whisper_model_cb.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(wc_row, text="B", style="Caption.TLabel").pack(side=tk.LEFT, padx=(0, 2))
        self.beam_var = tk.StringVar(value="1")
        self.beam_spin = ttk.Spinbox(wc_row, from_=1, to=8, textvariable=self.beam_var, width=2)
        self.beam_spin.pack(side=tk.LEFT, padx=(0, 4))
        self.vad_var = tk.BooleanVar(value=True)
        self.vad_cb = ttk.Checkbutton(wc_row, text="VAD", variable=self.vad_var, command=self._sync_vad_state)
        self.vad_cb.pack(side=tk.LEFT, padx=(0, 2))
        self.vad_threshold_var = tk.StringVar(value=f"{DEFAULT_VAD_THRESHOLD:.2f}")
        self.vad_threshold_spin = ttk.Spinbox(wc_row, from_=0.05, to=0.90, increment=0.05, textvariable=self.vad_threshold_var, width=4)
        self.vad_threshold_spin.pack(side=tk.LEFT)

        ttk.Label(eng_tab, text="Compute", style="FormLabel.TLabel").grid(row=6, column=0, sticky="w", pady=3)
        perf_row = ttk.Frame(eng_tab, style="CardInner.TFrame")
        perf_row.grid(row=6, column=1, columnspan=2, sticky="ew", padx=(6, 0), pady=3)
        ttk.Label(perf_row, text="Threads", style="Caption.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.threads_var = tk.StringVar(value=str(default_cpu_threads()))
        self.threads_spin = ttk.Spinbox(perf_row, from_=1, to=32, textvariable=self.threads_var, width=3)
        self.threads_spin.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(perf_row, text="Chunk (sec)", style="Caption.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.chunk_sec_var = tk.StringVar(value="300")
        ttk.Spinbox(perf_row, from_=30, to=900, increment=30, textvariable=self.chunk_sec_var, width=5).pack(side=tk.LEFT)

        eng_tab.columnconfigure(1, weight=1)

        # -- Settings Tab 1: Word Output (.docx) --
        ttk.Label(out_tab, text="Output Folder", style="FormLabel.TLabel").grid(row=0, column=0, sticky="w", pady=3)
        self.output_dir_var = tk.StringVar(value=str(Path.home() / "Documents" / "Transcripts"))
        ttk.Entry(out_tab, textvariable=self.output_dir_var, width=20).grid(row=0, column=1, sticky="ew", padx=(8, 5), pady=3)
        ttk.Button(out_tab, text="Browse...", command=self._choose_output_dir, width=8).grid(row=0, column=2, pady=3)

        ttk.Label(out_tab, text="Output Mode", style="FormLabel.TLabel").grid(row=1, column=0, sticky="w", pady=3)
        mode_row = ttk.Frame(out_tab, style="CardInner.TFrame")
        mode_row.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)
        self.output_mode_var = tk.StringVar(value="both")
        ttk.Combobox(mode_row, textvariable=self.output_mode_var, values=["both", "combined", "individual"], state="readonly", width=11).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(mode_row, text="Layout", style="Caption.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.layout_var = tk.StringVar(value="paragraphs")
        ttk.Combobox(mode_row, textvariable=self.layout_var, values=["paragraphs", "segments", "plain"], state="readonly", width=11).pack(side=tk.LEFT)

        ttk.Label(out_tab, text="Combined Name", style="FormLabel.TLabel").grid(row=2, column=0, sticky="w", pady=3)
        self.combined_name_var = tk.StringVar(value="combined_transcript.docx")
        ttk.Entry(out_tab, textvariable=self.combined_name_var).grid(row=2, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)

        ttk.Label(out_tab, text="Document Title", style="FormLabel.TLabel").grid(row=3, column=0, sticky="w", pady=3)
        self.title_var = tk.StringVar(value="")
        ttk.Entry(out_tab, textvariable=self.title_var).grid(row=3, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)

        ttk.Label(out_tab, text="FA / EN Fonts", style="FormLabel.TLabel").grid(row=4, column=0, sticky="w", pady=3)
        font_pair = ttk.Frame(out_tab, style="CardInner.TFrame")
        font_pair.grid(row=4, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)
        self.font_fa_var = tk.StringVar(value="B Nazanin")
        self.font_en_var = tk.StringVar(value="Segoe UI")
        ttk.Combobox(font_pair, textvariable=self.font_fa_var, values=PERSIAN_FONTS, width=12).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Combobox(font_pair, textvariable=self.font_en_var, values=LATIN_FONTS, width=12).pack(side=tk.LEFT)

        out_caption = ttk.Label(
            out_tab,
            text="DOCX writer applies OpenXML RTL/BiDi paragraph formatting automatically for Persian & Arabic.",
            style="Caption.TLabel",
            wraplength=330,
        )
        out_caption.grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 0))
        out_tab.bind("<Configure>", lambda e: out_caption.configure(wraplength=max(200, min(330, e.width - 16))), add="+")
        out_tab.columnconfigure(1, weight=1)

        # -- Settings Tab 2: LLM & API --
        ttk.Label(llm_tab, text="Provider / Depth", style="FormLabel.TLabel").grid(row=0, column=0, sticky="w", pady=3)
        prov_row = ttk.Frame(llm_tab, style="CardInner.TFrame")
        prov_row.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)
        self.llm_provider_var = tk.StringVar(value=DEFAULT_LLM_PROVIDER)
        self.thinking_level_var = tk.StringVar(value=DEFAULT_THINKING_LEVEL)
        self.llm_provider_cb = ttk.Combobox(prov_row, textvariable=self.llm_provider_var, values=list(VALID_LLM_PROVIDERS), state="readonly", width=16)
        self.llm_provider_cb.pack(side=tk.LEFT, padx=(0, 8))
        self.llm_provider_cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_engine_state())
        self.thinking_cb = ttk.Combobox(prov_row, textvariable=self.thinking_level_var, values=list(VALID_THINKING_LEVELS), state="readonly", width=8)
        self.thinking_cb.pack(side=tk.LEFT)

        ttk.Label(llm_tab, text="LLM Model", style="FormLabel.TLabel").grid(row=1, column=0, sticky="w", pady=3)
        self.llm_model_var = tk.StringVar(value=DEFAULT_LLM_MODEL)
        self.llm_model_cb = ttk.Combobox(llm_tab, textvariable=self.llm_model_var, values=LLM_MODELS, width=22)
        self.llm_model_cb.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)

        ttk.Label(llm_tab, text="API Key", style="FormLabel.TLabel").grid(row=2, column=0, sticky="w", pady=3)
        key_row = ttk.Frame(llm_tab, style="CardInner.TFrame")
        key_row.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)
        self.api_key_var = tk.StringVar(value="")
        self.api_key_entry = ttk.Entry(key_row, textvariable=self.api_key_var, show="*", width=16)
        self.api_key_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.api_key_toggle_btn = ttk.Button(key_row, text="Show", style="Toolbar.TButton", command=self._toggle_api_key_visibility)
        self.api_key_toggle_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.api_key_status_lbl = ttk.Label(key_row, text="", style="Hint.TLabel")
        self.api_key_status_lbl.pack(side=tk.LEFT)

        ttk.Label(llm_tab, text="Base URL", style="FormLabel.TLabel").grid(row=3, column=0, sticky="w", pady=3)
        self.base_url_var = tk.StringVar(value=DEFAULT_OPENAI_COMPAT_BASE_URL)
        self.base_url_entry = ttk.Entry(llm_tab, textvariable=self.base_url_var)
        self.base_url_entry.grid(row=3, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=3)

        rev_row = ttk.Frame(llm_tab, style="CardInner.TFrame")
        rev_row.grid(row=4, column=0, columnspan=3, sticky="ew", pady=4)
        self.llm_review_var = tk.BooleanVar(value=True)
        self.llm_review_cb = ttk.Checkbutton(rev_row, text="Contextual sentence check & repair", variable=self.llm_review_var)
        self.llm_review_cb.pack(side=tk.LEFT)
        ttk.Label(rev_row, text="Workers", style="Caption.TLabel").pack(side=tk.RIGHT, padx=(0, 0))
        self.llm_concurrency_var = tk.StringVar(value="3")
        self.llm_concurrency_spin = ttk.Spinbox(rev_row, from_=1, to=16, textvariable=self.llm_concurrency_var, width=4)
        self.llm_concurrency_spin.pack(side=tk.RIGHT, padx=(6, 4))

        llm_caption = ttk.Label(
            llm_tab,
            text="Only required for Gemini 4 Neon or Hybrid modes. Keys are never stored in checkpoints or logs.",
            style="Caption.TLabel",
            wraplength=330,
        )
        llm_caption.grid(row=5, column=0, columnspan=3, sticky="w", pady=(5, 0))
        llm_tab.bind("<Configure>", lambda e: llm_caption.configure(wraplength=max(200, min(330, e.width - 16))), add="+")
        llm_tab.columnconfigure(1, weight=1)

        # --- Transport & Progress Dock ---
        dock = ttk.Frame(body, style="Dock.TFrame", padding=(10, 8))
        dock.pack(fill=tk.X, pady=(0, 8))

        act_left = ttk.Frame(dock, style="CardInner.TFrame")
        act_left.pack(side=tk.LEFT, padx=(0, 12))
        self.start_btn = ttk.Button(act_left, text="Start Transcription", style="Primary.TButton", command=self._start)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.cancel_btn = ttk.Button(act_left, text="Stop / Cancel", style="Danger.TButton", command=self._cancel, state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT)

        self.open_out_btn = ttk.Button(dock, text="Open Output Folder", command=self._open_output_dir)
        self.open_out_btn.pack(side=tk.RIGHT, padx=(12, 0))

        prog_center = ttk.Frame(dock, style="CardInner.TFrame")
        prog_center.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.status_var = tk.StringVar(value="Ready.")
        self.eta_var = tk.StringVar(value="")
        self.overall_pct_var = tk.StringVar(value="0%")
        self.file_pct_var = tk.StringVar(value="0%")

        status_line = ttk.Frame(prog_center, style="CardInner.TFrame")
        status_line.pack(fill=tk.X, pady=(0, 3))
        ttk.Label(status_line, textvariable=self.status_var, style="Status.TLabel").pack(side=tk.LEFT)
        ttk.Label(status_line, textvariable=self.eta_var, style="Eta.TLabel").pack(side=tk.RIGHT)

        ov_row = ttk.Frame(prog_center, style="CardInner.TFrame")
        ov_row.pack(fill=tk.X, pady=(0, 2))
        ttk.Label(ov_row, text="Overall", style="PbLabel.TLabel", width=8).pack(side=tk.LEFT)
        self.overall_pb = ttk.Progressbar(ov_row, orient=tk.HORIZONTAL, mode="determinate", maximum=100.0, style="Overall.Horizontal.TProgressbar")
        self.overall_pb.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 6))
        ttk.Label(ov_row, textvariable=self.overall_pct_var, style="PbLabel.TLabel", width=4, anchor="e").pack(side=tk.RIGHT)

        fl_row = ttk.Frame(prog_center, style="CardInner.TFrame")
        fl_row.pack(fill=tk.X)
        ttk.Label(fl_row, text="File", style="PbLabel.TLabel", width=8).pack(side=tk.LEFT)
        self.file_pb = ttk.Progressbar(fl_row, orient=tk.HORIZONTAL, mode="determinate", maximum=100.0, style="File.Horizontal.TProgressbar")
        self.file_pb.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 6))
        ttk.Label(fl_row, textvariable=self.file_pct_var, style="PbLabel.TLabel", width=4, anchor="e").pack(side=tk.RIGHT)

        # --- Output Console Notebook (Preview / Log / LLM Revisions) ---
        self.notebook = ttk.Notebook(body)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        preview_tab = ttk.Frame(self.notebook, style="CardInner.TFrame", padding=4)
        log_tab = ttk.Frame(self.notebook, style="CardInner.TFrame", padding=4)
        revisions_tab = ttk.Frame(self.notebook, style="CardInner.TFrame", padding=4)
        self.notebook.add(preview_tab, text="Live Transcript Preview")
        self.notebook.add(log_tab, text="Execution Log")
        self.notebook.add(revisions_tab, text="LLM Revisions (0)")

        prev_wrap, self.preview_box, _ = _make_scrolled_text(
            preview_tab,
            width=40,
            height=6,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Tahoma", 9),
            padx=8,
            pady=6,
        )
        prev_wrap.pack(fill=tk.BOTH, expand=True)
        self._bordered_containers.append(prev_wrap)
        self._text_widgets.append(self.preview_box)

        log_wrap, self.log_box, _ = _make_scrolled_text(
            log_tab,
            width=40,
            height=6,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Consolas", 9),
            padx=8,
            pady=6,
        )
        log_wrap.pack(fill=tk.BOTH, expand=True)
        self._bordered_containers.append(log_wrap)
        self._text_widgets.append(self.log_box)

        rev_wrap, self.revisions_box, _ = _make_scrolled_text(
            revisions_tab,
            width=40,
            height=6,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Tahoma", 9),
            padx=8,
            pady=6,
        )
        rev_wrap.pack(fill=tk.BOTH, expand=True)
        self._bordered_containers.append(rev_wrap)
        self._text_widgets.append(self.revisions_box)

    # ---- Selection helpers ----
    def _toggle_api_key_visibility(self) -> None:
        self._api_key_visible = not self._api_key_visible
        self.api_key_entry.configure(show="" if self._api_key_visible else "*")
        self.api_key_toggle_btn.configure(text="Hide" if self._api_key_visible else "Show")

    def _selected_engine_mode(self) -> str:
        disp = self.engine_display_var.get()
        for label, code in ENGINE_MODES:
            if label == disp:
                return code
        return "tinyasr"

    def _selected_language_code(self) -> Optional[str]:
        disp = self.lang_display_var.get()
        for label, code in LANGUAGES:
            if label == disp:
                return None if code == "auto" else code
        return "fa"

    def _sync_tinyasr_model_for_lang(self) -> None:
        """Auto-switch TinyASR 'fa' <-> 'en-fa' when Spoken Language switches between Persian and English/auto."""
        lang = self._selected_language_code()
        cur = self.tinyasr_model_var.get().strip().lower()
        if cur == "fa" and (lang is None or lang == "en"):
            rec = default_tinyasr_model_for_language(lang)
            if rec != cur:
                self.tinyasr_model_var.set(rec)
        elif cur == "en-fa" and lang == "fa":
            rec = default_tinyasr_model_for_language(lang)
            if rec == "fa":
                self.tinyasr_model_var.set("fa")

    def _sync_vad_state(self) -> None:
        eng = self._selected_engine_mode()
        use_whisper = eng in ("hybrid", "local")
        state = tk.NORMAL if (use_whisper and self.vad_var.get()) else tk.DISABLED
        self.vad_threshold_spin.config(state=state)

    def _sync_api_key_indicators(self) -> None:
        eng = self._selected_engine_mode()
        prov = self.llm_provider_var.get().strip().lower()
        uses_llm = eng in ("gemini", "hybrid")
        if uses_llm:
            present, env_name = has_api_key_in_env(prov)
            entered = bool(self.api_key_var.get().strip())
            if present:
                self.api_key_status_lbl.configure(text=f"Env: {env_name}", style="StatusOk.TLabel")
            elif entered:
                self.api_key_status_lbl.configure(text="Key entered", style="StatusOk.TLabel")
            else:
                self.api_key_status_lbl.configure(text="Key needed", style="StatusWarn.TLabel")
        elif eng == "tinyasr":
            self.api_key_status_lbl.configure(text="Offline (no key)", style="StatusMuted.TLabel")
        else:
            self.api_key_status_lbl.configure(text="Offline", style="StatusMuted.TLabel")
        self._sync_engine_badge()

    def _sync_engine_badge(self) -> None:
        eng = self._selected_engine_mode()
        prov = self.llm_provider_var.get().strip().lower()
        if eng == "tinyasr":
            self.engine_badge_lbl.configure(text="Offline · Zero API Key", style="BadgeOk.TLabel")
            self.llm_shortcut_btn.pack_forget()
        elif eng == "local":
            self.engine_badge_lbl.configure(text="Offline · Local Whisper", style="BadgeAccent.TLabel")
            self.llm_shortcut_btn.pack_forget()
        else:
            present, env_name = has_api_key_in_env(prov)
            has_key = present or bool(self.api_key_var.get().strip())
            if has_key:
                lbl = f"API Key Ready ({env_name})" if present else "API Key Entered"
                self.engine_badge_lbl.configure(text=lbl, style="BadgeOk.TLabel")
            else:
                self.engine_badge_lbl.configure(text="API Key Required", style="BadgeWarn.TLabel")
            if not self.llm_shortcut_btn.winfo_manager():
                self.llm_shortcut_btn.pack(side=tk.RIGHT)

    def _sync_engine_state(self) -> None:
        eng = self._selected_engine_mode()
        uses_llm = eng in ("gemini", "hybrid")
        uses_whisper = eng in ("hybrid", "local")
        uses_tinyasr = eng == "tinyasr"
        prov = self.llm_provider_var.get().strip().lower()

        llm_state = "readonly" if uses_llm else tk.DISABLED
        llm_edit_state = tk.NORMAL if uses_llm else tk.DISABLED
        self.llm_provider_cb.config(state=llm_state)
        self.llm_model_cb.config(state=llm_edit_state)
        self.thinking_cb.config(state="readonly" if (uses_llm and prov == "gemini") else tk.DISABLED)
        self.api_key_entry.config(state=llm_edit_state)
        self.api_key_toggle_btn.config(state=llm_edit_state)
        self.base_url_entry.config(state=tk.NORMAL if (uses_llm and prov == "openai-compat") else tk.DISABLED)
        self.llm_review_cb.config(state=tk.NORMAL if uses_llm else tk.DISABLED)
        self.llm_concurrency_spin.config(state=llm_edit_state)

        whisper_state = tk.NORMAL if uses_whisper else tk.DISABLED
        self.whisper_model_cb.config(state=whisper_state)
        self.beam_spin.config(state=whisper_state)
        self.threads_spin.config(state=tk.NORMAL if (uses_whisper or uses_tinyasr) else tk.DISABLED)
        self.vad_cb.config(state=whisper_state)
        self._sync_vad_state()

        tinyasr_state = tk.NORMAL if uses_tinyasr else tk.DISABLED
        self.tinyasr_model_cb.config(state=tinyasr_state)
        self.tinyasr_beam_spin.config(state=tinyasr_state)
        self.tinyasr_para_cb.config(state=tinyasr_state)
        self.tinyasr_lid_cb.config(state=tinyasr_state)

        self._sync_api_key_indicators()

    # ---- File management ----
    def _refresh_file_list(self) -> None:
        self.files_listbox.delete(0, tk.END)
        for p in self._selected_files:
            try:
                mb = p.stat().st_size / (1024 * 1024)
                label = f"  {p.name}   ({mb:.1f} MB)   —   {p.parent}"
            except OSError:
                label = f"  {p}"
            self.files_listbox.insert(tk.END, label)
        n = len(self._selected_files)
        self.file_count_lbl.config(text=f"{n} file" if n == 1 else f"{n} files")
        if n == 0:
            self.empty_queue_lbl.place(relx=0.5, rely=0.5, anchor="center")
        else:
            self.empty_queue_lbl.place_forget()

    def _add_files(self) -> None:
        exts = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        chosen = filedialog.askopenfilenames(
            title="Select Audio or Video Files",
            filetypes=[("Media Files", exts), ("All Files", "*.*")],
        )
        if not chosen:
            return
        existing = {str(p.resolve()).lower() for p in self._selected_files}
        for c in chosen:
            p = Path(c).resolve()
            if str(p).lower() not in existing:
                self._selected_files.append(p)
                existing.add(str(p).lower())
        self._refresh_file_list()

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select Folder Containing Audio/Video Files")
        if not folder:
            return
        try:
            discovered = discover_media_files([Path(folder)], recursive=self.recursive_var.get())
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            return
        if not discovered:
            messagebox.showinfo("No Media Found", "No supported audio or video files were found in this folder.")
            return
        existing = {str(p.resolve()).lower() for p in self._selected_files}
        added = 0
        for p in discovered:
            if str(p).lower() not in existing:
                self._selected_files.append(p)
                existing.add(str(p).lower())
                added += 1
        self._refresh_file_list()
        self._append_log(f"Added {added} file(s) from folder: {folder}")

    def _remove_selected(self) -> None:
        sel = list(self.files_listbox.curselection())
        for idx in reversed(sel):
            del self._selected_files[idx]
        self._refresh_file_list()

    def _clear_files(self) -> None:
        self._selected_files.clear()
        self._refresh_file_list()

    def _choose_output_dir(self) -> None:
        folder = filedialog.askdirectory(title="Select Word Output Folder")
        if folder:
            self.output_dir_var.set(folder)

    def _open_output_dir(self) -> None:
        raw_dir = self.output_dir_var.get().strip()
        if raw_dir:
            target = Path(raw_dir)
        elif self._last_output_dir is not None:
            target = self._last_output_dir
        else:
            messagebox.showwarning("Output Folder", "Please specify an output folder first.")
            return
        try:
            target.mkdir(parents=True, exist_ok=True)
            os.startfile(str(target))  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("Error", f"Could not open output folder: {exc}")

    # ---- Text helpers ----
    def _append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_box.config(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"[{ts}] ", "log_ts")
        tag = "log_err" if msg.startswith("ERROR:") else None
        if tag:
            self.log_box.insert(tk.END, f"{msg}\n", tag)
        else:
            self.log_box.insert(tk.END, f"{msg}\n")
        self.log_box.see(tk.END)
        self.log_box.config(state=tk.DISABLED)

    def _append_preview(self, text: str, tag: Optional[str] = None) -> None:
        self.preview_box.config(state=tk.NORMAL)
        if tag:
            self.preview_box.insert(tk.END, text + "\n", tag)
        else:
            self.preview_box.insert(tk.END, text + "\n")
        self.preview_box.see(tk.END)
        self.preview_box.config(state=tk.DISABLED)

    def _append_preview_segment(self, ts: str, text: str) -> None:
        self.preview_box.config(state=tk.NORMAL)
        if _RTL_CHAR_RE.search(text):
            self.preview_box.insert(tk.END, _format_bidi_line(text), "rtl_line")
            self.preview_box.insert(tk.END, f"  [{ts}]\n", ("rtl_line", "ts_tag"))
        else:
            self.preview_box.insert(tk.END, f"[{ts}] ", "ts_tag")
            self.preview_box.insert(tk.END, f"{text}\n")
        self.preview_box.see(tk.END)
        self.preview_box.config(state=tk.DISABLED)

    def _append_revision(self, rev: dict) -> None:
        self._revision_count += 1
        self.notebook.tab(2, text=f"LLM Revisions ({self._revision_count})")
        sec = int(round(float(rev.get("start", 0.0))))
        m, s = divmod(sec, 60)
        h, m = divmod(m, 60)
        ts = f"{h:02d}:{m:02d}:{s:02d}"
        fname = rev.get("file_name", "")
        orig = str(rev.get("original", ""))
        corr = str(rev.get("corrected", ""))
        reason = str(rev.get("reason", ""))
        self.revisions_box.config(state=tk.NORMAL)
        self.revisions_box.insert(tk.END, f"[{fname} @ {ts}]\n", "rev_hdr")
        if _RTL_CHAR_RE.search(orig):
            self.revisions_box.insert(tk.END, "  - Original:\n", "rev_lbl")
            self.revisions_box.insert(tk.END, f"{_format_bidi_line(orig)}\n", ("rev_old", "rtl_line"))
        else:
            self.revisions_box.insert(tk.END, "  - Original: ", "rev_lbl")
            self.revisions_box.insert(tk.END, f"{orig}\n", "rev_old")
        if _RTL_CHAR_RE.search(corr):
            self.revisions_box.insert(tk.END, "  + Corrected:\n", "rev_lbl")
            self.revisions_box.insert(tk.END, f"{_format_bidi_line(corr)}\n", ("rev_new", "rtl_line"))
        else:
            self.revisions_box.insert(tk.END, "  + Corrected: ", "rev_lbl")
            self.revisions_box.insert(tk.END, f"{corr}\n", "rev_new")
        if reason:
            if _RTL_CHAR_RE.search(reason):
                self.revisions_box.insert(tk.END, "  Reason:\n", "rev_lbl")
                self.revisions_box.insert(tk.END, f"{_format_bidi_line(reason)}\n", ("rev_reason", "rtl_line"))
            else:
                self.revisions_box.insert(tk.END, "  Reason: ", "rev_lbl")
                self.revisions_box.insert(tk.END, f"{reason}\n", "rev_reason")
        self.revisions_box.insert(tk.END, "\n")
        self.revisions_box.see(tk.END)
        self.revisions_box.config(state=tk.DISABLED)

    # ---- Execution ----
    def _set_running(self, running: bool) -> None:
        self._is_running = bool(running)
        self.start_btn.config(state=tk.DISABLED if running else tk.NORMAL)
        self.cancel_btn.config(state=tk.NORMAL if running else tk.DISABLED)
        if self._is_running:
            self._start_logo_animation()
        else:
            self._stop_logo_animation()

    def _start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        if not self._selected_files:
            messagebox.showwarning("No Input Selected", "Please select at least one media file or folder.")
            return

        out_dir_str = self.output_dir_var.get().strip()
        if not out_dir_str:
            messagebox.showwarning("Output Folder", "Please specify an output folder.")
            return

        try:
            chunk_sec = float(self.chunk_sec_var.get())
            beam = int(self.beam_var.get())
            tinyasr_beam = int(self.tinyasr_beam_var.get())
            threads = int(self.threads_var.get())
            vad_thr = float(self.vad_threshold_var.get())
            concurrency = int(self.llm_concurrency_var.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Chunk, Beam, Threads, VAD Threshold, and Workers must be valid numbers.")
            return

        if not math.isfinite(chunk_sec) or chunk_sec < 1.0:
            messagebox.showerror("Invalid Input", "Chunk duration must be a finite number >= 1 second (recommended: 300).")
            return
        if beam < 1 or beam > 10:
            messagebox.showerror("Invalid Input", "Beam size must be between 1 and 10.")
            return
        if tinyasr_beam < 1 or tinyasr_beam > 10:
            messagebox.showerror("Invalid Input", "TinyASR beam size must be between 1 and 10.")
            return
        if threads < 1 or threads > 128:
            messagebox.showerror("Invalid Input", "Threads must be between 1 and 128.")
            return
        if not math.isfinite(vad_thr) or vad_thr < 0.0 or vad_thr > 1.0:
            messagebox.showerror("Invalid Input", "VAD threshold must be a finite number between 0.0 and 1.0 (recommended: 0.15).")
            return
        if concurrency < 1 or concurrency > 16:
            messagebox.showerror("Invalid Input", "Workers must be between 1 and 16.")
            return

        raw_combined = self.combined_name_var.get().strip()
        if raw_combined and re.search(r'[<>:"/\\|?*\x00-\x1f]', raw_combined):
            messagebox.showerror(
                "Invalid Filename",
                f"Combined filename must not contain invalid characters (< > : \" / \\ | ? *):\n{raw_combined}",
            )
            return
        combined_name = _safe_combined_filename(raw_combined or "combined_transcript.docx")

        engine_mode = self._selected_engine_mode()
        lang_code = self._selected_language_code()
        tinyasr_model_name = self.tinyasr_model_var.get().strip() or default_tinyasr_model_for_language(lang_code)
        if engine_mode == "tinyasr":
            st = tinyasr_bundle_status(tinyasr_model_name)
            if not st["binary_present"]:
                messagebox.showerror(
                    "TinyASR Binary Missing",
                    f"TinyASR native executable was not found at:\n{st['binary_path']}\n\n"
                    "Rebuild it with native\\build.ps1 or switch Engine Mode to 'Local Whisper Only (Offline)'.",
                )
                return
            if not st["model_present"] or not st["vad_present"]:
                missing = []
                if not st["model_present"]:
                    missing.append(st["model_path"])
                if not st["vad_present"]:
                    missing.append(st["vad_path"])
                messagebox.showerror(
                    "TinyASR Model Missing",
                    "Missing required local TinyASR asset(s):\n"
                    + "\n".join(missing)
                    + "\n\nDownload them from HuggingFace 'TelegramMessenger/TinyASR' into models\\tinyasr\\.",
                )
                return
            known_langs = known_tinyasr_model_langs(tinyasr_model_name)
            if known_langs is not None and lang_code is not None:
                if _match_model_lang(lang_code, list(known_langs)) is None:
                    messagebox.showerror(
                        "Unsupported Language for TinyASR Model",
                        f"TinyASR model '{tinyasr_model_name}' supports languages: {', '.join(known_langs)}.\n\n"
                        f"Selected Spoken Language '{lang_code}' is not available in this model. "
                        "Select a supported language, choose a matching TinyASR .tzf model, "
                        "or switch Engine Mode to 'Local Whisper Only (Offline)'.",
                    )
                    return
        llm_cfg: Optional[LLMConfig] = None
        if engine_mode in ("gemini", "hybrid"):
            prov = self.llm_provider_var.get().strip().lower()
            explicit_key = self.api_key_var.get().strip() or None
            if not resolve_api_key(prov, explicit_key):
                env_name = "GEMINI_API_KEY / GOOGLE_API_KEY" if prov == "gemini" else "LLM_API_KEY / OPENAI_API_KEY"
                messagebox.showerror(
                    "API Key Required",
                    f"No API key found for provider '{prov}'.\n\n"
                    f"Please enter your API key in the 'API Key' field, set the {env_name} environment variable, "
                    "or switch Engine Mode to 'TinyASR (Offline, Fast - No API Key)' or 'Local Whisper Only (Offline)'.",
                )
                return
            llm_cfg = LLMConfig(
                provider=prov,
                model=self.llm_model_var.get().strip() or DEFAULT_LLM_MODEL,
                thinking_level=self.thinking_level_var.get().strip().lower() or DEFAULT_THINKING_LEVEL,
                api_key=explicit_key,
                base_url=self.base_url_var.get().strip() or None,
                review_enabled=self.llm_review_var.get(),
                concurrency=concurrency,
            )
            try:
                llm_cfg.validate(require_api_key=True)
            except Exception as exc:
                messagebox.showerror("Invalid LLM Configuration", str(exc))
                return

        output_dir = Path(out_dir_str)
        self._last_output_dir = output_dir
        self._printed_preview_file = None
        self._revision_count = 0
        self.notebook.tab(2, text="LLM Revisions (0)")
        prompt = self.prompt_text.get("1.0", tk.END).strip() or None

        if (
            engine_mode in ("hybrid", "local")
            and prompt
            and lang_code
            and is_rtl_language(lang_code)
            and _LATIN_CHAR_RE.search(prompt)
            and not _RTL_CHAR_RE.search(prompt)
        ):
            proceed = messagebox.askyesno(
                "Prompt Hint Warning",
                "Your glossary/hint contains only Latin characters while the selected language is Persian/RTL.\n"
                "With local Whisper large-v3-turbo, a Latin-only prompt can occasionally skip speech segments.\n"
                "Consider prepending a short Persian phrase or leaving it empty.\n\n"
                "Continue with this hint?",
            )
            if not proceed:
                return

        title = self.title_var.get().strip() or None

        config = PipelineConfig(
            inputs=list(self._selected_files),
            output_dir=output_dir,
            output_mode=self.output_mode_var.get(),
            combined_filename=combined_name,
            recursive=self.recursive_var.get(),
            engine_mode=engine_mode,
            llm_config=llm_cfg,
            tinyasr_model=tinyasr_model_name,
            tinyasr_beam=tinyasr_beam,
            tinyasr_use_para=self.tinyasr_para_var.get(),
            tinyasr_use_lid=self.tinyasr_lid_var.get(),
            model_name=self.model_var.get().strip() or DEFAULT_MODEL,
            cpu_threads=threads,
            beam_size=beam,
            language=lang_code,
            initial_prompt=prompt,
            vad_filter=self.vad_var.get(),
            vad_threshold=vad_thr,
            chunk_seconds=chunk_sec,
            resume=self.resume_var.get(),
            docx_options=DocxOptions(
                title=title,
                layout=self.layout_var.get(),
                font_persian=self.font_fa_var.get().strip() or "B Nazanin",
                font_latin=self.font_en_var.get().strip() or "Segoe UI",
            ),
        )

        self.overall_pb["value"] = 0
        self.file_pb["value"] = 0
        self.overall_pct_var.set("0%")
        self.file_pct_var.set("0%")
        self.eta_var.set("")
        for box in (self.preview_box, self.revisions_box):
            box.config(state=tk.NORMAL)
            box.delete("1.0", tk.END)
            box.config(state=tk.DISABLED)

        self._cancel_event = threading.Event()
        self._set_running(True)
        try:
            self.status_var.set("Starting transcription...")
            review_note = ""
            if llm_cfg is not None and llm_cfg.review_enabled and llm_cfg.effective_review_model != llm_cfg.model:
                review_note = f", review_model={llm_cfg.effective_review_model}"
            self._append_log(f"Starting transcription (mode={engine_mode}{review_note}, {native_status_summary()})...")

            explicit_secret = llm_cfg.api_key if llm_cfg is not None else None

            def _bg() -> None:
                try:
                    res = run_pipeline(
                        config,
                        cancel_event=self._cancel_event,
                        on_progress=lambda ev: self._ui_queue.put(ev),
                    )
                    self._ui_queue.put(("__done__", res))
                except Exception as exc:
                    self._ui_queue.put(("__error__", redact_secret(str(exc), explicit_secret)))

            self._worker = threading.Thread(target=_bg, daemon=True)
            self._worker.start()
        except Exception as exc:
            self._worker = None
            self._cancel_event = None
            self._set_running(False)
            self.status_var.set("An error occurred.")
            messagebox.showerror("Error", f"Could not start transcription: {exc}")

    def _cancel(self) -> None:
        if self._cancel_event:
            self._cancel_event.set()
            self.status_var.set("Cancelling safely (saving latest checkpoint)...")
            self.eta_var.set("")
            self.cancel_btn.config(state=tk.DISABLED)
            terminate_processes_for_event(self._cancel_event)

    def _cancel_poll_job(self) -> None:
        job = getattr(self, "_poll_job", None)
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass
            self._poll_job = None

    def _poll_queue(self) -> None:
        self._cancel_poll_job()
        processed = 0
        try:
            while processed < 50:
                item = self._ui_queue.get_nowait()
                processed += 1
                if isinstance(item, ProgressEvent):
                    if item.stage not in ("loading_model", "revision"):
                        if math.isfinite(item.overall_progress):
                            ov = max(0.0, min(100.0, item.overall_progress * 100.0))
                            self.overall_pb["value"] = ov
                            self.overall_pct_var.set(f"{int(round(ov))}%")
                        if math.isfinite(item.file_progress):
                            fl = max(0.0, min(100.0, item.file_progress * 100.0))
                            self.file_pb["value"] = fl
                            self.file_pct_var.set(f"{int(round(fl))}%")
                    is_cancelled = bool(self._cancel_event and self._cancel_event.is_set())
                    if item.stage in ("cancelled", "done") or is_cancelled:
                        self.eta_var.set("")
                    elif item.eta_seconds is not None:
                        self.eta_var.set(f"Estimated time remaining: {_format_eta(item.eta_seconds)}")
                    if item.stage == "segment" and item.segment_text:
                        if item.file_name and item.file_name != getattr(self, "_printed_preview_file", None):
                            self._append_preview(f"=== {item.file_name} ===", tag="file_hdr")
                            self._printed_preview_file = item.file_name
                        sec = int(round(item.segment_start or 0))
                        m, s = divmod(sec, 60)
                        h, m = divmod(m, 60)
                        ts = f"{h:02d}:{m:02d}:{s:02d}"
                        self._append_preview_segment(ts, item.segment_text)
                    elif item.stage == "revision" and item.revision:
                        self._append_revision(item.revision)
                    elif item.message:
                        clean_msg = _english_ui_message(item.message)
                        self.status_var.set(clean_msg)
                        self._append_log(clean_msg)
                elif isinstance(item, tuple) and item[0] == "__done__":
                    res = item[1]
                    self._set_running(False)
                    self._printed_preview_file = None
                    self.eta_var.set("")
                    if res.cancelled:
                        self.status_var.set("Cancelled.")
                        messagebox.showinfo("Cancelled", "Operation cancelled. Completed progress has been saved to checkpoints.")
                    else:
                        self.status_var.set("Completed.")
                        msg = f"Completed! Created {len(res.written_docx_files)} Word document(s)."
                        if res.review_stats is not None:
                            msg += (
                                f"\nLLM review checked {res.review_stats.reviewed_sentences}/"
                                f"{res.review_stats.total_sentences} sentence(s) and refined "
                                f"{res.review_stats.changed_sentences}."
                            )
                        if res.failed_files:
                            msg += f"\n({len(res.failed_files)} file(s) failed - see Execution Log for details.)"
                        messagebox.showinfo("Complete", msg)
                elif isinstance(item, tuple) and item[0] == "__error__":
                    self._set_running(False)
                    self._printed_preview_file = None
                    self.eta_var.set("")
                    self.status_var.set("An error occurred.")
                    clean_err = _english_ui_message(item[1])
                    self._append_log(f"ERROR: {clean_err}")
                    messagebox.showerror("Error", clean_err)
        except queue.Empty:
            pass

        # Periodically check live OS theme switches in 'system' mode without extra timers.
        # On non-Windows platforms macOS 'defaults' spawns a subprocess, so poll less frequently.
        poll_interval = 20 if sys.platform == "win32" else 100
        self._theme_poll_counter += 1
        if self._theme_poll_counter >= poll_interval:
            self._theme_poll_counter = 0
            if self._theme_mode == "system":
                self._check_system_theme_change()

        if self.winfo_exists():
            self._poll_job = self.after(120, self._poll_queue)

    def destroy(self) -> None:
        self._cancel_poll_job()
        self._cancel_anim_job()
        if self._api_key_trace_id is not None:
            try:
                self.api_key_var.trace_remove("write", self._api_key_trace_id)
            except Exception:
                pass
            self._api_key_trace_id = None
        handles = self._win_hicons
        self._win_hicons = (0, 0)
        super().destroy()
        destroy_windows_icons(handles)

    def _on_close(self) -> None:
        if self._worker and self._worker.is_alive():
            if not messagebox.askyesno("Exit", "Transcription is still running. Stop and exit?"):
                return
            if self._cancel_event:
                self._cancel_event.set()
                terminate_processes_for_event(self._cancel_event)
            self._worker.join(timeout=2.0)
        self.destroy()


def main() -> None:
    _ensure_std_streams()
    set_windows_app_user_model_id()
    app = TranscriberApp()
    app.mainloop()


if __name__ == "__main__":
    main()
