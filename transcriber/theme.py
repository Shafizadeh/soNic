"""Theme system for soNic: OS theme detection, persistence, Light/Dark palettes, and ttk styling."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
from typing import Dict, Optional

VALID_THEME_MODES = ("system", "light", "dark")
DEFAULT_THEME_MODE = "system"

# Brand accent colors (derived untouched from finalized soNic logo)
BRAND_ORANGE = "#FF9500"
BRAND_PINK = "#FF005C"
BRAND_PURPLE = "#9A14C7"
BRAND_BLUE = "#2842FF"
BRAND_BLUE_DEEP = "#1429E0"


@dataclass(frozen=True)
class ThemePalette:
    name: str                    # "light" | "dark"
    is_dark: bool
    bg: str                      # Window canvas background
    surface: str                 # Elevated card surface
    surface_alt: str             # Secondary panel / header strip / pill track
    surface_hover: str           # Subtle hover background
    input_bg: str                # Text/Entry/Listbox input background
    input_disabled_bg: str       # Disabled input background
    border: str                  # Hairline card/control border
    border_strong: str           # Active/focused or stronger divider
    fg: str                      # Primary readable text
    fg_secondary: str            # Secondary labels
    fg_muted: str                # Captions / hints / status strip
    fg_disabled: str             # Disabled text
    accent: str                  # Primary interactive brand blue
    accent_hover: str            # Hover state for primary button
    accent_pressed: str          # Active/pressed state for primary button
    accent_fg: str               # Text on primary accent button
    accent_soft: str             # Tonal chip / active tab / active toggle fill
    accent_soft_fg: str          # Text on tonal accent fill
    danger: str                  # Cancel / destructive button fg or fill
    danger_bg: str               # Tonal danger fill
    danger_hover: str            # Danger hover fill
    danger_fg: str               # Text on danger fill
    success: str                 # Positive status / offline-ready indicator
    success_soft: str            # Tonal success badge fill
    warning: str                 # Warning indicator
    warning_soft: str            # Tonal warning badge fill
    select_bg: str               # Listbox/Text selection background
    select_fg: str               # Listbox/Text selection foreground
    trough: str                  # Progressbar / scrollbar trough
    scrollbar_thumb: str         # Scrollbar slider
    scrollbar_hover: str         # Scrollbar slider hover
    diff_old: str                # LLM revision removed/original text
    diff_new: str                # LLM revision corrected text
    log_fg: str                  # Console log default text
    log_err_fg: str              # Console log error line
    log_ts_fg: str               # Console log timestamp
    logo_plate_bg: Optional[str] # None = transparent on header surface; hex = crisp plate behind wordmark
    logo_plate_border: Optional[str]
    chip_bg: str                 # Neutral hardware status chip bg
    chip_fg: str                 # Neutral hardware status chip text


LIGHT_PALETTE = ThemePalette(
    name="light",
    is_dark=False,
    bg="#F1F5F9",
    surface="#FFFFFF",
    surface_alt="#F8FAFC",
    surface_hover="#E2E8F0",
    input_bg="#FFFFFF",
    input_disabled_bg="#F1F5F9",
    border="#E2E8F0",
    border_strong="#CBD5E1",
    fg="#0F172A",
    fg_secondary="#334155",
    fg_muted="#64748B",
    fg_disabled="#64748B",
    accent="#223BF5",
    accent_hover="#182EE0",
    accent_pressed="#1429E0",
    accent_fg="#FFFFFF",
    accent_soft="#EEF2FF",
    accent_soft_fg="#1B32F5",
    danger="#DC2626",
    danger_bg="#FEF2F2",
    danger_hover="#FEE2E2",
    danger_fg="#B91C1C",
    success="#047857",
    success_soft="#ECFDF5",
    warning="#B45309",
    warning_soft="#FFFBEB",
    select_bg="#DBEAFE",
    select_fg="#0F172A",
    trough="#E2E8F0",
    scrollbar_thumb="#CBD5E1",
    scrollbar_hover="#94A3B8",
    diff_old="#B91C1C",
    diff_new="#047857",
    log_fg="#1E293B",
    log_err_fg="#B91C1C",
    log_ts_fg="#64748B",
    logo_plate_bg=None,
    logo_plate_border=None,
    chip_bg="#F1F5F9",
    chip_fg="#475569",
)

DARK_PALETTE = ThemePalette(
    name="dark",
    is_dark=True,
    bg="#0B1120",
    surface="#0F172A",
    surface_alt="#1E293B",
    surface_hover="#283548",
    input_bg="#111827",
    input_disabled_bg="#0B1120",
    border="#1E293B",
    border_strong="#334155",
    fg="#F1F5F9",
    fg_secondary="#CBD5E1",
    fg_muted="#94A3B8",
    fg_disabled="#7D8CA1",
    accent="#3B5BFF",
    accent_hover="#516EFF",
    accent_pressed="#2842FF",
    accent_fg="#FFFFFF",
    accent_soft="#172554",
    accent_soft_fg="#93C5FD",
    danger="#EF4444",
    danger_bg="#3B1219",
    danger_hover="#4C1D24",
    danger_fg="#FCA5A5",
    success="#10B981",
    success_soft="#063B2C",
    warning="#F59E0B",
    warning_soft="#3F2806",
    select_bg="#1E3A8A",
    select_fg="#F8FAFC",
    trough="#1E293B",
    scrollbar_thumb="#334155",
    scrollbar_hover="#475569",
    diff_old="#FCA5A5",
    diff_new="#6EE7B7",
    log_fg="#E2E8F0",
    log_err_fg="#FCA5A5",
    log_ts_fg="#94A3B8",
    # Transparent header background; soNic_wordmark_header_dark.png provides dark-mode contrast
    logo_plate_bg=None,
    logo_plate_border=None,
    chip_bg="#1E293B",
    chip_fg="#CBD5E1",
)

PALETTES: Dict[str, ThemePalette] = {
    "light": LIGHT_PALETTE,
    "dark": DARK_PALETTE,
}


def default_settings_path() -> Path:
    """Return per-user settings file path outside the repository."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "soNic" / "settings.json"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "sonic" / "settings.json"
    return Path.home() / ".config" / "sonic" / "settings.json"


def normalize_theme_mode(mode: Optional[str]) -> str:
    cleaned = (mode or DEFAULT_THEME_MODE).strip().lower()
    return cleaned if cleaned in VALID_THEME_MODES else DEFAULT_THEME_MODE


def detect_system_theme() -> str:
    """Detect OS application color scheme ('light' or 'dark'). Falls back to 'light'."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            ) as key:
                value, _reg_type = winreg.QueryValueEx(key, "AppsUseLightTheme")
                return "dark" if int(value) == 0 else "light"
        except Exception:
            return "light"
    if sys.platform == "darwin":
        try:
            res = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0 and "dark" in res.stdout.lower():
                return "dark"
        except Exception:
            pass
    # Respect GTK/desktop hint if present on Linux/other platforms
    gtk_theme = os.environ.get("GTK_THEME", "").lower()
    if ":dark" in gtk_theme or gtk_theme.endswith("-dark"):
        return "dark"
    return "light"


def resolve_theme_name(mode: Optional[str], system_theme: Optional[str] = None) -> str:
    """Resolve 'system' | 'light' | 'dark' into concrete palette name ('light' | 'dark')."""
    normalized = normalize_theme_mode(mode)
    if normalized == "system":
        sys_name = system_theme if system_theme in PALETTES else detect_system_theme()
        return sys_name
    return normalized


def get_palette(mode: Optional[str], system_theme: Optional[str] = None) -> ThemePalette:
    return PALETTES[resolve_theme_name(mode, system_theme)]


def load_theme_preference(settings_path: Optional[Path] = None) -> str:
    """Load saved theme mode ('system' | 'light' | 'dark'); defaults to 'system'."""
    path = settings_path or default_settings_path()
    try:
        if not path.is_file():
            return DEFAULT_THEME_MODE
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return normalize_theme_mode(data.get("theme_mode"))
    except Exception:
        pass
    return DEFAULT_THEME_MODE


def save_theme_preference(mode: str, settings_path: Optional[Path] = None) -> None:
    """Persist user theme mode cleanly, merging into existing settings JSON if present."""
    normalized = normalize_theme_mode(mode)
    path = settings_path or default_settings_path()
    try:
        existing: dict = {}
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}
        existing["theme_mode"] = normalized
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        pass


APP_USER_MODEL_ID = "soNic.VoiceScreenTranscriber"


def set_windows_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> bool:
    """Assign an explicit Windows AppUserModelID so the taskbar groups under soNic instead of pythonw.exe."""
    if sys.platform != "win32":
        return False
    try:
        shell32 = ctypes.windll.shell32
        fn = shell32.SetCurrentProcessExplicitAppUserModelID
        fn.argtypes = [ctypes.c_wchar_p]
        fn.restype = ctypes.c_long
        hr = fn(str(app_id))
        return int(hr) >= 0
    except Exception:
        return False


def destroy_windows_icons(handles: tuple[int, ...]) -> None:
    """Release HICON handles created via LoadImageW."""
    if sys.platform != "win32":
        return
    try:
        destroy = ctypes.windll.user32.DestroyIcon
        destroy.argtypes = [ctypes.c_void_p]
        destroy.restype = ctypes.c_int
        for h in handles:
            if h:
                destroy(ctypes.c_void_p(int(h)))
    except Exception:
        pass


def apply_windows_window_icon(window: tk.Misc, ico_path: Path) -> tuple[int, int]:
    """Attach a multi-resolution .ico directly via WM_SETICON on the outer Win32 frame HWND.

    Tk's iconbitmap only updates the window class icon and leaves WM_SETICON unset, which can
    cause Windows 10/11's taskbar to fall back to the Python executable icon.
    Returns (hicon_big, hicon_small) owned by the caller for cleanup on teardown/replace.
    """
    if sys.platform != "win32" or not ico_path.is_file():
        return (0, 0)
    hicon_big = 0
    hicon_small = 0
    try:
        window.update_idletasks()
        user32 = ctypes.windll.user32
        get_parent = user32.GetParent
        get_parent.argtypes = [ctypes.c_void_p]
        get_parent.restype = ctypes.c_void_p
        get_metric = user32.GetSystemMetrics
        get_metric.argtypes = [ctypes.c_int]
        get_metric.restype = ctypes.c_int
        load_image = user32.LoadImageW
        load_image.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        load_image.restype = ctypes.c_void_p
        send_msg = user32.SendMessageW
        send_msg.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
        send_msg.restype = ctypes.c_ssize_t

        wid = window.winfo_id()
        hwnd = get_parent(ctypes.c_void_p(wid)) or wid

        # SM_CXICON=11, SM_CYICON=12, SM_CXSMICON=49, SM_CYSMICON=50; keep >=48 for crisp Win11 taskbar/Alt-Tab
        cx_big = max(48, int(get_metric(11) or 32))
        cy_big = max(48, int(get_metric(12) or 32))
        cx_sm = max(16, int(get_metric(49) or 16))
        cy_sm = max(16, int(get_metric(50) or 16))

        image_icon = 1
        lr_loadfromfile = 0x0010
        wm_seticon = 0x0080
        icon_small = 0
        icon_big = 1

        ico_str = str(ico_path.resolve())
        hicon_big = int(load_image(None, ico_str, image_icon, cx_big, cy_big, lr_loadfromfile) or 0)
        hicon_small = int(load_image(None, ico_str, image_icon, cx_sm, cy_sm, lr_loadfromfile) or 0)
        if hicon_big:
            send_msg(ctypes.c_void_p(hwnd), wm_seticon, icon_big, ctypes.c_void_p(hicon_big))
        if hicon_small:
            send_msg(ctypes.c_void_p(hwnd), wm_seticon, icon_small, ctypes.c_void_p(hicon_small))
        # Also apply directly on client wid if distinct, harmlessly ensuring tools querying either HWND see it
        if hwnd != wid:
            if hicon_big:
                send_msg(ctypes.c_void_p(wid), wm_seticon, icon_big, ctypes.c_void_p(hicon_big))
            if hicon_small:
                send_msg(ctypes.c_void_p(wid), wm_seticon, icon_small, ctypes.c_void_p(hicon_small))
        return (hicon_big, hicon_small)
    except Exception:
        destroy_windows_icons((hicon_big, hicon_small))
        return (0, 0)


def apply_windows_titlebar_theme(window: tk.Misc, dark: bool) -> None:
    """Best-effort native Windows 10/11 DWM immersive dark mode for the window titlebar."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        user32 = ctypes.windll.user32
        dwmapi = ctypes.windll.dwmapi
        get_parent = user32.GetParent
        get_parent.argtypes = [ctypes.c_void_p]
        get_parent.restype = ctypes.c_void_p
        dwm_set_attr = dwmapi.DwmSetWindowAttribute
        dwm_set_attr.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
        dwm_set_attr.restype = ctypes.c_long
        set_pos = user32.SetWindowPos
        set_pos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        set_pos.restype = ctypes.c_int
        redraw = user32.RedrawWindow
        redraw.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        redraw.restype = ctypes.c_int

        wid = window.winfo_id()
        hwnd = get_parent(ctypes.c_void_p(wid)) or wid
        value = ctypes.c_int(1 if dark else 0)
        # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE (Win10 20H1+ / Win11); fallback 19 for older Win10
        res = dwm_set_attr(
            ctypes.c_void_p(hwnd),
            20,
            ctypes.byref(value),
            ctypes.sizeof(value),
        )
        if res != 0:
            dwm_set_attr(
                ctypes.c_void_p(hwnd),
                19,
                ctypes.byref(value),
                ctypes.sizeof(value),
            )
        # Force Windows to repaint the non-client titlebar immediately after toggling
        swp_flags = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020  # NOSIZE|NOMOVE|NOZORDER|NOACTIVATE|FRAMECHANGED
        set_pos(ctypes.c_void_p(hwnd), None, 0, 0, 0, 0, swp_flags)
        rdw_flags = 0x0001 | 0x0100 | 0x0400  # RDW_INVALIDATE|RDW_UPDATENOW|RDW_FRAME
        redraw(ctypes.c_void_p(hwnd), None, None, rdw_flags)
    except Exception:
        pass


def refresh_combobox_popdowns(root: tk.Misc, palette: ThemePalette) -> None:
    """Retheme any already-created ttk.Combobox dropdown Listbox widgets.

    Tk's option_add only applies to newly instantiated widgets, so popdowns opened
    before a Light/Dark switch would otherwise keep stale colors.
    """
    p = palette
    stack: list[tk.Misc] = [root]
    while stack:
        widget = stack.pop()
        if isinstance(widget, ttk.Combobox):
            try:
                popdown = f"{widget}.popdown"
                if not widget.tk.getboolean(widget.tk.call("winfo", "exists", popdown)):
                    # Skip unopened comboboxes so we don't instantiate hidden popdown toplevels early.
                    continue
                lb = f"{popdown}.f.l"
                frame = f"{popdown}.f"
                if widget.tk.getboolean(widget.tk.call("winfo", "exists", lb)):
                    widget.tk.call(
                        lb,
                        "configure",
                        "-background", p.input_bg,
                        "-foreground", p.fg,
                        "-selectbackground", p.accent,
                        "-selectforeground", p.accent_fg,
                        "-borderwidth", 1,
                        "-relief", "flat",
                    )
                if widget.tk.getboolean(widget.tk.call("winfo", "exists", frame)):
                    widget.tk.call(frame, "configure", "-background", p.border_strong)
            except Exception:
                pass
        try:
            stack.extend(widget.winfo_children())
        except Exception:
            pass


def configure_ttk_styles(root: tk.Misc, style: ttk.Style, palette: ThemePalette) -> None:
    """Apply cohesive modern flat 'clam' ttk styles for the given light or dark palette."""
    p = palette
    try:
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:
        pass

    root.option_add("*Font", ("Segoe UI", 9))
    root.option_add("*TCombobox*Listbox.background", p.input_bg)
    root.option_add("*TCombobox*Listbox.foreground", p.fg)
    root.option_add("*TCombobox*Listbox.selectBackground", p.accent)
    root.option_add("*TCombobox*Listbox.selectForeground", p.accent_fg)
    root.option_add("*TCombobox*Listbox.borderWidth", 1)
    root.option_add("*TCombobox*Listbox.relief", "flat")

    # Root & surface frames
    style.configure(".", background=p.bg, foreground=p.fg, font=("Segoe UI", 9), bordercolor=p.border)
    style.configure("App.TFrame", background=p.bg)
    style.configure("Header.TFrame", background=p.surface)
    style.configure("Card.TFrame", background=p.surface, relief="solid", borderwidth=1, bordercolor=p.border)
    style.configure("CardInner.TFrame", background=p.surface)
    style.configure("SubSurface.TFrame", background=p.surface_alt)
    style.configure("Dock.TFrame", background=p.surface, relief="solid", borderwidth=1, bordercolor=p.border)
    style.configure("SegTrack.TFrame", background=p.surface_alt, relief="solid", borderwidth=1, bordercolor=p.border)
    style.configure("StatusBar.TFrame", background=p.surface_alt)
    style.configure("Divider.TFrame", background=p.border)

    # Labels
    style.configure("TLabel", background=p.surface, foreground=p.fg_secondary, font=("Segoe UI", 9))
    style.configure("App.TLabel", background=p.bg, foreground=p.fg_secondary, font=("Segoe UI", 9))
    style.configure("Header.TLabel", background=p.surface, foreground=p.fg, font=("Segoe UI", 10, "bold"))
    style.configure("Tagline.TLabel", background=p.surface, foreground=p.fg_muted, font=("Segoe UI", 8))
    style.configure("CardTitle.TLabel", background=p.surface, foreground=p.fg, font=("Segoe UI", 9, "bold"))
    style.configure("Caption.TLabel", background=p.surface, foreground=p.fg_muted, font=("Segoe UI", 8))
    style.configure("Status.TLabel", background=p.surface, foreground=p.fg, font=("Segoe UI", 9, "bold"))
    style.configure("Eta.TLabel", background=p.surface, foreground=p.fg_muted, font=("Segoe UI", 8))
    style.configure("Footer.TLabel", background=p.surface_alt, foreground=p.fg_muted, font=("Segoe UI", 8))
    style.configure(
        "Chip.TLabel",
        background=p.chip_bg,
        foreground=p.chip_fg,
        font=("Segoe UI", 8),
        padding=(7, 3),
    )
    style.configure(
        "CountBadge.TLabel",
        background=p.accent_soft,
        foreground=p.accent_soft_fg,
        font=("Segoe UI", 8, "bold"),
        padding=(7, 2),
    )
    style.configure(
        "BadgeOk.TLabel",
        background=p.success_soft,
        foreground=p.success,
        font=("Segoe UI", 8, "bold"),
        padding=(7, 2),
    )
    style.configure(
        "BadgeWarn.TLabel",
        background=p.warning_soft,
        foreground=p.warning,
        font=("Segoe UI", 8, "bold"),
        padding=(7, 2),
    )
    style.configure(
        "BadgeAccent.TLabel",
        background=p.accent_soft,
        foreground=p.accent_soft_fg,
        font=("Segoe UI", 8, "bold"),
        padding=(7, 2),
    )
    style.configure("Hint.TLabel", background=p.surface, foreground=p.accent_soft_fg, font=("Segoe UI", 8))
    style.configure("StatusOk.TLabel", background=p.surface, foreground=p.success, font=("Segoe UI", 8, "bold"))
    style.configure("StatusWarn.TLabel", background=p.surface, foreground=p.warning, font=("Segoe UI", 8, "bold"))
    style.configure("StatusMuted.TLabel", background=p.surface, foreground=p.fg_muted, font=("Segoe UI", 8))
    style.configure("FormLabel.TLabel", background=p.surface, foreground=p.fg_secondary, font=("Segoe UI", 8))
    style.configure("PbLabel.TLabel", background=p.surface, foreground=p.fg_muted, font=("Segoe UI", 8))

    # Buttons
    style.configure(
        "TButton",
        background=p.surface_alt,
        foreground=p.fg,
        bordercolor=p.border_strong,
        lightcolor=p.surface_alt,
        darkcolor=p.surface_alt,
        focuscolor=p.accent,
        borderwidth=1,
        relief="flat",
        padding=(8, 4),
        font=("Segoe UI", 8),
        width=0,
    )
    style.map(
        "TButton",
        background=[("disabled", p.input_disabled_bg), ("pressed", p.border_strong), ("active", p.surface_hover)],
        foreground=[("disabled", p.fg_disabled), ("active", p.fg)],
        bordercolor=[("disabled", p.border), ("active", p.border_strong)],
    )

    style.configure(
        "Toolbar.TButton",
        background=p.surface_alt,
        foreground=p.fg,
        bordercolor=p.border_strong,
        lightcolor=p.surface_alt,
        darkcolor=p.surface_alt,
        focuscolor=p.accent,
        borderwidth=1,
        relief="flat",
        padding=(7, 3),
        font=("Segoe UI", 8),
        width=0,
    )
    style.map(
        "Toolbar.TButton",
        background=[("disabled", p.input_disabled_bg), ("pressed", p.border_strong), ("active", p.surface_hover)],
        foreground=[("disabled", p.fg_disabled), ("active", p.fg)],
        bordercolor=[("disabled", p.border), ("active", p.border_strong)],
    )

    style.configure(
        "Primary.TButton",
        background=p.accent,
        foreground=p.accent_fg,
        bordercolor=p.accent,
        lightcolor=p.accent,
        darkcolor=p.accent,
        focuscolor=p.accent_fg,
        borderwidth=0,
        relief="flat",
        padding=(15, 7),
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "Primary.TButton",
        background=[("disabled", p.surface_alt if p.is_dark else p.surface_hover), ("pressed", p.accent_pressed), ("active", p.accent_hover)],
        foreground=[("disabled", "#94A3B8" if p.is_dark else "#475569")],
    )

    style.configure(
        "Danger.TButton",
        background=p.danger_bg,
        foreground=p.danger_fg,
        bordercolor=p.danger,
        lightcolor=p.danger_bg,
        darkcolor=p.danger_bg,
        borderwidth=1,
        relief="flat",
        padding=(11, 6),
        font=("Segoe UI", 9),
    )
    style.map(
        "Danger.TButton",
        background=[("disabled", p.input_disabled_bg), ("pressed", p.danger_hover), ("active", p.danger_hover)],
        foreground=[("disabled", p.fg_disabled)],
        bordercolor=[("disabled", p.border)],
    )

    style.configure(
        "Link.TButton",
        background=p.surface,
        foreground=p.accent_soft_fg,
        borderwidth=0,
        relief="flat",
        padding=(4, 1),
        font=("Segoe UI", 8, "underline"),
    )
    style.map(
        "Link.TButton",
        background=[("active", p.accent_soft)],
        foreground=[("active", p.accent)],
    )

    # Segmented theme switcher buttons
    style.configure(
        "Seg.TButton",
        background=p.surface_alt,
        foreground=p.fg_muted,
        borderwidth=0,
        relief="flat",
        padding=(7, 3),
        font=("Segoe UI", 8),
        width=0,
    )
    style.map(
        "Seg.TButton",
        background=[("active", p.surface_hover)],
        foreground=[("active", p.fg)],
    )
    style.configure(
        "SegActive.TButton",
        background=p.accent,
        foreground=p.accent_fg,
        borderwidth=0,
        relief="flat",
        padding=(7, 3),
        font=("Segoe UI", 8, "bold"),
        width=0,
    )
    style.map(
        "SegActive.TButton",
        background=[("active", p.accent_hover)],
        foreground=[("active", p.accent_fg)],
    )

    # Inputs: Entry, Combobox, Spinbox
    style.configure(
        "TEntry",
        fieldbackground=p.input_bg,
        foreground=p.fg,
        insertcolor=p.fg,
        bordercolor=p.border_strong,
        lightcolor=p.border_strong,
        darkcolor=p.border_strong,
        padding=(6, 4),
        relief="flat",
    )
    style.map(
        "TEntry",
        background=[("readonly", p.surface_alt)],
        fieldbackground=[("disabled", p.input_disabled_bg), ("readonly", p.surface_alt)],
        foreground=[("disabled", p.fg_disabled)],
        bordercolor=[("focus", p.accent), ("disabled", p.border)],
        lightcolor=[("focus", p.accent), ("disabled", p.border)],
    )

    style.configure(
        "TCombobox",
        fieldbackground=p.input_bg,
        background=p.surface_alt,
        foreground=p.fg,
        arrowcolor=p.fg_secondary,
        bordercolor=p.border_strong,
        lightcolor=p.border_strong,
        darkcolor=p.border_strong,
        selectbackground=p.input_bg,
        selectforeground=p.fg,
        padding=(5, 3),
        relief="flat",
    )
    style.map(
        "TCombobox",
        fieldbackground=[
            ("disabled", p.input_disabled_bg),
            ("readonly", p.input_bg),
        ],
        background=[("disabled", p.input_disabled_bg), ("active", p.surface_hover)],
        foreground=[("disabled", p.fg_disabled), ("readonly", p.fg)],
        arrowcolor=[("disabled", p.fg_disabled), ("active", p.fg)],
        bordercolor=[("focus", p.accent), ("disabled", p.border)],
        selectbackground=[("readonly", p.input_bg)],
        selectforeground=[("readonly", p.fg)],
    )

    style.configure(
        "TSpinbox",
        fieldbackground=p.input_bg,
        background=p.surface_alt,
        foreground=p.fg,
        arrowcolor=p.fg_secondary,
        bordercolor=p.border_strong,
        lightcolor=p.border_strong,
        darkcolor=p.border_strong,
        insertcolor=p.fg,
        padding=(4, 3),
        relief="flat",
    )
    style.map(
        "TSpinbox",
        background=[("readonly", p.surface_alt), ("disabled", p.input_disabled_bg), ("active", p.surface_hover)],
        fieldbackground=[("disabled", p.input_disabled_bg)],
        foreground=[("disabled", p.fg_disabled)],
        arrowcolor=[("disabled", p.fg_disabled)],
        bordercolor=[("focus", p.accent), ("disabled", p.border)],
        lightcolor=[("focus", p.accent), ("disabled", p.border)],
    )

    # Checkbutton
    style.configure(
        "TCheckbutton",
        background=p.surface,
        foreground=p.fg_secondary,
        indicatorbackground=p.input_bg,
        indicatorforeground=p.accent,
        upperbordercolor=p.border_strong,
        lowerbordercolor=p.border_strong,
        focuscolor=p.accent,
        font=("Segoe UI", 8),
        padding=(2, 1),
    )
    style.map(
        "TCheckbutton",
        background=[("active", p.surface)],
        foreground=[("disabled", p.fg_disabled)],
        indicatorbackground=[
            ("disabled", p.input_disabled_bg),
            ("selected", p.accent),
        ],
        indicatorforeground=[
            ("disabled", p.fg_disabled),
            ("selected", p.accent_fg),
        ],
        upperbordercolor=[
            ("disabled", p.border_strong),
            ("selected", p.accent),
        ],
        lowerbordercolor=[
            ("disabled", p.border_strong),
            ("selected", p.accent),
        ],
    )

    # Progressbars
    style.configure(
        "Overall.Horizontal.TProgressbar",
        troughcolor=p.trough,
        background=p.accent,
        bordercolor=p.trough,
        lightcolor=p.accent,
        darkcolor=p.accent,
        thickness=7,
    )
    style.configure(
        "File.Horizontal.TProgressbar",
        troughcolor=p.trough,
        background=BRAND_PINK,
        bordercolor=p.trough,
        lightcolor=BRAND_PINK,
        darkcolor=BRAND_PINK,
        thickness=5,
    )

    # Scrollbars
    style.configure(
        "Vertical.TScrollbar",
        background=p.scrollbar_thumb,
        troughcolor=p.surface_alt,
        bordercolor=p.surface_alt,
        arrowcolor=p.fg_muted,
        lightcolor=p.scrollbar_thumb,
        darkcolor=p.scrollbar_thumb,
        width=11,
        relief="flat",
    )
    style.map(
        "Vertical.TScrollbar",
        background=[("active", p.scrollbar_hover), ("pressed", p.fg_muted)],
    )

    # Notebook (both main output console and compact settings card)
    style.configure(
        "TNotebook",
        background=p.surface,
        bordercolor=p.border,
        tabmargins=(6, 4, 6, 0),
        borderwidth=1,
    )
    style.configure(
        "TNotebook.Tab",
        background=p.surface_alt,
        foreground=p.fg_muted,
        bordercolor=p.border,
        lightcolor=p.surface_alt,
        darkcolor=p.surface_alt,
        focuscolor=p.surface,
        padding=(11, 5),
        font=("Segoe UI", 8, "bold"),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", p.surface), ("active", p.surface_hover)],
        foreground=[("selected", p.accent_soft_fg), ("active", p.fg)],
        lightcolor=[("selected", p.surface), ("!selected", p.surface_alt)],
        darkcolor=[("selected", p.surface), ("!selected", p.surface_alt)],
        bordercolor=[("selected", p.border_strong), ("!selected", p.border)],
        expand=[("selected", (0, 1, 0, 0))],
    )
    style.configure(
        "Settings.TNotebook",
        background=p.surface,
        bordercolor=p.border,
        tabmargins=(2, 2, 2, 0),
        borderwidth=0,
    )
    style.configure(
        "Settings.TNotebook.Tab",
        background=p.surface_alt,
        foreground=p.fg_muted,
        bordercolor=p.border,
        focuscolor=p.accent_soft,
        padding=(9, 4),
        font=("Segoe UI", 8, "bold"),
    )
    style.map(
        "Settings.TNotebook.Tab",
        background=[("selected", p.accent_soft), ("active", p.surface_hover)],
        foreground=[("selected", p.accent_soft_fg), ("active", p.fg)],
        lightcolor=[("selected", p.accent_soft), ("!selected", p.surface_alt)],
        darkcolor=[("selected", p.accent_soft), ("!selected", p.surface_alt)],
        bordercolor=[("selected", p.accent_soft), ("!selected", p.border)],
        expand=[("selected", (0, 0, 0, 0))],
    )

    # LabelFrame fallback styling
    style.configure(
        "Section.TLabelframe",
        background=p.surface,
        bordercolor=p.border,
        relief="solid",
        borderwidth=1,
    )
    style.configure(
        "Section.TLabelframe.Label",
        background=p.surface,
        foreground=p.fg,
        font=("Segoe UI", 9, "bold"),
    )

    refresh_combobox_popdowns(root, p)
