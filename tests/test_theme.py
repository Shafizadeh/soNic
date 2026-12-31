"""Unit tests for soNic OS-aware theme detection, preference persistence, and Light/Dark palettes."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from transcriber import theme


def test_normalize_theme_mode_defaults_to_system():
    assert theme.normalize_theme_mode(None) == "system"
    assert theme.normalize_theme_mode("") == "system"
    assert theme.normalize_theme_mode("invalid") == "system"
    assert theme.normalize_theme_mode("DARK") == "dark"
    assert theme.normalize_theme_mode(" Light ") == "light"
    assert theme.normalize_theme_mode("system") == "system"


def test_resolve_theme_name_follows_system():
    assert theme.resolve_theme_name("system", system_theme="dark") == "dark"
    assert theme.resolve_theme_name("system", system_theme="light") == "light"
    assert theme.resolve_theme_name("light", system_theme="dark") == "light"
    assert theme.resolve_theme_name("dark", system_theme="light") == "dark"
    with patch.object(theme, "detect_system_theme", return_value="dark"):
        assert theme.get_palette("system").name == "dark"
    with patch.object(theme, "detect_system_theme", return_value="light"):
        assert theme.get_palette("system").name == "light"


def test_detect_system_theme_windows_registry_and_fallback(monkeypatch):
    monkeypatch.setattr(theme.sys, "platform", "win32")

    class _FakeKey:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeWinregDark:
        HKEY_CURRENT_USER = object()

        @staticmethod
        def OpenKey(*args, **kwargs):
            return _FakeKey()

        @staticmethod
        def QueryValueEx(*args, **kwargs):
            return (0, 4)

    class _FakeWinregLight(_FakeWinregDark):
        @staticmethod
        def QueryValueEx(*args, **kwargs):
            return (1, 4)

    class _FakeWinregMissing(_FakeWinregDark):
        @staticmethod
        def OpenKey(*args, **kwargs):
            raise FileNotFoundError("missing")

    with patch.dict("sys.modules", {"winreg": _FakeWinregDark}):
        assert theme.detect_system_theme() == "dark"
    with patch.dict("sys.modules", {"winreg": _FakeWinregLight}):
        assert theme.detect_system_theme() == "light"
    with patch.dict("sys.modules", {"winreg": _FakeWinregMissing}):
        assert theme.detect_system_theme() == "light"


def test_theme_preference_roundtrip_and_corrupt_file(tmp_path: Path):
    cfg = tmp_path / "soNic" / "settings.json"
    # Missing file defaults to 'system'
    assert theme.load_theme_preference(cfg) == "system"

    # Preserves unrelated keys when saving
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps({"other_key": 42}), encoding="utf-8")
    theme.save_theme_preference("dark", cfg)
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data == {"other_key": 42, "theme_mode": "dark"}
    assert theme.load_theme_preference(cfg) == "dark"

    theme.save_theme_preference("light", cfg)
    assert theme.load_theme_preference(cfg) == "light"

    # Invalid value falls back cleanly to 'system'
    cfg.write_text(json.dumps({"theme_mode": "neon-green"}), encoding="utf-8")
    assert theme.load_theme_preference(cfg) == "system"

    # Corrupt JSON falls back cleanly to 'system'
    cfg.write_text("{not valid json", encoding="utf-8")
    assert theme.load_theme_preference(cfg) == "system"


def test_palettes_have_distinct_contrast_colors():
    assert theme.LIGHT_PALETTE.is_dark is False
    assert theme.DARK_PALETTE.is_dark is True
    assert theme.LIGHT_PALETTE.bg != theme.DARK_PALETTE.bg
    assert theme.LIGHT_PALETTE.fg != theme.DARK_PALETTE.fg
    assert theme.LIGHT_PALETTE.logo_plate_bg is None
    assert theme.DARK_PALETTE.logo_plate_bg is None
    assert theme.DARK_PALETTE.logo_plate_border is None
