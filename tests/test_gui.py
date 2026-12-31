"""Automated behavioral tests for the 100% English GUI, LLM controls, revisions tab, and pythonw stream safety."""

from pathlib import Path
import queue
import re
import sys
import threading
import tkinter as tk
from unittest.mock import patch

import pytest

from transcriber import gui
from transcriber.pipeline import PipelineResult, ProgressEvent

_RTL_UI_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")


def _collect_widget_texts(widget: tk.Widget) -> list[str]:
    texts: list[str] = []
    try:
        t = widget.cget("text")
        if t:
            texts.append(str(t))
    except Exception:
        pass
    if isinstance(widget, tk.ttk.Notebook):
        for tab_id in widget.tabs():
            texts.append(str(widget.tab(tab_id, "text")))
    for child in widget.winfo_children():
        texts.extend(_collect_widget_texts(child))
    return texts


@pytest.fixture(scope="module")
def app():
    """Share one Tk root across the module to avoid Windows CPython 3.13 / Tcl 8.6 / pytest FDCapture crashes."""
    instance = gui.TranscriberApp()
    instance.withdraw()
    try:
        yield instance
    finally:
        instance.destroy()


def test_ensure_std_streams_handles_none(monkeypatch):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    gui._ensure_std_streams()
    out_stream = sys.stdout
    err_stream = sys.stderr
    try:
        assert out_stream is not None
        assert err_stream is not None
        out_stream.write("ok")
        err_stream.write("ok")
    finally:
        if out_stream is not None:
            out_stream.close()
        if err_stream is not None:
            err_stream.close()


def test_gui_is_entirely_english(app):
    assert not _RTL_UI_RE.search(app.title()), f"Non-English title: {app.title()}"
    for text in _collect_widget_texts(app):
        assert not _RTL_UI_RE.search(text), f"Found Persian/Arabic character in GUI text: {text!r}"
    for label, _ in gui.ENGINE_MODES:
        assert not _RTL_UI_RE.search(label)
    for label, _ in gui.LANGUAGES:
        assert not _RTL_UI_RE.search(label)
    # TinyASR is the offline zero-API-key default mode (dedicated 'fa' model for Persian)
    assert app._selected_engine_mode() == "tinyasr"
    assert app.tinyasr_model_var.get() == "fa"
    assert app.tinyasr_beam_var.get() == "4"
    # Gemini 4 Neon defaults remain intact when switching to Gemini/Hybrid modes
    assert app.llm_model_var.get() == "gemini-4-neon"
    assert app.thinking_level_var.get() == "high"
    assert "minimal" not in tuple(app.thinking_cb.cget("values"))
    assert app.llm_review_var.get() is True
    # media.py user-facing error strings and GUI helper remain strictly English
    media_src = (Path(gui.__file__).resolve().parent / "media.py").read_text(encoding="utf-8")
    assert not _RTL_UI_RE.search(media_src), "Found Persian/Arabic character in media.py"
    cleaned_err = gui._english_ui_message(
        "Start offset (60.0s) is greater than or equal to file duration (2.0s). / زمان شروع بیشتر است."
    )
    assert not _RTL_UI_RE.search(cleaned_err)
    assert "Start offset" in cleaned_err


def test_gui_edge_cases(app, tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    saved_state = {
        "output_dir": app.output_dir_var.get(),
        "combined_name": app.combined_name_var.get(),
        "engine_display": app.engine_display_var.get(),
        "llm_provider": app.llm_provider_var.get(),
        "api_key": app.api_key_var.get(),
        "lang_display": app.lang_display_var.get(),
        "chunk_sec": app.chunk_sec_var.get(),
        "beam": app.beam_var.get(),
        "tinyasr_beam": app.tinyasr_beam_var.get(),
        "tinyasr_model": app.tinyasr_model_var.get(),
        "threads": app.threads_var.get(),
        "vad": app.vad_var.get(),
        "vad_threshold": app.vad_threshold_var.get(),
        "llm_concurrency": app.llm_concurrency_var.get(),
        "status": app.status_var.get(),
        "eta": app.eta_var.get(),
        "overall_pb": app.overall_pb["value"],
        "file_pb": app.file_pb["value"],
        "selected_files": list(app._selected_files),
        "last_output_dir": app._last_output_dir,
        "cancel_event": app._cancel_event,
        "printed_preview_file": app._printed_preview_file,
        "revision_count": app._revision_count,
    }
    try:
        # 1. _open_output_dir obeys edited output_dir_var instead of stale _last_output_dir
        d1 = tmp_path / "old"
        d2 = tmp_path / "new"
        app._last_output_dir = d1
        app.output_dir_var.set(str(d2))
        opened = []
        with patch("os.startfile", side_effect=lambda x: opened.append(x)):
            app._open_output_dir()
        assert opened == [str(d2)]

        # 2. Empty output_dir warns instead of opening CWD
        app._last_output_dir = None
        app.output_dir_var.set("")
        warnings = []
        with patch("transcriber.gui.messagebox.showwarning", side_effect=lambda *a: warnings.append(a)), patch(
            "os.startfile", side_effect=lambda x: opened.append(x)
        ):
            app._open_output_dir()
        assert len(warnings) == 1
        assert len(opened) == 1

        # 3. loading_model does not wipe progress bars mid-batch
        app.overall_pb["value"] = 45.0
        app.file_pb["value"] = 80.0
        app._ui_queue.put(ProgressEvent(stage="loading_model", message="Loading..."))
        app._poll_queue()
        assert app.overall_pb["value"] == 45.0
        assert app.file_pb["value"] == 80.0

        # 4. Preview prints file headers when switching files
        app._ui_queue.put(ProgressEvent(stage="segment", message="", file_name="1.aac", segment_text="سلام", segment_start=1.0))
        app._ui_queue.put(ProgressEvent(stage="segment", message="", file_name="2.aac", segment_text="دوم", segment_start=2.0))
        app._poll_queue()
        prev = app.preview_box.get("1.0", "end")
        assert "=== 1.aac ===" in prev
        assert "=== 2.aac ===" in prev

        # 4b. LLM revision events populate Revisions tab and increment tab badge
        app._ui_queue.put(
            ProgressEvent(
                stage="revision",
                message="",
                file_name="2.aac",
                revision={
                    "file_name": "2.aac",
                    "start": 15.0,
                    "original": "لاترال فلون",
                    "corrected": "lateral flow",
                    "reason": "Fixed phonetic English biotech term",
                },
            )
        )
        app._poll_queue()
        assert "LLM Revisions (1)" in app.notebook.tab(2, "text")
        rev_txt = app.revisions_box.get("1.0", "end")
        assert "لاترال فلون" in rev_txt
        assert "lateral flow" in rev_txt

        # 5. _cancel terminates active processes and clears ETA
        ev = threading.Event()
        app._cancel_event = ev
        app.eta_var.set("Estimated time remaining: 05:00")
        terminated = []
        with patch("transcriber.gui.terminate_processes_for_event", side_effect=lambda e: terminated.append(e)):
            app._cancel()
        assert ev.is_set()
        assert terminated == [ev]
        assert app.eta_var.get() == ""

        # Stale ETA cleared on cancelled event, cancelled __done__, and __error__
        app.eta_var.set("Estimated time remaining: 02:00")
        app._ui_queue.put(ProgressEvent(stage="cancelled", message="Cancelled"))
        app._poll_queue()
        assert app.eta_var.get() == ""

        app._cancel_event = ev
        ev.set()
        app._ui_queue.put(ProgressEvent(stage="chunk_done", message="Done", eta_seconds=90.0))
        app._poll_queue()
        assert app.eta_var.get() == ""

        app._cancel_event = None
        app.eta_var.set("Estimated time remaining: 00:30")
        app._ui_queue.put(ProgressEvent(stage="done", message="All done", eta_seconds=0.0))
        app._poll_queue()
        assert app.eta_var.get() == ""

        # Engine mode toggles TinyASR vs Whisper vs LLM widgets properly
        mode_labels = {code: label for label, code in gui.ENGINE_MODES}
        lang_labels = {code: label for label, code in gui.LANGUAGES}
        app.lang_display_var.set(lang_labels["en"])
        app._sync_tinyasr_model_for_lang()
        assert app.tinyasr_model_var.get() == "en-fa"
        app.lang_display_var.set(lang_labels["fa"])
        app._sync_tinyasr_model_for_lang()
        assert app.tinyasr_model_var.get() == "fa"
        app.lang_display_var.set(lang_labels["auto"])
        app._sync_tinyasr_model_for_lang()
        assert app.tinyasr_model_var.get() == "en-fa"
        app.lang_display_var.set(lang_labels["fa"])
        app._sync_tinyasr_model_for_lang()
        assert app.tinyasr_model_var.get() == "fa"

        app.engine_display_var.set(mode_labels["tinyasr"])
        app._sync_engine_state()
        assert str(app.tinyasr_model_cb.cget("state")) == "normal"
        assert str(app.tinyasr_beam_spin.cget("state")) == "normal"
        assert str(app.threads_spin.cget("state")) == "normal"
        assert str(app.whisper_model_cb.cget("state")) == "disabled"
        assert str(app.llm_model_cb.cget("state")) == "disabled"
        assert "Offline" in app.api_key_status_lbl.cget("text")

        app.engine_display_var.set(mode_labels["gemini"])
        app._sync_engine_state()
        assert str(app.whisper_model_cb.cget("state")) == "disabled"
        assert str(app.tinyasr_model_cb.cget("state")) == "disabled"
        assert str(app.vad_threshold_spin.cget("state")) == "disabled"
        assert str(app.llm_model_cb.cget("state")) == "normal"

        app.engine_display_var.set(mode_labels["local"])
        app._sync_engine_state()
        assert str(app.whisper_model_cb.cget("state")) == "normal"
        assert str(app.tinyasr_model_cb.cget("state")) == "disabled"
        assert str(app.llm_model_cb.cget("state")) == "disabled"
        app.vad_var.set(False)
        app._sync_vad_state()
        assert str(app.vad_threshold_spin.cget("state")) == "disabled"
        app.vad_var.set(True)
        app._sync_vad_state()
        assert str(app.vad_threshold_spin.cget("state")) == "normal"

        app.engine_display_var.set(mode_labels["hybrid"])
        app.llm_provider_var.set("openai-compat")
        app._sync_engine_state()
        assert str(app.base_url_entry.cget("state")) == "normal"
        assert str(app.thinking_cb.cget("state")) == "disabled"
        assert str(app.whisper_model_cb.cget("state")) == "normal"
        assert str(app.tinyasr_model_cb.cget("state")) == "disabled"

        # Requested size fits comfortably inside minsize (860x720)
        app.update_idletasks()
        assert app.winfo_reqwidth() <= 860, f"reqwidth {app.winfo_reqwidth()} > 860"
        assert app.winfo_reqheight() <= 720, f"reqheight {app.winfo_reqheight()} > 720"

        app.eta_var.set("Estimated time remaining: 01:00")
        with patch("transcriber.gui.messagebox.showinfo"):
            app._ui_queue.put(("__done__", PipelineResult([], [], [], cancelled=True)))
            app._poll_queue()
        assert app.eta_var.get() == ""
        assert app.status_var.get() == "Cancelled."

        app.eta_var.set("Estimated time remaining: 03:00")
        with patch("transcriber.gui.messagebox.showerror"):
            app._ui_queue.put(("__error__", "boom"))
            app._poll_queue()
        assert app.eta_var.get() == ""
        assert app.status_var.get() == "An error occurred."

        # 6. _start rejects invalid inputs AND missing API key in gemini/hybrid mode
        app._selected_files = [tmp_path / "dummy.aac"]
        app.output_dir_var.set(str(tmp_path / "out"))
        errors = []
        with patch("transcriber.gui.messagebox.showerror", side_effect=lambda *a: errors.append(a)), patch(
            "transcriber.gui.run_pipeline", return_value=PipelineResult([], [], [])
        ) as mock_run:
            app.chunk_sec_var.set("inf")
            app._start()
            app.chunk_sec_var.set("300")
            app.beam_var.set("0")
            app._start()
            app.beam_var.set("1")
            app.tinyasr_beam_var.set("0")
            app._start()
            app.tinyasr_beam_var.set("4")
            app.threads_var.set("-5")
            app._start()
            app.threads_var.set("4")
            app.vad_threshold_var.set("1.5")
            app._start()
            app.vad_threshold_var.set("0.15")
            app.llm_concurrency_var.set("0")
            app._start()
            app.llm_concurrency_var.set("3")
            app.combined_name_var.set("bad:name/here*.docx")
            app._start()
            app.combined_name_var.set("combined_transcript.docx")
            app.engine_display_var.set(mode_labels["gemini"])  # gemini with no API key
            app.llm_provider_var.set("gemini")
            app.api_key_var.set("")
            app._start()
            app.engine_display_var.set(mode_labels["hybrid"])  # hybrid with no API key
            app.llm_provider_var.set("gemini")
            app.api_key_var.set("   ")
            app._start()
            app.engine_display_var.set(mode_labels["hybrid"])  # hybrid with openai-compat and no API key
            app.llm_provider_var.set("openai-compat")
            app.api_key_var.set("")
            app._start()
            # tinyasr rejects unsupported language (de) before starting worker
            app.engine_display_var.set(mode_labels["tinyasr"])
            app.tinyasr_model_var.set("fa")
            app.lang_display_var.set(lang_labels["de"])
            app._start()
            assert mock_run.call_count == 0
            assert len(errors) == 11
            assert "Unsupported Language" in errors[-1][0]
            assert "Local Whisper Only (Offline)" in errors[-1][1]
            for title, body in errors[-4:-2]:
                assert "API Key" in title
                assert not _RTL_UI_RE.search(title)
                assert not _RTL_UI_RE.search(body)
                assert "GEMINI_API_KEY" in body and "GOOGLE_API_KEY" in body
                assert "TinyASR" in body
                assert "Local Whisper Only (Offline)" in body
            oai_title, oai_body = errors[-2]
            assert "API Key" in oai_title
            assert not _RTL_UI_RE.search(oai_title)
            assert not _RTL_UI_RE.search(oai_body)
            assert "LLM_API_KEY" in oai_body and "OPENAI_API_KEY" in oai_body
            assert "TinyASR" in oai_body
            assert "Local Whisper Only (Offline)" in oai_body

        # 7. Calling _poll_queue repeatedly cancels the prior timer instead of leaking loops
        assert len(app.tk.splitlist(app.tk.call("after", "info"))) == 1
    finally:
        while True:
            try:
                app._ui_queue.get_nowait()
            except queue.Empty:
                break
        app.output_dir_var.set(saved_state["output_dir"])
        app.combined_name_var.set(saved_state["combined_name"])
        app.engine_display_var.set(saved_state["engine_display"])
        app.llm_provider_var.set(saved_state["llm_provider"])
        app.api_key_var.set(saved_state["api_key"])
        app.lang_display_var.set(saved_state["lang_display"])
        app.chunk_sec_var.set(saved_state["chunk_sec"])
        app.beam_var.set(saved_state["beam"])
        app.tinyasr_beam_var.set(saved_state["tinyasr_beam"])
        app.tinyasr_model_var.set(saved_state["tinyasr_model"])
        app.threads_var.set(saved_state["threads"])
        app.vad_var.set(saved_state["vad"])
        app.vad_threshold_var.set(saved_state["vad_threshold"])
        app.llm_concurrency_var.set(saved_state["llm_concurrency"])
        app.status_var.set(saved_state["status"])
        app.eta_var.set(saved_state["eta"])
        app.overall_pb["value"] = saved_state["overall_pb"]
        app.file_pb["value"] = saved_state["file_pb"]
        app._selected_files = saved_state["selected_files"]
        app._last_output_dir = saved_state["last_output_dir"]
        app._cancel_event = saved_state["cancel_event"]
        app._printed_preview_file = saved_state["printed_preview_file"]
        app._revision_count = saved_state["revision_count"]
        app.notebook.tab(2, text=f"LLM Revisions ({saved_state['revision_count']})")
        for box in (app.preview_box, app.revisions_box, app.log_box):
            box.config(state=tk.NORMAL)
            box.delete("1.0", tk.END)
            box.config(state=tk.DISABLED)
        app._sync_engine_state()


def test_gui_theme_switcher_branding_and_live_system_sync(app, tmp_path: Path, monkeypatch):
    from transcriber import theme

    saved_mode = app.theme_mode
    saved_settings = app._settings_path
    saved_sys = app._last_system_theme
    saved_counter = app._theme_poll_counter
    saved_key_vis = app._api_key_visible
    saved_key = app.api_key_var.get()
    saved_rev_count = app._revision_count
    settings_file = tmp_path / "settings.json"
    app._settings_path = settings_file

    try:
        # Default startup mode is 'system' when no preference is stored
        assert saved_mode == "system"
        assert "soNic" in app.title()
        assert set(app.theme_buttons.keys()) == {"system", "light", "dark"}
        assert app._logo_header_img is not None
        assert app._logo_header_dark_img is not None
        assert app._icon_mark_img is not None
        assert app._icon_mark_32_img is not None
        assert len(app._processing_frames) == 24

        # Switching to Light applies transparent light logo & persists preference
        app.set_theme_mode("light", persist=True)
        assert app.theme_mode == "light"
        assert app.active_theme_name == "light"
        assert app.cget("background") == theme.LIGHT_PALETTE.bg
        assert app.logo_label.cget("bg") == theme.LIGHT_PALETTE.surface
        assert not app.logo_plate.find_withtag("plate_bg")
        assert str(app.logo_label.cget("image")) == str(app._logo_header_img)
        assert app.active_theme_var.get() == "Theme: Light"
        assert theme.load_theme_preference(settings_file) == "light"
        assert str(app.theme_buttons["light"].cget("style")) == "SegActive.TButton"
        assert str(app.theme_buttons["dark"].cget("style")) == "Seg.TButton"

        # Switching to Dark applies dark palette, transparent dark logo (no white plate), & persists
        app.set_theme_mode("dark", persist=True)
        assert app.theme_mode == "dark"
        assert app.active_theme_name == "dark"
        assert app.cget("background") == theme.DARK_PALETTE.bg
        assert app.logo_plate.cget("bg") == theme.DARK_PALETTE.surface
        assert app.logo_label.cget("bg") == theme.DARK_PALETTE.surface
        assert not app.logo_plate.find_withtag("plate_bg")
        assert str(app.logo_label.cget("image")) == str(app._logo_header_dark_img)
        assert app.active_theme_var.get() == "Theme: Dark"
        assert theme.load_theme_preference(settings_file) == "dark"
        assert str(app.theme_buttons["dark"].cget("style")) == "SegActive.TButton"

        # Switching back to System tracks live OS theme changes automatically
        with patch.object(gui, "detect_system_theme", return_value="light"):
            app.set_theme_mode("system", persist=True)
            assert app.active_theme_name == "light"
            assert app.active_theme_var.get() == "Theme: System (Light)"
        with patch.object(gui, "detect_system_theme", return_value="dark"):
            app._check_system_theme_change()
            assert app.active_theme_name == "dark"
            assert app.active_theme_var.get() == "Theme: System (Dark)"

        # API key visibility toggle flips masking safely without changing the key value
        app.api_key_var.set("sk-secret-test")
        assert app.api_key_entry.cget("show") == "*"
        app._toggle_api_key_visibility()
        assert app.api_key_entry.cget("show") == ""
        assert app.api_key_toggle_btn.cget("text") == "Hide"
        app._toggle_api_key_visibility()
        assert app.api_key_entry.cget("show") == "*"
        assert app.api_key_toggle_btn.cget("text") == "Show"

        # Progress % readouts update alongside bars and reset cleanly
        app._ui_queue.put(ProgressEvent(stage="chunk_done", message="Halfway", overall_progress=0.5, file_progress=0.75))
        app._poll_queue()
        assert app.overall_pct_var.get() == "50%"
        assert app.file_pct_var.get() == "75%"

        # Min-size layout remains strictly within 860x720 in both themes
        for m in ("light", "dark"):
            app.set_theme_mode(m, persist=False)
            app.update_idletasks()
            assert app.winfo_reqwidth() <= 860, f"{m} reqwidth {app.winfo_reqwidth()} > 860"
            assert app.winfo_reqheight() <= 720, f"{m} reqheight {app.winfo_reqheight()} > 720"

        # Still strictly 1 active after timer after polling
        assert len(app.tk.splitlist(app.tk.call("after", "info"))) == 1

        # License file matches Apache-2.0
        lic_path = Path(gui.__file__).resolve().parent.parent / "LICENSE"
        assert lic_path.is_file()
        assert "Apache License" in lic_path.read_text(encoding="utf-8")
        assert "Version 2.0" in lic_path.read_text(encoding="utf-8")

        # Regression: logo plate maintains constant size across Light/Dark switches (no header jump)
        app.set_theme_mode("light", persist=False)
        app.update_idletasks()
        lp_light = (app.logo_plate.winfo_reqwidth(), app.logo_plate.winfo_reqheight())
        app.set_theme_mode("dark", persist=False)
        app.update_idletasks()
        lp_dark = (app.logo_plate.winfo_reqwidth(), app.logo_plate.winfo_reqheight())
        assert lp_light == lp_dark == (134, 58)

        # Regression: already-created ttk.Combobox popdown Listbox rethemes on Light <-> Dark switch
        popdown = app.tk.call("ttk::combobox::PopdownWindow", str(app.lang_cb))
        lb_path = f"{popdown}.f.l"
        app.set_theme_mode("light", persist=False)
        assert app.tk.call(lb_path, "cget", "-background") == theme.LIGHT_PALETTE.input_bg
        assert app.tk.call(lb_path, "cget", "-foreground") == theme.LIGHT_PALETTE.fg
        app.set_theme_mode("dark", persist=False)
        assert app.tk.call(lb_path, "cget", "-background") == theme.DARK_PALETTE.input_bg
        assert app.tk.call(lb_path, "cget", "-foreground") == theme.DARK_PALETTE.fg

        # Regression: typing/clearing an API key updates badge & status label live
        saved_eng = app.engine_display_var.get()
        saved_prov = app.llm_provider_var.get()
        try:
            monkeypatch.delenv("GEMINI_API_KEY", raising=False)
            monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
            mode_labels = {code: label for label, code in gui.ENGINE_MODES}
            app.engine_display_var.set(mode_labels["gemini"])
            app.llm_provider_var.set("gemini")
            app.api_key_var.set("")
            app._sync_engine_state()
            assert app.engine_badge_lbl.cget("text") == "API Key Required"
            assert str(app.api_key_status_lbl.cget("style")) == "StatusWarn.TLabel"
            app.api_key_var.set("sk-live-key")
            assert app.engine_badge_lbl.cget("text") == "API Key Entered"
            assert app.api_key_status_lbl.cget("text") == "Key entered"
            assert str(app.api_key_status_lbl.cget("style")) == "StatusOk.TLabel"
            app.api_key_var.set("")
            assert app.engine_badge_lbl.cget("text") == "API Key Required"
        finally:
            app.engine_display_var.set(saved_eng)
            app.llm_provider_var.set(saved_prov)
            app._sync_engine_state()

        # Regression: combobox widths fit full labels without truncation
        assert int(app.lang_cb.cget("width")) >= len("auto (Auto-detect)")
        assert int(app.llm_provider_cb.cget("width")) >= len("openai-compat")

        # Regression: RTL preview & revision lines use RLE..PDF BiDi isolation and ts_tag
        app._append_preview_segment("00:00:12", "سلام HPLC تست.")
        prev_txt = app.preview_box.get("1.0", "end")
        assert "\u202bسلام HPLC تست.\u202c" in prev_txt
        assert len(app.preview_box.tag_ranges("ts_tag")) == 2
        app._append_revision({"file_name": "1.aac", "start": 10.0, "original": "لاترال فلو", "corrected": "lateral flow", "reason": "ok"})
        rev_txt = app.revisions_box.get("1.0", "end")
        assert "\u202bلاترال فلو\u202c" in rev_txt
        assert "lateral flow" in rev_txt

        # Regression: atomic settings save leaves no .tmp file
        theme.save_theme_preference("dark", settings_file)
        assert not settings_file.with_suffix(".json.tmp").exists()

        # Regression: switching settings tabs at wide window size must not expand reqwidth beyond minsize (860x720)
        saved_tab = app.settings_notebook.index("current")
        saved_geo = app.geometry()
        try:
            app.geometry("1400x800")
            for m in ("light", "dark"):
                app.set_theme_mode(m, persist=False)
                for tab_idx in (0, 1, 2, 0):
                    app.settings_notebook.select(tab_idx)
                    app.update_idletasks()
                    assert app.winfo_reqwidth() <= 860, f"{m} tab {tab_idx} reqwidth {app.winfo_reqwidth()} > 860"
                    assert app.winfo_reqheight() <= 720, f"{m} tab {tab_idx} reqheight {app.winfo_reqheight()} > 720"
        finally:
            app.settings_notebook.select(saved_tab)
            app.geometry(saved_geo)

        # Regression: dark mode overrides clam's light beige/grey style.map defaults
        app.set_theme_mode("dark", persist=False)
        clam_leaks = {"#dcdad5", "#eeebe7", "#cfcdc8", "#6f9dc6"}
        for st_name in ("TEntry", "TSpinbox", "TNotebook.Tab", "Settings.TNotebook.Tab"):
            for opt, pairs in (app._style.map(st_name) or {}).items():
                for entry in pairs:
                    for tok in entry:
                        if isinstance(tok, str):
                            assert tok.lower() not in clam_leaks, f"Clam leak in dark {st_name}.{opt}: {tok}"

        # Regression: multiline RTL BiDi wrapping isolates each RTL line individually outside EOL
        ml_fmt = gui._format_bidi_line("خط اول\nPure English\nخط دوم HPLC\r\n")
        assert ml_fmt == "\u202bخط اول\u202c\nPure English\n\u202bخط دوم HPLC\u202c\r\n"

        # Regression: non-finite progress values (NaN / Inf) do not jump bars to 100%
        app.overall_pb["value"] = 25.0
        app.file_pb["value"] = 40.0
        app.overall_pct_var.set("25%")
        app.file_pct_var.set("40%")
        app._ui_queue.put(
            ProgressEvent(stage="chunk_done", message="bad progress", overall_progress=float("nan"), file_progress=float("inf"))
        )
        app._poll_queue()
        assert app.overall_pct_var.get() == "25%"
        assert app.file_pct_var.get() == "40%"

        # Regression: refresh_combobox_popdowns treats Tcl string '0' as False (wantobjects=0 safety)
        popdown_calls = []

        class _FakeTk:
            def call(self, *args):
                popdown_calls.append(args)
                if args[:2] == ("winfo", "exists"):
                    return "0"
                return ""

            @staticmethod
            def getboolean(val):
                return app.tk.getboolean(val)

        class _FakeCombo(tk.ttk.Combobox):
            def __init__(self):
                self.tk = _FakeTk()
                self._w = ".fake_combo"

            def winfo_children(self):
                return []

        theme.refresh_combobox_popdowns(_FakeCombo(), theme.DARK_PALETTE)
        assert popdown_calls == [("winfo", "exists", ".fake_combo.popdown")]
    finally:
        while True:
            try:
                app._ui_queue.get_nowait()
            except queue.Empty:
                break
        app._settings_path = saved_settings
        app._theme_poll_counter = saved_counter
        app._last_system_theme = saved_sys
        app.api_key_var.set(saved_key)
        if app._api_key_visible != saved_key_vis:
            app._toggle_api_key_visibility()
        app.set_theme_mode(saved_mode, persist=False)
        app.overall_pb["value"] = 0
        app.file_pb["value"] = 0
        app.overall_pct_var.set("0%")
        app.file_pct_var.set("0%")
        app._revision_count = saved_rev_count
        app.notebook.tab(2, text=f"LLM Revisions ({saved_rev_count})")
        for box in (app.preview_box, app.revisions_box, app.log_box):
            box.config(state=tk.NORMAL)
            box.delete("1.0", tk.END)
            box.config(state=tk.DISABLED)


def test_gui_processing_animation_and_taskbar_icon(app, tmp_path: Path, monkeypatch):
    import struct
    import zlib
    from transcriber import theme

    def _decode_png_rgba(data: bytes) -> tuple[int, int, list[bytes]]:
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        pos = 8
        idat = bytearray()
        w = h = ct = 0
        while pos < len(data):
            length, ctype = struct.unpack_from(">I4s", data, pos)
            chunk = data[pos + 8 : pos + 8 + length]
            pos += 12 + length
            if ctype == b"IHDR":
                w, h, _bd, ct, _comp, _filt, _inter = struct.unpack(">IIBBBBB", chunk)
            elif ctype == b"IDAT":
                idat += chunk
            elif ctype == b"IEND":
                break
        assert ct == 6
        raw = zlib.decompress(bytes(idat))
        stride = w * 4
        rows: list[bytes] = []
        prev = bytearray(stride)
        idx = 0
        for _y in range(h):
            flt = raw[idx]
            idx += 1
            row = bytearray(raw[idx : idx + stride])
            idx += stride
            if flt == 1:
                for x in range(4, stride):
                    row[x] = (row[x] + row[x - 4]) & 255
            elif flt == 2:
                for x in range(stride):
                    row[x] = (row[x] + prev[x]) & 255
            elif flt == 3:
                for x in range(stride):
                    a = row[x - 4] if x >= 4 else 0
                    row[x] = (row[x] + ((a + prev[x]) >> 1)) & 255
            elif flt == 4:
                for x in range(stride):
                    a = row[x - 4] if x >= 4 else 0
                    b = prev[x]
                    c = prev[x - 4] if x >= 4 else 0
                    pr = a + b - c
                    pa, pb, pc = abs(pr - a), abs(pr - b), abs(pr - c)
                    row[x] = (row[x] + (a if (pa <= pb and pa <= pc) else (b if pb <= pc else c))) & 255
            rows.append(bytes(row))
            prev = row
        return w, h, rows

    saved_mode = app.theme_mode
    saved_files = list(app._selected_files)
    saved_out = app.output_dir_var.get()
    saved_eng = app.engine_display_var.get()
    saved_lang = app.lang_display_var.get()
    saved_model = app.tinyasr_model_var.get()
    saved_status = app.status_var.get()
    try:
        # 1. Windows .ico contains all standard taskbar sizes (transparent mark, no text/box, unclipped >=24px)
        ico_path = gui.ASSETS_DIR / "soNic.ico"
        assert ico_path.is_file()
        ico_bytes = ico_path.read_bytes()
        _reserved, ico_type, count = struct.unpack_from("<HHH", ico_bytes, 0)
        assert ico_type == 1
        sizes = set()
        for i in range(count):
            bw, bh, _pal, _r0, _pl, _bpp, sz, off = struct.unpack_from("<BBBBHHII", ico_bytes, 6 + 16 * i)
            dim = (bw or 256, bh or 256)
            sizes.add(dim)
            w, h, rows = _decode_png_rgba(ico_bytes[off : off + sz])
            assert (w, h) == dim
            assert rows[0][3] == 0 and rows[0][(w - 1) * 4 + 3] == 0
            assert rows[h - 1][3] == 0 and rows[h - 1][(w - 1) * 4 + 3] == 0
            if w >= 24:
                edge_nz = sum(
                    1
                    for y in range(h)
                    for x in range(w)
                    if (x in (0, w - 1) or y in (0, h - 1)) and rows[y][x * 4 + 3] > 0
                )
                assert edge_nz == 0, f"soNic.ico {w}x{h} clipped {edge_nz} edge pixels"
        assert {(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)}.issubset(sizes)

        # 2. On Windows, AppUserModelID and WM_SETICON (ICON_BIG/ICON_SMALL) are attached to the window
        if sys.platform == "win32":
            import ctypes

            app_id_ptr = ctypes.c_wchar_p()
            hr = ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(app_id_ptr))
            try:
                assert hr == 0
                assert app_id_ptr.value == theme.APP_USER_MODEL_ID
            finally:
                if app_id_ptr:
                    ctypes.windll.ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
                    ctypes.windll.ole32.CoTaskMemFree(app_id_ptr)
            hwnd = app._current_outer_hwnd()
            assert hwnd != 0
            send_msg = ctypes.windll.user32.SendMessageW
            send_msg.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
            send_msg.restype = ctypes.c_ssize_t
            assert send_msg(ctypes.c_void_p(hwnd), 0x007F, 1, None) != 0  # WM_GETICON ICON_BIG
            assert send_msg(ctypes.c_void_p(hwnd), 0x007F, 0, None) != 0  # WM_GETICON ICON_SMALL

            # Regression: partial LoadImageW failure must not destroy still-referenced old HICON slot
            saved_hicons = app._win_hicons
            saved_last_hwnd = app._last_icon_hwnd
            destroyed = []
            try:
                app._win_hicons = (111, 222)
                with patch.object(gui, "apply_windows_window_icon", return_value=(333, 0)), patch.object(
                    gui, "destroy_windows_icons", side_effect=lambda hs: destroyed.append(hs)
                ):
                    app._sync_windows_icon(force=True)
                assert app._win_hicons == (333, 222)
                assert destroyed == [(111,)]
            finally:
                app._win_hicons = saved_hicons
                app._last_icon_hwnd = saved_last_hwnd

        # 3. ALL 24 sliced animation frames preserve transparent corners and zero inter-frame edge bleed
        assert len(app._processing_frames) == 24
        for idx, frame in enumerate(app._processing_frames):
            assert frame.width() == frame.height() == 56
            for cx, cy in ((0, 0), (55, 0), (0, 55), (55, 55)):
                assert frame.transparency_get(cx, cy) is True, f"Frame {idx} corner ({cx},{cy}) opaque"

        sw, sh, srows = _decode_png_rgba((gui.ASSETS_DIR / "soNic_processing_strip.png").read_bytes())
        assert sh == 56 and sw == 56 * 24
        for fidx in range(24):
            x0 = fidx * 56
            edge_nz = sum(
                1
                for y in range(56)
                for x in range(x0, x0 + 56)
                if (x in (x0, x0 + 55) or y in (0, 55)) and srows[y][x * 4 + 3] > 0
            )
            assert edge_nz == 0, f"Strip frame {fidx} clipped/bled {edge_nz} border pixels"

        # 4. Starting processing switches logo to animated 3-wave mark & keeps theme background transparent
        app.set_theme_mode("dark", persist=False)
        app._set_running(True)
        assert app._is_running is True
        assert str(app.logo_label.cget("image")) == str(app._processing_frames[0])
        assert app.logo_label.cget("bg") == theme.DARK_PALETTE.surface
        assert not app.logo_plate.find_withtag("plate_bg")
        assert len(app.tk.splitlist(app.tk.call("after", "info"))) == 2  # poll + anim
        app.update_idletasks()
        assert (app.logo_plate.winfo_reqwidth(), app.logo_plate.winfo_reqheight()) == (134, 58)

        # Cycling steps through every frame and wraps seamlessly back to frame 0 without leaking timers
        seen_images = {str(app.logo_label.cget("image"))}
        for expected_idx in range(1, len(app._processing_frames)):
            app._step_logo_animation()
            assert app._anim_frame_idx == expected_idx
            seen_images.add(str(app.logo_label.cget("image")))
        assert len(seen_images) == len(app._processing_frames)
        app._step_logo_animation()
        assert app._anim_frame_idx == 0
        assert str(app.logo_label.cget("image")) == str(app._processing_frames[0])
        assert len(app.tk.splitlist(app.tk.call("after", "info"))) == 2

        # Theme switch during processing keeps animated wave frame and updates transparent bg
        app.set_theme_mode("light", persist=False)
        assert str(app.logo_label.cget("image")) == str(app._processing_frames[0])
        assert app.logo_label.cget("bg") == theme.LIGHT_PALETTE.surface
        app.set_theme_mode("dark", persist=False)
        assert str(app.logo_label.cget("image")) == str(app._processing_frames[0])
        assert app.logo_label.cget("bg") == theme.DARK_PALETTE.surface

        # Stopping processing cancels anim timer and restores active theme's full wordmark
        app._set_running(False)
        assert app._is_running is False
        assert app._anim_job is None
        assert app._anim_frame_idx == 0
        assert str(app.logo_label.cget("image")) == str(app._logo_header_dark_img)
        assert app.logo_label.cget("bg") == theme.DARK_PALETTE.surface
        assert len(app.tk.splitlist(app.tk.call("after", "info"))) == 1

        # 5. Real _start() -> __done__ and __error__ transitions plus thread-start failure recovery
        mode_labels = {code: label for label, code in gui.ENGINE_MODES}
        lang_labels = {code: label for label, code in gui.LANGUAGES}
        app._selected_files = [tmp_path / "sample.wav"]
        app.output_dir_var.set(str(tmp_path / "out"))
        app.engine_display_var.set(mode_labels["tinyasr"])
        app.tinyasr_model_var.set("fa")
        app.lang_display_var.set(lang_labels["fa"])
        ready_bundle = {"binary_present": True, "model_present": True, "vad_present": True}

        with patch.object(gui, "tinyasr_bundle_status", return_value=ready_bundle), patch.object(
            gui, "known_tinyasr_model_langs", return_value=("fa",)
        ), patch.object(gui, "run_pipeline", return_value=PipelineResult([], [], [])), patch(
            "transcriber.gui.messagebox.showinfo"
        ):
            app._start()
            assert app._is_running is True
            assert str(app.logo_label.cget("image")) == str(app._processing_frames[0])
            app._worker.join(timeout=3.0)
            app._poll_queue()
            assert app._is_running is False
            assert app._anim_job is None
            assert str(app.logo_label.cget("image")) == str(app._logo_header_dark_img)

        with patch.object(gui, "tinyasr_bundle_status", return_value=ready_bundle), patch.object(
            gui, "known_tinyasr_model_langs", return_value=("fa",)
        ), patch.object(gui, "run_pipeline", side_effect=RuntimeError("worker boom")), patch(
            "transcriber.gui.messagebox.showerror"
        ):
            app._start()
            assert app._is_running is True
            app._worker.join(timeout=3.0)
            app._poll_queue()
            assert app._is_running is False
            assert app._anim_job is None
            assert str(app.logo_label.cget("image")) == str(app._logo_header_dark_img)

        with patch.object(gui, "tinyasr_bundle_status", return_value=ready_bundle), patch.object(
            gui, "known_tinyasr_model_langs", return_value=("fa",)
        ), patch.object(gui.threading.Thread, "start", side_effect=RuntimeError("no thread")), patch(
            "transcriber.gui.messagebox.showerror"
        ):
            app._start()
            assert app._is_running is False
            assert app._anim_job is None
            assert str(app.logo_label.cget("image")) == str(app._logo_header_dark_img)
            assert len(app.tk.splitlist(app.tk.call("after", "info"))) == 1

        # 6. Missing processing strip fallback stays safe without crashing or leaking timers
        saved_frames = app._processing_frames
        try:
            app._processing_frames = []
            app._set_running(True)
            assert str(app.logo_label.cget("image")) == str(app._logo_header_dark_img)
            assert app._anim_job is None
            assert len(app.tk.splitlist(app.tk.call("after", "info"))) == 1
        finally:
            app._processing_frames = saved_frames
            app._set_running(False)
    finally:
        while True:
            try:
                app._ui_queue.get_nowait()
            except queue.Empty:
                break
        app._selected_files = saved_files
        app.output_dir_var.set(saved_out)
        app.engine_display_var.set(saved_eng)
        app.lang_display_var.set(saved_lang)
        app.tinyasr_model_var.set(saved_model)
        app.status_var.set(saved_status)
        app._set_running(False)
        app.set_theme_mode(saved_mode, persist=False)
