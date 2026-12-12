"""Start the real Tk GUI once: builds every page in both themes, then closes cleanly.

Skipped where no display is available (for example a Linux CI runner without Xvfb).
"""

import os
import sys

import pytest


def test_gui_lifecycle(tmp_path):
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("no display")

    import tkinter as tk

    import ttkbootstrap as ttk

    import ui

    # ttkbootstrap binds its style to one application root for the process.
    ui.enable_windows_dpi_awareness()
    window = ttk.Window()
    try:
        gui = ui.YOLOv8_GUI(window)
        for theme in ("dark", "light"):
            assert gui.theme_mode == theme
            for key, _title, _subtitle in ui.PAGES:
                gui.show_page(key)
                window.update()
            gui.toggle_theme()
            window.update()
        assert set(gui.pages) == {"predict", "batch", "video", "train", "val"}
        assert window.winfo_width() <= window.winfo_screenwidth()
        assert window.winfo_height() <= window.winfo_screenheight()

        gui.tasks.training_active = True
        gui.on_training_started(tmp_path, 2)
        assert gui._poll_job is not None
        gui.tasks.training_active = False
        gui.on_training_finished(1, tmp_path)
        assert gui._poll_job is None

        gui.on_close()
        with pytest.raises(tk.TclError):
            window.winfo_exists()
    finally:
        try:
            window.destroy()
        except tk.TclError:
            pass  # on_close already destroyed the root
