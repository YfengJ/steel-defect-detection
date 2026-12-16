"""Launch the desktop application from a source checkout."""

from steel_defect.desktop.app import APP_NAME, APP_VERSION, PAGES, YOLOv8_GUI, enable_windows_dpi_awareness, main

__all__ = ["APP_NAME", "APP_VERSION", "PAGES", "YOLOv8_GUI", "enable_windows_dpi_awareness", "main"]

if __name__ == "__main__":
    main()
