"""Video sources shared by the GUI and command-line exporter."""

from contextlib import contextmanager

from .runtime import is_windows


def video_source(value: object) -> int | str:
    """Camera index for digit strings ("0"), otherwise the path as given."""
    text = str(value).strip()
    return int(text) if text.isdecimal() else text


def open_video_capture(value: object, platform: str | None = None):
    """Open a file or camera; Windows cameras use DirectShow, which opens far faster than MSMF."""
    import cv2

    source = video_source(value)
    if isinstance(source, int) and is_windows(platform):
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(source)


@contextmanager
def video_capture(source):
    capture = open_video_capture(source)
    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开视频源: {source}。请检查文件或摄像头权限。")
        yield capture
    finally:
        capture.release()
