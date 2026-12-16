"""Device choices, user input and operating system integration."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

DEVICE_AUTO = "自动"
# tqdm 进度条刷新行，例如 " 45%|████▌     | 9/20 [00:03<00:04]"
_PROGRESS_RE = re.compile(r"\d{1,3}%\|")


def mps_available(torch):
    backend = getattr(torch.backends, "mps", None)
    return bool(backend and backend.is_available() and int(torch.__version__.split(".")[0]) >= 2)


def device_options(device: str | None) -> dict:
    """Validate explicit accelerators without initializing CUDA before YOLO selects GPUs."""
    choice = device_arg(device)
    if not choice:
        return {}
    if choice.lower() in ("mps", "mps:0"):
        import torch

        if not mps_available(torch):
            raise ValueError("MPS 不可用，请检查 macOS 和 PyTorch 版本，或改用 --device cpu。")
    elif choice.lower().startswith("cuda") or choice.isdecimal():
        import torch

        if not (torch.version.cuda or getattr(torch.version, "hip", None)):
            raise ValueError("当前 PyTorch 不支持 CUDA。请安装匹配的 GPU 版本，或改用 --device cpu。")
    return {"device": choice}


def detect_devices():
    """Return (device choices, human readable accelerator label)."""
    choices = [DEVICE_AUTO, "cpu"]
    label = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            choices.append("0")
            label = f"CUDA · {torch.cuda.get_device_name(0)}"
        if mps_available(torch):
            choices.append("mps")
            if label == "CPU":
                label = "Apple MPS"
    except Exception:
        pass
    return choices, label


def open_path(path):
    """Open a file or folder with the platform's default application."""
    path = str(path)
    if is_windows():
        os.startfile(path)  # noqa: S606 - local path chosen by the user
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def parse_confidence(value: object) -> float | None:
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return None
    return conf if 0.0 < conf <= 1.0 else None


def parse_positive_int(value: object, allow_zero: bool = False) -> int | None:
    try:
        number = int(str(value).strip())
    except ValueError:
        return None
    return number if number > 0 or (allow_zero and number == 0) else None


def device_arg(choice: object) -> str | None:
    """Map the GUI device choice to a CLI ``--device`` value (None = auto)."""
    text = str(choice).strip() if choice is not None else ""
    return None if not text or text == DEVICE_AUTO else text


def absolute_path(value: object) -> str:
    """Resolve user input before handing it to a subprocess running in the repo root."""
    return str(Path(str(value).strip()).expanduser().resolve())


def is_progress_noise(line: str) -> bool:
    """Intermediate tqdm refreshes flood the log; keep only completed bars."""
    return bool(_PROGRESS_RE.search(line)) and "100%|" not in line


# ---------------------------------------------------------------- platform helpers

# subprocess.CREATE_NO_WINDOW 只在 Windows 版 Python 上存在，这里写死数值以便在任何平台测试
CREATE_NO_WINDOW = 0x08000000


def is_windows(platform: str | None = None) -> bool:
    return (platform or sys.platform).startswith("win")


def python_executable(executable: str | None = None) -> str:
    """Interpreter for child scripts: python.exe instead of pythonw.exe, so stdout can be piped."""
    executable = executable or sys.executable
    path = Path(executable)
    if path.name.lower() == "pythonw.exe":
        console = path.with_name("python.exe")
        if console.exists():
            return str(console)
    return executable


def subprocess_options(platform: str | None = None) -> dict:
    """Extra Popen kwargs: on Windows, children get no console window of their own."""
    return {"creationflags": CREATE_NO_WINDOW} if is_windows(platform) else {}


def stop_process_tree(process, platform: str | None = None) -> None:
    """Stop a child and everything it spawned (training starts DataLoader worker processes)."""
    if process.poll() is not None:
        return
    if is_windows(platform):
        # terminate() alone leaves DataLoader workers running on Windows.
        try:
            result = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, **subprocess_options(platform)
            )
            if result.returncode == 0:
                return
        except OSError:
            pass  # Fall back when taskkill is unavailable.
    try:
        process.terminate()
    except ProcessLookupError:
        pass  # Exited between poll() and terminate().


def window_geometry(
    screen_w: int,
    screen_h: int,
    scale: float = 1.0,
    size: tuple[int, int] = (1400, 900),
    minimum: tuple[int, int] = (1180, 760),
) -> tuple[int, int, int, int]:
    """Window and minimum size in pixels, scaled for DPI and kept inside the screen.

    The height margin leaves room for the Windows taskbar and the macOS menu bar.
    """
    scale = max(scale, 1.0)
    max_w, max_h = int(screen_w * 0.94), int(screen_h * 0.88)
    width = min(int(size[0] * scale), max_w)
    height = min(int(size[1] * scale), max_h)
    min_w = min(int(minimum[0] * scale), width)
    min_h = min(int(minimum[1] * scale), height)
    return width, height, min_w, min_h
