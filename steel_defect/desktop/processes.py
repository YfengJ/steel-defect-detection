"""Run CLI jobs without touching Tk from worker threads."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from threading import Lock, Thread

from ..runtime import is_progress_noise, stop_process_tree, subprocess_options

ROOT = Path(__file__).resolve().parents[2]


class ProcessRunner:
    def __init__(self, log, post):
        self.log = log
        self.post = post
        self._lock = Lock()
        self._processes = {}
        self._cancelled = set()
        self._closed = False

    @property
    def active(self):
        with self._lock:
            return bool(self._processes)

    def run(self, cmd, *, task, log_callback=None, finish_callback=None):
        # Reserve before starting the thread so Stop can cancel a pending launch.
        with self._lock:
            if self._closed or task in self._processes:
                return
            self._processes[task] = None

        def worker():
            returncode = 1
            try:
                with self._lock:
                    if task in self._cancelled:
                        return
                env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
                with subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    cwd=str(ROOT),
                    env=env,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    **subprocess_options(),
                ) as process:
                    with self._lock:
                        self._processes[task] = process
                        cancelled = task in self._cancelled
                    if cancelled:
                        stop_process_tree(process)
                    for line in process.stdout:
                        message = line.strip()
                        if not message:
                            continue
                        if not is_progress_noise(message):
                            self.log(message)
                        if log_callback:
                            self.post(log_callback, message)
                    returncode = process.wait()
            except Exception as error:
                self.log(f"进程异常: {error}", "ERROR")
            finally:
                with self._lock:
                    self._processes.pop(task)
                    stopped = task in self._cancelled
                    self._cancelled.discard(task)
                if returncode and not stopped:
                    self.log(f"进程退出码: {returncode}。请查看上方错误日志。", "ERROR")
                if finish_callback:
                    self.post(finish_callback, returncode)

        # A pending Popen must finish registering and stopping its child on close.
        try:
            Thread(target=worker, daemon=False).start()
        except RuntimeError as error:
            with self._lock:
                self._processes.pop(task)
                self._cancelled.discard(task)
            self.log(f"无法启动后台任务: {error}", "ERROR")
            if finish_callback:
                self.post(finish_callback, 1)

    def stop(self, task):
        with self._lock:
            if task not in self._processes or task in self._cancelled:
                return False
            process = self._processes[task]
            if process is not None and process.poll() is not None:
                return False
            self._cancelled.add(task)
        if process is not None:
            stop_process_tree(process)
        return True

    def shutdown(self):
        with self._lock:
            self._closed = True
            tasks = tuple(self._processes)
        for task in tasks:
            self.stop(task)
