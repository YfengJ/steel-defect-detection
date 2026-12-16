"""Translate desktop inputs into jobs and hand callbacks to the main thread."""

from __future__ import annotations

import queue
import time
from datetime import datetime
from pathlib import Path
from threading import Thread

import cv2
from PIL import Image

from ..dataset import (
    validate_dataset_config,
    validate_directory_source,
    validate_file_source,
    validate_model_path,
    validate_video_source,
)
from ..reports import read_predictions
from ..results import parse_metrics_line
from ..runtime import absolute_path, device_arg, parse_confidence, parse_positive_int, python_executable
from ..video import video_capture, video_source
from ..workflows import device_options, load_model
from .processes import ROOT, ProcessRunner

RUNS_DIR = ROOT / "runs" / "detect"
PYTHON = python_executable()


def _device_args(choice):
    device = device_arg(choice)
    return ["--device", device] if device else []


def _run_name(prefix):
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"


class TaskController:
    def __init__(self, view):
        self.view = view
        self.ui_queue = queue.Queue()
        self.processes = ProcessRunner(view.log, self._post)
        self.closing = False
        self._busy = set()
        self.training_active = False
        self._training_stopped = False
        self.validation_active = False
        self.video_loop_running = False
        self.video_worker_active = False
        self.video_frame_pending = False

    def _post(self, func, *args):
        if not self.closing:
            self.ui_queue.put((func, args))

    def drain_callbacks(self):
        while not self.closing:
            try:
                func, args = self.ui_queue.get_nowait()
            except queue.Empty:
                return
            try:
                func(*args)
            except Exception as error:
                self.view.log(f"界面更新失败: {error}", "ERROR")

    def shutdown(self):
        self.closing = True
        self.video_loop_running = False
        self.processes.shutdown()

    def stop_training(self):
        if self.processes.stop("train"):
            self._training_stopped = True
            self.view.log("正在停止任务…", "WARNING")

    def _task_failed(self, message):
        self.view.update_status(message, "danger")
        self.view.show_log(True)

    # --- 训练逻辑 ---
    def start_training(self):
        if self.training_active:
            self.view.log("训练正在进行中，请等待当前任务结束", "WARNING")
            return
        epochs = parse_positive_int(self.view.train_epochs.get())
        imgsz = parse_positive_int(self.view.train_imgsz.get())
        batch = parse_positive_int(self.view.train_batch.get())
        workers = parse_positive_int(self.view.train_workers.get(), allow_zero=True)
        for message in (
            validate_model_path(self.view.train_model.get()),
            validate_dataset_config(self.view.train_data.get()),
            None if epochs else "训练轮数需为正整数。",
            None if imgsz else "图像尺寸需为正整数。",
            None if batch else "批大小需为正整数。",
            None if workers is not None else "数据加载进程需为 0 或正整数。",
        ):
            if message:
                self.view.show_validation_error(message)
                return
        self.training_active = True
        run_name = _run_name("train")
        run_dir = RUNS_DIR / run_name
        cmd = [
            PYTHON,
            str(ROOT / "train.py"),
            "--model",
            absolute_path(self.view.train_model.get()),
            "--data",
            absolute_path(self.view.train_data.get()),
            "--epochs",
            str(epochs),
            "--batch",
            str(batch),
            "--imgsz",
            str(imgsz),
            "--workers",
            str(workers),
            "--project",
            str(RUNS_DIR),
            "--name",
            run_name,
        ]
        cmd += _device_args(self.view.train_device.get())
        self.view.on_training_started(run_dir, epochs)
        self.view.update_status("训练进行中…", "primary")
        self.view.log("启动训练进程…", "SYSTEM")

        def on_finish(returncode):
            self.training_active = False
            stopped = self._training_stopped
            self._training_stopped = False
            self.view.on_training_finished(returncode, run_dir)
            if stopped:
                self.view.update_status("训练已停止", "warning")
                return
            if returncode:
                self._task_failed("训练失败，请查看日志")
                return
            self.view.update_status("训练完成", "success")
            self.view.show_toast("训练完成", f"权重已保存到 {run_dir / 'weights'}", bootstyle="success")

        self.processes.run(cmd, finish_callback=on_finish, task="train")

    # --- 验证逻辑 ---
    def start_validation(self):
        if self.validation_active:
            self.view.log("验证正在进行中，请等待当前任务结束", "WARNING")
            return
        for message in (
            validate_model_path(self.view.val_model.get()),
            validate_dataset_config(self.view.val_data.get(), split=self.view.val_split.get()),
        ):
            if message:
                self.view.show_validation_error(message)
                return

        self.validation_active = True
        self.view.on_validation_started()
        self.view.update_status("验证进行中…", "primary")
        cmd = [
            PYTHON,
            str(ROOT / "val.py"),
            "--model",
            absolute_path(self.view.val_model.get()),
            "--data",
            absolute_path(self.view.val_data.get()),
            "--split",
            self.view.val_split.get(),
        ]
        cmd += _device_args(self.view.val_device.get())

        def on_line(msg):
            metrics = parse_metrics_line(msg)
            if metrics is not None:
                self.view.show_validation_metrics(metrics)

        def on_val_finish(returncode):
            self.validation_active = False
            self.view.on_validation_finished(returncode)
            if returncode:
                self._task_failed("验证失败，请查看日志")
                return
            self.view.update_status("验证完成", "success")
            self.view.show_toast("验证完成", "指标已更新", bootstyle="success")

        self.processes.run(cmd, log_callback=on_line, finish_callback=on_val_finish, task="val")

    def start_prediction(self):
        view = self.view
        self._predict(
            "predict",
            view.predict_model.get(),
            view.predict_source.get(),
            view.predict_conf.get(),
            view.predict_device.get(),
        )

    def start_batch_prediction(self):
        view = self.view
        self._predict(
            "batch", view.batch_model.get(), view.batch_data.get(), view.batch_conf.get(), view.batch_device.get()
        )

    def _predict(self, task, model, source, confidence, device):
        if task in self._busy:
            return
        batch = task == "batch"
        conf = parse_confidence(confidence)
        error = validate_model_path(model)
        if not error:
            error = (
                validate_directory_source(source, "待检测图片目录")
                if batch
                else validate_file_source(source, "待检测图片")
            )
        if error or conf is None:
            self.view.show_validation_error(error or "置信度阈值需在 0 到 1 之间。")
            return

        # Capture all inputs now: the user can edit the form while inference runs.
        source = Path(absolute_path(source))
        run_dir = RUNS_DIR / _run_name("batch" if batch else "single")
        cmd = [
            PYTHON,
            str(ROOT / "predict.py"),
            "--model",
            absolute_path(model),
            "--source",
            str(source),
            "--conf",
            f"{conf:g}",
            "--name",
            run_dir.name,
            "--project",
            str(RUNS_DIR),
            *_device_args(device),
        ]
        title = "批量检测" if batch else "单图检测"
        self._busy.add(task)
        self.view.update_status(f"{title}进行中…", "primary")

        def on_finish(returncode):
            self._busy.discard(task)
            if returncode:
                self._task_failed(f"{title}失败，请查看日志")
                return
            try:
                report = read_predictions(run_dir)
                if batch:
                    self._batch_result(report, run_dir)
                else:
                    if len(report.images) != 1 or report.images[0].name != source.name:
                        raise ValueError("报告与所选图片不一致。")
                    self._image_result(report.images[0], run_dir)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.view.log(f"无法读取检测结果：{error}", "ERROR")
                self._task_failed(f"{title}报告不可用，请查看日志")

        self.processes.run(cmd, finish_callback=on_finish, task=task)

    def _image_result(self, result, save_dir):
        image = save_dir / result.name
        if not image.is_file():
            raise FileNotFoundError(f"未找到结果图片：{image}")
        detections = result.detections
        self.view.show_prediction_result(image, detections, save_dir)
        self.view.update_status(f"检测完成 · {len(detections)} 处缺陷", "success")
        self.view.show_toast("检测完成", f"发现 {len(detections)} 处缺陷", bootstyle="success")

    def _batch_result(self, summary, save_dir):
        self.view.show_batch_summary(summary, save_dir)
        self.view.update_status(f"批量检测完成 · {summary.image_count} 张图片", "success")
        self.view.show_toast("批量检测完成", f"{summary.defect_images} 张图片检出缺陷", bootstyle="success")

    def start_video_prediction(self):
        self.run_video_inference(self.view.video_source.get())

    def start_camera_prediction(self):
        self.run_video_inference(str(self.view.video_camera.get()).strip() or "0")

    def run_video_inference(self, source):
        if self.video_worker_active:
            return
        conf = parse_confidence(self.view.video_conf.get())
        model_path = self.view.video_model.get()
        error = validate_model_path(model_path) or validate_video_source(source)
        if error or conf is None:
            self.view.show_validation_error(error or "置信度阈值需在 0 到 1 之间。")
            return

        self.video_loop_running = True
        self.video_worker_active = True
        self.video_frame_pending = False
        self.view.on_video_started()
        self.view.update_status("视频推理进行中…", "primary")
        device = device_arg(self.view.video_device.get())
        if not isinstance(video_source(source), int):
            source = absolute_path(source)

        def worker():
            frames = 0
            error = None
            try:
                options = device_options(device)
                model = load_model(absolute_path(model_path))
                with video_capture(source) as cap:
                    started = time.perf_counter()
                    while self.video_loop_running and cap.isOpened():
                        ok, frame = cap.read()
                        if not ok:
                            break
                        result = model(frame, conf=conf, verbose=False, **options)[0]
                        frames += 1
                        if self.video_frame_pending:
                            continue
                        image = Image.fromarray(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))
                        stats = {
                            "fps": frames / max(time.perf_counter() - started, 1e-6),
                            "frames": frames,
                            "boxes": len(result.boxes),
                        }
                        self.video_frame_pending = True
                        self._post(self.show_video_frame, image, stats)
                    if not frames and self.video_loop_running:
                        raise ValueError(f"无法读取视频首帧: {source}")
            except Exception as exc:
                error = str(exc)
                self.view.log(f"视频流错误: {error}", "ERROR")
            finally:
                self.video_loop_running = False
                self._post(self._finish_video, error, frames)

        try:
            Thread(target=worker, daemon=True).start()
        except RuntimeError as error:
            self.video_loop_running = False
            self.view.log(f"无法启动视频任务: {error}", "ERROR")
            self._finish_video(str(error), 0)

    def _finish_video(self, error, frames):
        # Keep the start guard until all pending frame callbacks have run.
        self.video_worker_active = False
        self.view.on_video_finished(error)
        if error is not None:
            self._task_failed("视频检测失败，请查看日志")
        else:
            self.view.update_status(f"视频处理结束 · 共 {frames} 帧", "success")

    def show_video_frame(self, image, stats):
        self.video_frame_pending = False
        self.view.show_image_on_canvas(image, self.view.video_canvas, Image.Resampling.BILINEAR)
        self.view.update_video_stats(stats)

    def stop_video_prediction(self):
        if self.video_worker_active:
            self.video_loop_running = False
            self.view.video_status.configure(text="正在停止…")
