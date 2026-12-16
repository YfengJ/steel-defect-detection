"""Exercise production task callbacks without importing the Tk application."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from steel_defect import video
from steel_defect.desktop import processes, tasks
from steel_defect.reports import PREDICTIONS, save_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]


class ImmediateThread:
    def __init__(self, target, daemon):
        self.target = target

    def start(self):
        self.target()


@pytest.fixture
def gui(monkeypatch, tmp_path):
    monkeypatch.setattr(processes, "Thread", ImmediateThread)
    monkeypatch.setattr(tasks, "Thread", ImmediateThread)
    monkeypatch.setattr(tasks, "RUNS_DIR", tmp_path / "runs")
    for validator in (
        "validate_model_path",
        "validate_dataset_config",
        "validate_file_source",
        "validate_directory_source",
        "validate_video_source",
    ):
        monkeypatch.setattr(tasks, validator, Mock(return_value=None))
    return tasks.TaskController(Mock())


def _set_inputs(gui, value="placeholder"):
    for name in (
        "train_model",
        "train_data",
        "val_model",
        "val_data",
        "predict_model",
        "predict_source",
        "batch_model",
        "batch_data",
    ):
        setattr(gui.view, name, SimpleNamespace(get=lambda: value))
    for name, default in (
        ("train_imgsz", "640"),
        ("train_epochs", "3"),
        ("train_batch", "4"),
        ("train_workers", "0"),
        ("predict_conf", 0.25),
        ("batch_conf", 0.25),
        ("val_split", "val"),
        ("train_device", "自动"),
        ("val_device", "cpu"),
        ("predict_device", "自动"),
        ("batch_device", "自动"),
    ):
        setattr(gui.view, name, SimpleNamespace(get=lambda default=default: default))


@pytest.mark.parametrize("exit_code", [0, 7])
def test_subprocess_reports_exit_status_and_queues_ui_callbacks(gui, exit_code):
    log_callback = Mock()
    finish_callback = Mock()
    gui.processes.run(
        task="test",
        cmd=[sys.executable, "-c", f"print('first'); print('second'); exit({exit_code})"],
        log_callback=log_callback,
        finish_callback=finish_callback,
    )

    log_callback.assert_not_called()
    finish_callback.assert_not_called()
    gui.drain_callbacks()
    assert [call.args[0] for call in log_callback.call_args_list] == ["first", "second"]
    finish_callback.assert_called_once_with(exit_code)


def test_missing_executable_still_finishes(gui, tmp_path):
    finish_callback = Mock()
    gui.processes.run([str(tmp_path / "missing-executable")], task="test", finish_callback=finish_callback)
    gui.drain_callbacks()
    finish_callback.assert_called_once_with(1)


@pytest.mark.parametrize("task", ["training", "validation", "prediction", "batch_prediction"])
def test_failed_task_does_not_report_success(gui, task):
    _set_inputs(gui)
    gui.processes.run = Mock()

    getattr(gui, f"start_{task}")()
    gui.processes.run.call_args.kwargs["finish_callback"](1)

    assert gui.view.update_status.call_args.args[1] == "danger"
    gui.view.show_toast.assert_not_called()
    gui.view.show_log.assert_called_once_with(True)
    if task == "training":
        assert gui.view.on_training_finished.call_args.args[0] == 1
        assert gui.training_active is False


def test_video_open_failure_releases_capture_and_resets_state(gui, monkeypatch):
    capture = Mock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(video, "open_video_capture", Mock(return_value=capture))
    monkeypatch.setattr(tasks, "load_model", Mock())
    gui.video_loop_running = False
    gui.view.video_model = SimpleNamespace(get=lambda: "local.pt")
    gui.view.video_conf = SimpleNamespace(get=lambda: 0.25)
    gui.view.video_device = SimpleNamespace(get=lambda: "自动")

    gui.run_video_inference("1")

    assert gui.video_loop_running is False
    video.open_video_capture.assert_called_once_with("1")
    capture.release.assert_called_once()
    gui.drain_callbacks()
    assert gui.view.update_status.call_args.args[1] == "danger"


def test_active_video_does_not_start_another_worker(gui):
    gui.video_loop_running = True
    gui.video_worker_active = True
    gui.run_video_inference("0")
    gui.view.update_status.assert_not_called()


def test_stopping_video_does_not_start_another_worker(gui):
    gui.video_loop_running = False
    gui.video_worker_active = True
    gui.run_video_inference("0")
    gui.view.update_status.assert_not_called()


def test_video_inference_failure_releases_capture(gui, monkeypatch):
    capture = Mock()
    capture.isOpened.return_value = True
    capture.read.return_value = (True, object())
    model = Mock(side_effect=RuntimeError("device unavailable"))
    monkeypatch.setattr(video, "open_video_capture", Mock(return_value=capture))
    monkeypatch.setattr(tasks, "load_model", Mock(return_value=model))
    gui.video_loop_running = False
    gui.view.video_model = SimpleNamespace(get=lambda: "local.pt")
    gui.view.video_conf = SimpleNamespace(get=lambda: 0.25)
    gui.view.video_device = SimpleNamespace(get=lambda: "自动")

    gui.run_video_inference("input.mp4")

    assert gui.video_loop_running is False
    assert gui.video_worker_active is True
    capture.release.assert_called_once()
    gui.drain_callbacks()
    assert gui.video_worker_active is False
    assert gui.view.update_status.call_args.args[1] == "danger"


def test_subprocess_non_utf8_logs_do_not_skip_completion(gui):
    finish_callback = Mock()
    gui.processes.run(
        task="test",
        cmd=[sys.executable, "-c", "import os; os.write(1, bytes([255, 10]))"],
        finish_callback=finish_callback,
    )
    gui.drain_callbacks()
    finish_callback.assert_called_once_with(0)


@pytest.mark.parametrize(
    "task, script",
    [
        ("training", "train.py"),
        ("validation", "val.py"),
        ("prediction", "predict.py"),
        ("batch_prediction", "predict.py"),
    ],
)
def test_tasks_use_repository_scripts_independent_of_cwd(gui, task, script):
    _set_inputs(gui)
    gui.processes.run = Mock()

    getattr(gui, f"start_{task}")()

    cmd = gui.processes.run.call_args.args[0]
    assert cmd[1] == str(REPO_ROOT / script)
    if "--project" in cmd:
        assert Path(cmd[cmd.index("--project") + 1]).is_absolute()


@pytest.mark.parametrize("task", ["training", "validation"])
def test_long_running_task_cannot_start_twice(gui, task):
    _set_inputs(gui)
    gui.processes.run = Mock()

    getattr(gui, f"start_{task}")()
    getattr(gui, f"start_{task}")()
    assert gui.processes.run.call_count == 1

    gui.processes.run.call_args.kwargs["finish_callback"](0)
    getattr(gui, f"start_{task}")()
    assert gui.processes.run.call_count == 2


def test_prediction_report_finds_result_with_original_suffix(gui, tmp_path):
    runs_dir = tmp_path / "runs"
    _set_inputs(gui, str(tmp_path / "sample.bmp"))
    gui.processes.run = Mock()

    gui.start_prediction()
    cmd = gui.processes.run.call_args.args[0]
    save_dir = runs_dir / cmd[cmd.index("--name") + 1]
    save_dir.mkdir(parents=True)
    (save_dir / "sample.bmp").write_bytes(b"result")
    detection = dict(cls_id=5, name="crazing", x=0.5, y=0.5, w=0.1, h=0.1, conf=0.9)
    (save_dir / PREDICTIONS).write_text(json.dumps(dict(name="sample.bmp", detections=[detection])), encoding="utf-8")
    gui.processes.run.call_args.kwargs["finish_callback"](0)

    image_path, detections, reported_dir = gui.view.show_prediction_result.call_args.args
    assert image_path == save_dir / "sample.bmp"
    assert reported_dir == save_dir
    assert [(d.name, d.conf) for d in detections] == [("龟裂", 0.9)]
    assert gui.view.update_status.call_args.args[1] == "success"


def test_batch_without_detections_still_reports(gui, tmp_path):
    _set_inputs(gui)
    gui.processes.run = Mock()

    gui.start_batch_prediction()
    cmd = gui.processes.run.call_args.args[0]
    save_dir = tmp_path / "runs" / cmd[cmd.index("--name") + 1]
    save_dir.mkdir(parents=True)
    (save_dir / PREDICTIONS).write_text('{"name":"sample.jpg","detections":[]}\n', encoding="utf-8")
    gui.processes.run.call_args.kwargs["finish_callback"](0)

    summary, _output_dir = gui.view.show_batch_summary.call_args.args
    assert summary.total_defects == 0 and summary.image_count == 1
    assert gui.view.update_status.call_args.args[1] == "success"


def test_missing_report_is_not_reported_as_zero_detections(gui):
    _set_inputs(gui)
    gui.processes.run = Mock()
    gui.start_batch_prediction()
    gui.processes.run.call_args.kwargs["finish_callback"](0)
    gui.view.show_batch_summary.assert_not_called()
    gui.view.show_toast.assert_not_called()
    assert gui.view.update_status.call_args.args[1] == "danger"
    gui.start_batch_prediction()
    assert gui.processes.run.call_count == 2


def test_video_thread_failure_restores_controls(gui, monkeypatch):
    monkeypatch.setattr(tasks, "Thread", Mock(side_effect=RuntimeError("thread failed")))
    gui.view.video_model.get.return_value = "local.pt"
    gui.view.video_conf.get.return_value = 0.3
    gui.view.video_device.get.return_value = "cpu"
    gui.run_video_inference("0")
    assert not gui.video_worker_active and not gui.video_loop_running
    gui.view.on_video_finished.assert_called_once_with("thread failed")


def test_video_drops_frames_while_ui_is_busy(gui, monkeypatch):
    capture = Mock()
    capture.isOpened.return_value = True
    capture.read.side_effect = [(True, "frame-1"), (True, "frame-2"), (False, None)]
    result = Mock(boxes=[object(), object()])
    model = Mock(return_value=[result])
    monkeypatch.setattr(video, "open_video_capture", Mock(return_value=capture))
    monkeypatch.setattr(tasks, "cv2", SimpleNamespace(cvtColor=Mock(return_value="rgb"), COLOR_BGR2RGB=4))
    monkeypatch.setattr(
        tasks,
        "Image",
        SimpleNamespace(
            fromarray=Mock(return_value="pil"),
            Resampling=SimpleNamespace(BILINEAR="bilinear"),
        ),
    )
    monkeypatch.setattr(tasks, "load_model", Mock(return_value=model))
    gui.view.video_model = SimpleNamespace(get=lambda: "local.pt")
    gui.view.video_conf = SimpleNamespace(get=lambda: 0.4)
    gui.view.video_device = SimpleNamespace(get=lambda: "cpu")
    gui.view.video_canvas = object()
    gui.view.show_image_on_canvas = Mock()

    gui.run_video_inference("input.mp4")

    assert model.call_count == 2
    assert model.call_args.kwargs == {"conf": 0.4, "verbose": False, "device": "cpu"}
    result.plot.assert_called_once()
    gui.drain_callbacks()
    assert gui.video_frame_pending is False
    gui.view.show_image_on_canvas.assert_called_once_with("pil", gui.view.video_canvas, "bilinear")
    stats = gui.view.update_video_stats.call_args.args[0]
    assert stats["boxes"] == 2 and stats["frames"] == 1


def test_subprocess_runs_in_repository_root_with_unbuffered_output(gui, tmp_path):
    lines = []
    gui.processes.run(
        task="test",
        cmd=[
            sys.executable,
            "-c",
            "import os, sys; print(os.getcwd()); print(sys.flags.dont_write_bytecode, os.environ['PYTHONUNBUFFERED'])",
        ],
        log_callback=lines.append,
    )
    gui.drain_callbacks()
    assert Path(lines[0]).resolve() == REPO_ROOT
    assert lines[1].endswith("1")


def test_task_paths_are_absolute_and_options_forwarded(gui, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _set_inputs(gui, "relative/model.pt")
    gui.processes.run = Mock()

    gui.start_validation()

    cmd = gui.processes.run.call_args.args[0]
    assert cmd[cmd.index("--model") + 1] == str(tmp_path / "relative" / "model.pt")
    assert cmd[cmd.index("--split") + 1] == "val"
    assert cmd[cmd.index("--device") + 1] == "cpu"


def test_training_uses_unique_run_directory(gui):
    _set_inputs(gui)
    gui.processes.run = Mock()

    gui.start_training()

    cmd = gui.processes.run.call_args.args[0]
    name = cmd[cmd.index("--name") + 1]
    assert name.startswith("train_") and name != "train_result"
    assert cmd[cmd.index("--workers") + 1] == "0"
    assert "--device" not in cmd
    run_dir, epochs = gui.view.on_training_started.call_args.args
    assert run_dir.name == name and epochs == 3


@pytest.mark.parametrize(
    "field, value", [("train_epochs", "0"), ("train_batch", "x"), ("train_imgsz", "0"), ("train_workers", "-1")]
)
def test_training_rejects_invalid_numbers(gui, field, value):
    _set_inputs(gui)
    setattr(gui.view, field, SimpleNamespace(get=lambda: value))
    gui.processes.run = Mock()

    gui.start_training()

    gui.processes.run.assert_not_called()
    gui.view.show_validation_error.assert_called_once()
    assert gui.training_active is False


def test_stopped_training_reports_stop_instead_of_failure(gui):
    _set_inputs(gui)
    gui.processes.run = Mock()
    gui.processes.stop = Mock(return_value=True)
    gui.start_training()
    gui.stop_training()
    gui.processes.stop.assert_called_once_with("train")
    gui.processes.run.call_args.kwargs["finish_callback"](-15)

    assert gui.view.update_status.call_args.args[1] == "warning"
    gui.view.show_log.assert_not_called()
    assert not gui._training_stopped


def test_successful_validation_loads_metrics_from_the_run_directory(gui):
    _set_inputs(gui)
    gui.processes.run = Mock()
    gui.start_validation()

    cmd = gui.processes.run.call_args.args[0]
    directory = Path(cmd[cmd.index("--project") + 1]) / cmd[cmd.index("--name") + 1]
    directory.mkdir(parents=True)
    summary = dict(precision=0.7, recall=0.65, map50=0.6, map75=0.3, map=0.4, classes=[])
    save_metrics(directory, summary)
    gui.processes.run.call_args.kwargs["finish_callback"](0)

    gui.view.show_validation_metrics.assert_called_once_with(summary, directory)
    gui.view.on_validation_finished.assert_called_once_with(0)
    assert gui.view.update_status.call_args.args[1] == "success"


@pytest.mark.parametrize("task", ["training", "validation"])
def test_zero_exit_without_artifacts_is_not_success(gui, task):
    _set_inputs(gui)
    gui.processes.run = Mock()
    getattr(gui, f"start_{task}")()
    gui.processes.run.call_args.kwargs["finish_callback"](0)
    assert gui.view.update_status.call_args.args[1] == "danger"
    gui.view.show_toast.assert_not_called()
    assert not gui.validation_active and not gui.training_active


def test_post_is_ignored_after_close(gui):
    gui.shutdown()
    gui._post(print, "late")
    assert gui.ui_queue.empty()


def test_worker_updates_never_touch_tk_from_other_threads(gui):
    # Non-threaded Tcl builds silently drop after() calls made from worker threads.
    gui.view.master = SimpleNamespace(after=Mock())
    func = Mock()
    gui._post(func, 1)
    gui.view.master.after.assert_not_called()
    func.assert_not_called()
    gui.drain_callbacks()
    func.assert_called_once_with(1)


def test_cancel_before_worker_launch_never_starts_child(gui, monkeypatch):
    pending = Mock()
    monkeypatch.setattr(processes, "Thread", pending)
    popen = Mock()
    monkeypatch.setattr(processes.subprocess, "Popen", popen)
    _set_inputs(gui)

    gui.start_training()
    assert gui.processes.active
    gui.stop_training()
    pending.call_args.kwargs["target"]()
    gui.drain_callbacks()

    popen.assert_not_called()
    assert not gui.processes.active
    assert not gui.training_active
    assert gui.view.update_status.call_args.args[1] == "warning"


def test_close_during_process_creation_reaps_child_and_drops_callback(gui, monkeypatch):
    process = MagicMock()
    process.__enter__.return_value = process
    process.wait.return_value = -15

    def launch(*args, **kwargs):
        gui.shutdown()
        return process

    monkeypatch.setattr(processes.subprocess, "Popen", launch)
    stop = Mock()
    monkeypatch.setattr(processes, "stop_process_tree", stop)
    finished = Mock()
    gui.processes.run(["test"], task="train", finish_callback=finished)

    stop.assert_called_once_with(process)
    assert not gui.processes.active
    assert gui.ui_queue.empty()
    finished.assert_not_called()


def test_validation_checks_the_selected_test_split(gui):
    _set_inputs(gui)
    gui.view.val_split.get = lambda: "test"
    tasks.validate_dataset_config.return_value = "missing test"
    gui.processes.run = Mock()
    gui.start_validation()
    tasks.validate_dataset_config.assert_called_once_with("placeholder", split="test")
    gui.processes.run.assert_not_called()
    gui.view.show_validation_error.assert_called_once_with("missing test")


def test_worker_start_failure_allows_retry(gui, monkeypatch):
    thread = Mock()
    thread.return_value.start.side_effect = RuntimeError("cannot start thread")
    monkeypatch.setattr(processes, "Thread", thread)
    _set_inputs(gui)
    gui.start_training()
    gui.drain_callbacks()
    assert not gui.training_active
    assert not gui.processes.active
    assert gui.view.update_status.call_args.args[1] == "danger"
