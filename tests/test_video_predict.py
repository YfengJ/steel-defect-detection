import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import pytest

from video_predict import VideoPredictor, main


@pytest.fixture
def video_runtime(monkeypatch):
    model = Mock(return_value=[])
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Mock(return_value=model)))
    capture = Mock()
    capture.isOpened.return_value = True
    capture.get.side_effect = [64, 64, 25]
    capture.read.side_effect = [(True, object()), (False, None)]
    writer = Mock()
    writer.isOpened.return_value = True
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))
    monkeypatch.setattr(cv2, "VideoWriter", Mock(return_value=writer))
    return capture, writer, model


def test_unopened_source_is_an_error_and_releases_capture(video_runtime):
    capture, writer, _ = video_runtime
    capture.isOpened.return_value = False
    with pytest.raises(ValueError, match="无法打开视频源"):
        VideoPredictor.run("local.pt", "missing.mp4")
    capture.release.assert_called_once()
    writer.release.assert_not_called()


def test_unopened_writer_is_an_error_and_releases_resources(video_runtime):
    capture, writer, _ = video_runtime
    writer.isOpened.return_value = False
    with pytest.raises(OSError, match="无法创建输出视频"):
        VideoPredictor.run("local.pt", "input.mp4", "missing/output.mp4")
    capture.release.assert_called_once()
    writer.release.assert_called_once()


def test_inference_failure_releases_resources(video_runtime):
    capture, writer, model = video_runtime
    model.side_effect = RuntimeError("inference failed")
    with pytest.raises(RuntimeError, match="inference failed"):
        VideoPredictor.run("local.pt", "input.mp4")
    capture.release.assert_called_once()
    writer.release.assert_called_once()


@pytest.mark.parametrize("fps", [float("nan"), float("inf"), -1, 0])
def test_invalid_fps_uses_fallback(video_runtime, fps):
    capture, writer, _ = video_runtime
    capture.get.side_effect = [64, 64, fps]
    VideoPredictor.run("local.pt", "input.mp4")
    assert cv2.VideoWriter.call_args.args[2] == 25
    writer.release.assert_called_once()
    capture.release.assert_called_once()


def test_invalid_dimensions_are_rejected(video_runtime):
    capture, _, _ = video_runtime
    capture.get.side_effect = [0, 64, 25]
    with pytest.raises(ValueError, match="视频尺寸无效"):
        VideoPredictor.run("local.pt", "input.mp4")
    capture.release.assert_called_once()


def test_cli_exits_unsuccessfully_on_video_failure(monkeypatch):
    monkeypatch.setattr(VideoPredictor, "run", Mock(side_effect=OSError("writer failed")))
    with pytest.raises(SystemExit) as error:
        main(["local.pt", "bad.mp4"])
    assert error.value.code == 1


def test_empty_source_leaves_output_untouched(video_runtime):
    capture, _, _ = video_runtime
    capture.read.side_effect = [(False, None)]
    with pytest.raises(ValueError, match="首帧"):
        VideoPredictor.run("local.pt", "empty.mp4")
    cv2.VideoWriter.assert_not_called()
    capture.release.assert_called_once()


def test_input_cannot_be_overwritten(video_runtime, tmp_path):
    video = tmp_path / "source.mp4"
    with pytest.raises(ValueError, match="相同"):
        VideoPredictor.run("local.pt", video, video)
    cv2.VideoWriter.assert_not_called()


def test_video_cli_forwards_device(video_runtime):
    _, _, model = video_runtime
    main(["local.pt", "input.mp4", "--device", "cpu"])
    assert model.call_args.kwargs["device"] == "cpu"


def test_labels_are_drawn_with_one_color_conversion_per_frame(video_runtime, monkeypatch):
    import numpy as np

    capture, writer, model = video_runtime
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    capture.read.side_effect = [(True, frame), (False, None)]
    boxes = [
        SimpleNamespace(xyxy=[[0, 0, 10, 10]], cls=[0], conf=[0.9]),
        SimpleNamespace(xyxy=[[20, 20, 40, 40]], cls=[0], conf=[0.8]),
    ]
    model.return_value = [SimpleNamespace(boxes=boxes)]
    model.names = {0: "crazing"}
    convert = Mock(side_effect=lambda image, code: image)
    monkeypatch.setattr(cv2, "cvtColor", convert)

    VideoPredictor.run("local.pt", "input.mp4", conf=0.4)

    assert model.call_args.kwargs["conf"] == 0.4
    assert convert.call_count == 2
    writer.write.assert_called_once()
