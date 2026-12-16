"""Contracts between streaming inference, saved reports and the desktop."""

import csv
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from steel_defect import workflows
from steel_defect.classes import display_name
from steel_defect.reports import (
    PREDICTIONS,
    export_batch_csv,
    read_metrics,
    read_predictions,
    save_metrics,
    save_predictions,
)


def _prediction(directory, name, label=None):
    (directory / name).touch()
    boxes = Mock()
    boxes.cpu.return_value = SimpleNamespace(
        cls=np.array([0] if label else []),
        xywhn=np.array([[0.5, 0.2, 0.1, 0.3]] if label else []),
        conf=np.array([0.85] if label else []),
    )
    return SimpleNamespace(path=f"input/{name}", boxes=boxes, names={0: label})


def _predictor(directory):
    return SimpleNamespace(save_dir=directory, dataset=SimpleNamespace(mode="image"))


def test_report_preserves_model_names_and_zero_detections(tmp_path):
    results = [
        _prediction(tmp_path, "one.png", "scratches"),
        _prediction(tmp_path, "custom.bmp", "laser_mark"),
        _prediction(tmp_path, "clean.jpg"),
    ]
    save_predictions(iter(results), _predictor(tmp_path))
    report = tmp_path / PREDICTIONS
    rows = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    assert [row["name"] for row in rows] == ["one.png", "custom.bmp", "clean.jpg"]
    assert rows[0]["detections"][0]["name"] == "scratches"
    assert rows[2]["detections"] == []
    batch = read_predictions(tmp_path)
    assert (batch.image_count, batch.defect_images) == (3, 2)
    assert batch.class_counts == {"划痕": 1, "laser_mark": 1}
    assert display_name("laser_mark", bilingual=True) == "laser_mark"
    assert display_name("scratches", bilingual=True) == "scratches（划痕）"


def test_partial_prediction_is_never_published(tmp_path):
    def broken_stream():
        yield _prediction(tmp_path, "first.png")
        raise OSError("interrupted")

    with pytest.raises(OSError, match="interrupted"):
        save_predictions(broken_stream(), _predictor(tmp_path))
    assert list(tmp_path.iterdir()) == [tmp_path / "first.png"]


def test_unwritten_image_is_an_error(tmp_path):
    image = _prediction(tmp_path, "missing.png")
    (tmp_path / "missing.png").unlink()
    with pytest.raises(OSError, match="missing.png"):
        save_predictions([image], _predictor(tmp_path))
    assert not (tmp_path / PREDICTIONS).exists()


def test_duplicate_label_targets_are_rejected_before_loading_model(tmp_path, monkeypatch):
    (tmp_path / "plate.png").touch()
    (tmp_path / "plate.jpg").touch()
    load = Mock()
    monkeypatch.setattr(workflows, "load_model", load)
    with pytest.raises(ValueError, match="plate.txt"):
        workflows.predict(model="unused.pt", source=str(tmp_path), project=tmp_path, name="check")
    load.assert_not_called()


def test_csv_handles_quotes_unicode_and_spreadsheet_formulas(tmp_path):
    images = [
        _prediction(tmp_path, "=1+1.png", " @label"),
        _prediction(tmp_path, "钢板,2.jpg", "scratches"),
        _prediction(tmp_path, "clean.png"),
    ]
    save_predictions(images, _predictor(tmp_path))
    report = tmp_path / "inspection.csv"
    export_batch_csv(report, read_predictions(tmp_path))
    with report.open(encoding="utf-8-sig", newline="") as handle:
        assert list(csv.reader(handle)) == [
            ["filename", "detections", "top_class", "max_confidence"],
            ["'=1+1.png", "1", "' @label", "0.85"],
            ["钢板,2.jpg", "1", "划痕", "0.85"],
            ["clean.png", "0", "", ""],
        ]


def test_metrics_write_failure_preserves_previous_report(tmp_path):
    save_metrics(tmp_path, {"map": 0.5})
    with pytest.raises(ValueError):
        save_metrics(tmp_path, {"map": float("nan")})
    assert json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8")) == {"map": 0.5}


@pytest.mark.parametrize("payload", ["{}", "[]", '{"classes":[],"precision":NaN}', '{"classes":null}'])
def test_invalid_evaluation_report_rejected(tmp_path, payload):
    (tmp_path / "metrics.json").write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        read_metrics(tmp_path)
