"""CPU coverage for the public synthetic workflow and its on-disk contract."""

import json
from pathlib import Path

import yaml

from steel_defect.demo import run_demo
from steel_defect.reports import read_predictions
from steel_defect.workflows import predict, validate


def test_cpu_training_validation_and_prediction_smoke(tmp_path: Path) -> None:
    root = run_demo(project=tmp_path / "runs")
    assert root.parent == (tmp_path / "runs").resolve()
    directory = root / "train"
    best_weight = directory / "weights" / "best.pt"
    assert best_weight.is_file()
    snapshot = directory / "dataset.yaml"
    args = yaml.safe_load((directory / "args.yaml").read_text(encoding="utf-8"))
    assert Path(args["data"]) == snapshot
    assert Path(yaml.safe_load(snapshot.read_text(encoding="utf-8"))["path"]) == root / "dataset"
    summary = json.loads((root / "val/metrics.json").read_text(encoding="utf-8"))
    assert 0 <= summary["map"] <= 1 and 0 <= summary["map50"] <= 1

    # Re-evaluate without the source config and ensure old runs are not reused.
    (root / "dataset.yaml").unlink()
    options = dict(model=best_weight, project=str(root), device="cpu", imgsz=64)
    validate(name="val", batch=2, workers=0, plots=False, verbose=False, **options)
    assert (root / "val2/metrics.json").is_file()

    predictions = root / "predict"
    assert sorted(p.name for p in predictions.glob("*.png")) == ["sample-0.png", "sample-1.png"]
    assert (predictions / "batch.csv").is_file()
    assert read_predictions(predictions).image_count == 2
    repeated = predict(name="predict", source=str(root / "dataset/images/val/sample-0.png"), **options)
    assert repeated == root / "predict2"
    assert read_predictions(repeated).image_count == 1
    assert read_predictions(predictions).image_count == 2
