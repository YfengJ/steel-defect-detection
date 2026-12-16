"""Minimal CPU integration coverage for YOLO training, validation and prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from steel_defect.workflows import predict, train, validate


def _write_synthetic_dataset(root: Path) -> Path:
    dataset_root = root / "dataset"
    for split in ("train", "val"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        for index in range(2):
            pixels = np.full((64, 64, 3), 40 + index * 20, dtype=np.uint8)
            pixels[20:44, 18:46] = (190, 190, 190)
            Image.fromarray(pixels).save(image_dir / f"sample-{index}.png")
            (label_dir / f"sample-{index}.txt").write_text(
                "0 0.5 0.5 0.4375 0.375\n",
                encoding="utf-8",
            )

    config = root / "dataset.yaml"
    config.write_text(
        "\n".join(
            (
                "path: dataset",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: synthetic_defect",
                "",
            )
        ),
        encoding="utf-8",
    )
    return config


def test_cpu_training_validation_and_prediction_smoke(tmp_path: Path) -> None:
    config = _write_synthetic_dataset(tmp_path)
    output_root = tmp_path / "runs"
    options = dict(
        imgsz=64,
        batch=2,
        workers=0,
        device="cpu",
        project=str(output_root),
        plots=False,
        verbose=False,
    )
    directory = train(model="yolov8n.yaml", data=config, epochs=1, name="train-smoke", **options)
    assert directory == output_root / "train-smoke"
    best_weight = directory / "weights" / "best.pt"
    assert best_weight.is_file()

    snapshot = directory / "dataset.yaml"
    args = yaml.safe_load((directory / "args.yaml").read_text(encoding="utf-8"))
    assert Path(args["data"]) == snapshot.resolve()
    assert Path(yaml.safe_load(snapshot.read_text(encoding="utf-8"))["path"]) == (tmp_path / "dataset").resolve()
    config.unlink()
    summary = validate(model=best_weight, name="val-smoke", **options)
    assert (output_root / "val-smoke/metrics.json").is_file()
    assert 0 <= summary["map"] <= 1
    assert 0 <= summary["map50"] <= 1

    predictions = predict(
        model=best_weight,
        source=str(tmp_path / "dataset/images/val"),
        project=str(output_root),
        name="predict-smoke",
        device="cpu",
        imgsz=64,
    )
    assert predictions == output_root / "predict-smoke"
    assert sorted(p.name for p in predictions.glob("*.png")) == ["sample-0.png", "sample-1.png"]
