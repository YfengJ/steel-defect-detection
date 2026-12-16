"""Small end-to-end workflow using only generated data and a model architecture."""

from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp

from .reports import export_batch_csv, read_predictions
from .workflows import predict, train, validate


def write_synthetic_dataset(root: Path) -> Path:
    """Use distinct images in the two splits and matching normalized YOLO boxes."""
    import numpy as np
    import yaml
    from PIL import Image

    rng = np.random.default_rng(42)
    for split, offset in (("train", 0), ("val", 4)):
        images = root / "dataset" / "images" / split
        labels = root / "dataset" / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for index in range(2):
            pixels = rng.integers(65, 110, size=(64, 64), dtype=np.uint8)
            x, y = 12 + 16 * index + offset, 10 + 20 * index
            pixels[y : y + 16, x : x + 20] = 190
            Image.fromarray(pixels).convert("RGB").save(images / f"sample-{index}.png")
            (labels / f"sample-{index}.txt").write_text(
                f"0 {(x + 10) / 64} {(y + 8) / 64} {20 / 64} {16 / 64}\n", encoding="utf-8"
            )

    config = root / "dataset.yaml"
    data = {"path": "dataset", "train": "images/train", "val": "images/val", "names": ["synthetic_defect"]}
    config.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return config


def run_demo(*, project: str | Path, device: str = "cpu") -> Path:
    """Run the same train, validate and predict workflows exercised in CI."""
    project = Path(project).expanduser().resolve()
    project.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="demo-", dir=project))
    print(f"Demo workspace: {root}", flush=True)
    config = write_synthetic_dataset(root)
    options = dict(imgsz=64, batch=2, workers=0, device=device, project=str(root), plots=False, verbose=False)
    training = train(model="yolov8n.yaml", data=config, epochs=1, name="train", **options)
    weight = training / "weights" / "best.pt"
    if not weight.is_file():
        raise FileNotFoundError(f"Training did not produce {weight}")
    validate(model=weight, name="val", **options)
    predictions = predict(
        model=weight,
        source=str(root / "dataset/images/val"),
        project=str(root),
        name="predict",
        device=device,
        imgsz=64,
    )
    summary = read_predictions(predictions)
    if summary.image_count != 2:
        raise ValueError(f"Expected two prediction images, received {summary.image_count}.")
    export_batch_csv(predictions / "batch.csv", summary)
    return root
