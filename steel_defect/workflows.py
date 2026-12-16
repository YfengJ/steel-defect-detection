"""Application workflows. Model imports are deferred until a job actually runs."""

from __future__ import annotations

from pathlib import Path

from .reports import save_metrics, save_predictions
from .results import list_images, metrics_summary


def device_options(device: str | None) -> dict:
    """Omit auto selection and prevent silent CPU fallback for explicit MPS."""
    if not device:
        return {}
    if device.lower() in ("mps", "mps:0"):
        import torch

        mps = getattr(torch.backends, "mps", None)
        if not (mps and mps.is_available() and int(torch.__version__.split(".")[0]) >= 2):
            raise ValueError("MPS 不可用，请检查 macOS 和 PyTorch 版本，或改用 --device cpu。")
    return {"device": device}


def load_model(path):
    from ultralytics import YOLO

    return YOLO(str(path))


def train(*, model, data, device=None, **options) -> Path:
    """Return the actual experiment directory, including any YOLO-added suffix."""
    from .dataset import resolved_dataset_config_path, snapshot_training_data

    options.update(device_options(device))
    with resolved_dataset_config_path(data) as config:
        detector = load_model(model)
        detector.add_callback("on_pretrain_routine_start", snapshot_training_data)
        detector.train(data=str(config), **options)
        return Path(detector.trainer.save_dir)


def validate(*, model, data=None, split="val", device=None, **options) -> dict:
    options.update(device_options(device))
    detector = load_model(model)
    if data:
        from .dataset import resolved_dataset_config_path

        with resolved_dataset_config_path(data) as config:
            metrics = detector.val(data=str(config), split=split, **options)
    else:
        metrics = detector.val(split=split, **options)
    summary = metrics_summary(metrics.box, detector.names)
    save_metrics(metrics.save_dir, summary)
    return summary


def predict(*, model, source, project, name, conf=0.25, device=None, **options) -> Path:
    """Stream outputs to disk without retaining every decoded image or video frame."""
    if isinstance(source, (str, Path)) and Path(source).is_dir():
        stems = set()
        for image in list_images(Path(source)):
            stem = image.stem.casefold()
            if stem in stems:
                raise ValueError(f"图片同名会混写 YOLO 标签：{image.stem}.txt。请先修改文件名。")
            stems.add(stem)
    options.update(device_options(device))
    detector = load_model(model)
    # YOLO appends to existing txt files, so never reuse an old prediction run.
    results = detector.predict(
        source=source,
        project=project,
        name=name,
        conf=conf,
        stream=True,
        save=True,
        save_txt=True,
        save_conf=True,
        exist_ok=False,
        verbose=False,
        **options,
    )
    return save_predictions(results, detector.predictor)
