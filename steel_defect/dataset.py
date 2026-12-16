"""Local input checks and dataset path resolution shared by the CLI and GUI."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeAlias

import yaml

PathLike: TypeAlias = str | Path


def _path(value: PathLike) -> Path:
    return Path(value).expanduser()


def _resolve(base: Path, value: object) -> Path:
    path = _path(str(value))
    return path if path.is_absolute() else base / path


def load_dataset_config(value: PathLike) -> dict:
    """Load a dataset YAML with its root resolved relative to the YAML file."""
    config_path = _path(value).resolve()
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("Dataset YAML contains invalid syntax.") from exc
    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must contain a top-level mapping.")

    root = config.get("path") or "."
    if not isinstance(root, str):
        raise ValueError("Dataset 'path' must be a directory name.")
    dataset_root = _resolve(config_path.parent, root).resolve()
    resolved = dict(config)
    resolved["path"] = str(dataset_root)
    return resolved


@contextmanager
def resolved_dataset_config_path(value: PathLike) -> Iterator[Path]:
    """Yield a temporary YAML that is independent of Ultralytics settings."""
    config = load_dataset_config(value)
    # This application consumes local data only. Do not forward executable
    # download hooks from third-party YAML to the vendored dataset loader.
    config.pop("download", None)
    with TemporaryDirectory(prefix="steel-defect-dataset-") as temp_dir:
        resolved_path = Path(temp_dir) / "dataset.yaml"
        resolved_path.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        yield resolved_path


def snapshot_training_data(trainer) -> None:
    """Point args.yaml and subsequent checkpoints at this run's resolved YAML."""
    from ultralytics.utils import RANK, yaml_save

    if RANK not in (-1, 0):
        return

    # The trainer has now chosen the actual (possibly numbered) directory.
    # Preserve previous snapshots even when --exist-ok is explicitly requested.
    directory = Path(trainer.save_dir).resolve()
    content = Path(trainer.args.data).read_bytes()
    snapshot = directory / "dataset.yaml"
    index = 1
    while snapshot.exists():
        if snapshot.is_file() and snapshot.read_bytes() == content:
            break
        index += 1
        snapshot = directory / f"dataset{index}.yaml"
    else:
        snapshot.write_bytes(content)
    trainer.args.data = str(snapshot)
    yaml_save(directory / "args.yaml", vars(trainer.args).copy())


def _label_path(image_path: Path) -> Path | None:
    parts = list(image_path.parts)
    if "images" not in parts:
        return None
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts)


def validate_model_path(value: PathLike) -> str | None:
    path = _path(value)
    if not path.is_file():
        return f"找不到模型权重：{path}。请先在本地准备 .pt 权重文件。"
    return None


def validate_file_source(value: PathLike, label: str = "输入文件") -> str | None:
    path = _path(value)
    if not path.is_file():
        return f"找不到{label}：{path}。请重新选择本地文件。"
    return None


def validate_directory_source(value: PathLike, label: str = "输入目录") -> str | None:
    path = _path(value)
    if not str(value).strip() or not path.is_dir():
        return f"找不到{label}：{path}。请重新选择本地目录。"
    return None


def validate_video_source(value: PathLike) -> str | None:
    text = str(value).strip()
    if text.isdecimal():
        return None
    return validate_file_source(text, "视频源")


def validate_dataset_config(value: PathLike, *, split: str | None = None) -> str | None:
    """Check both training folders by default, or only the requested evaluation data."""
    config_path = _path(value)
    if not config_path.is_file():
        return f"找不到数据集配置：{config_path}。请先准备 dataset.yaml，并参考 docs/dataset.md。"

    try:
        config = load_dataset_config(config_path)
    except (OSError, UnicodeError, ValueError) as exc:
        return f"无法读取数据集配置：{config_path}（{exc.__class__.__name__}）。"

    dataset_root = Path(config["path"])

    # The vendored loader requires train/val keys and checks val even for test.
    keys = ("train", "val", "test") if split == "test" else ("train", "val")
    for key in keys:
        if not isinstance(config.get(key), str) or not config[key].strip():
            return f"数据集配置缺少有效的 {key} 路径：{config_path}。"

    for key in keys:
        if split and key == "train":
            continue
        image_path = _resolve(dataset_root, config[key])
        if not image_path.is_dir():
            return f"找不到 {key} 图像路径：{image_path}。请检查 dataset.yaml。"

        label_path = _label_path(image_path)
        if label_path is None:
            return f"无法推断 {key} 标签目录：{image_path}。请使用 images/<split> 与 labels/<split> 的目录结构。"
        if not label_path.is_dir():
            return f"找不到 {key} 标签目录：{label_path}。请先准备 YOLO 标签。"

    return None
