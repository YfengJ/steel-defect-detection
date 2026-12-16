from pathlib import Path

from path_validation import (
    load_dataset_config,
    resolved_dataset_config_path,
    validate_dataset_config,
    validate_directory_source,
    validate_file_source,
    validate_model_path,
    validate_video_source,
)


def test_load_dataset_config_resolves_root_from_yaml_location(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "dataset.yaml"
    config.write_text(
        "path: ../data\ntrain: images/train\nval: images/val\n",
        encoding="utf-8",
    )

    loaded = load_dataset_config(config)

    assert loaded["path"] == str((tmp_path / "data").resolve())


def test_load_dataset_config_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    config = tmp_path / "dataset.yaml"
    config.write_text("- images/train\n", encoding="utf-8")

    try:
        load_dataset_config(config)
    except ValueError as exc:
        assert "top-level mapping" in str(exc)
    else:
        raise AssertionError("Expected a ValueError for a non-mapping dataset YAML")


def test_resolved_dataset_config_path_is_temporary_and_absolute(tmp_path: Path) -> None:
    config = tmp_path / "dataset.yaml"
    config.write_text(
        "path: data\ntrain: images/train\nval: images/val\n",
        encoding="utf-8",
    )

    with resolved_dataset_config_path(config) as resolved_path:
        loaded = load_dataset_config(resolved_path)
        assert loaded["path"] == str((tmp_path / "data").resolve())
        assert resolved_path.is_file()

    assert not resolved_path.exists()


def test_validate_model_path_reports_missing_weight(tmp_path: Path) -> None:
    message = validate_model_path(tmp_path / "missing.pt")

    assert message is not None
    assert "模型权重" in message
    assert "本地" in message


def test_validate_model_path_reports_empty_value() -> None:
    message = validate_model_path("")

    assert message is not None
    assert "模型权重" in message


def test_validate_model_path_accepts_existing_file(tmp_path: Path) -> None:
    model = tmp_path / "best.pt"
    model.touch()

    assert validate_model_path(model) is None


def test_validate_file_source_accepts_existing_file(tmp_path: Path) -> None:
    image = tmp_path / "sample.jpg"
    image.touch()

    assert validate_file_source(image, "图片") is None


def test_validate_file_source_reports_missing_file(tmp_path: Path) -> None:
    message = validate_file_source(tmp_path / "missing.jpg", "图片")

    assert message is not None
    assert "图片" in message


def test_validate_directory_source_accepts_existing_directory(tmp_path: Path) -> None:
    assert validate_directory_source(tmp_path, "图片目录") is None


def test_empty_directory_input_does_not_select_working_directory():
    assert validate_directory_source("") is not None


def test_local_dataset_resolution_excludes_download_hook(tmp_path):
    config = tmp_path / "dataset.yaml"
    config.write_text("path: .\ndownload: ignored\n", encoding="utf-8")
    with resolved_dataset_config_path(config) as resolved:
        assert "download" not in load_dataset_config(resolved)
    assert load_dataset_config(config)["download"] == "ignored"


def test_validate_directory_source_reports_missing_directory(tmp_path: Path) -> None:
    message = validate_directory_source(tmp_path / "missing", "图片目录")

    assert message is not None
    assert "图片目录" in message


def test_validate_video_source_accepts_camera_index() -> None:
    assert validate_video_source("0") is None


def test_validate_video_source_reports_missing_file(tmp_path: Path) -> None:
    message = validate_video_source(tmp_path / "missing.mp4")

    assert message is not None
    assert "视频源" in message


def test_validate_dataset_config_reports_missing_file(tmp_path: Path) -> None:
    message = validate_dataset_config(tmp_path / "missing.yaml")

    assert message is not None
    assert "数据集配置" in message


def test_validate_dataset_config_reports_malformed_yaml(tmp_path: Path) -> None:
    config = tmp_path / "dataset.yaml"
    config.write_text("path: [\n", encoding="utf-8")

    message = validate_dataset_config(config)

    assert message is not None
    assert "无法读取数据集配置" in message


def test_validate_dataset_config_reports_missing_split(tmp_path: Path) -> None:
    config = tmp_path / "dataset.yaml"
    config.write_text("path: dataset\ntrain: images/train\n", encoding="utf-8")

    message = validate_dataset_config(config)

    assert message is not None
    assert "val" in message


def test_validate_dataset_config_reports_missing_images(tmp_path: Path) -> None:
    config = tmp_path / "dataset.yaml"
    config.write_text(
        "path: dataset\ntrain: images/train\nval: images/val\n",
        encoding="utf-8",
    )

    message = validate_dataset_config(config)

    assert message is not None
    assert "图像路径" in message
    assert "train" in message


def test_validate_dataset_config_reports_missing_labels(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    (dataset_root / "images" / "train").mkdir(parents=True)
    (dataset_root / "images" / "val").mkdir(parents=True)
    config = tmp_path / "dataset.yaml"
    config.write_text(
        "path: dataset\ntrain: images/train\nval: images/val\n",
        encoding="utf-8",
    )

    message = validate_dataset_config(config)

    assert message is not None
    assert "标签目录" in message
    assert "train" in message


def test_validate_dataset_config_accepts_complete_layout(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    for split in ("train", "val"):
        (dataset_root / "images" / split).mkdir(parents=True)
        (dataset_root / "labels" / split).mkdir(parents=True)
    config = tmp_path / "dataset.yaml"
    config.write_text(
        "path: dataset\ntrain: images/train\nval: images/val\n",
        encoding="utf-8",
    )

    assert validate_dataset_config(config) is None


def test_evaluation_checks_selected_split_without_training_images(tmp_path):
    config = tmp_path / "dataset.yaml"
    config.write_text("train: images/train\nval: images/val\ntest: images/test\n", encoding="utf-8")
    for directory in ("images/val", "labels/val", "images/test"):
        (tmp_path / directory).mkdir(parents=True)
    assert validate_dataset_config(config, split="val") is None
    assert "test" in validate_dataset_config(config, split="test")
    (tmp_path / "labels/test").mkdir()
    assert validate_dataset_config(config, split="test") is None
    assert "train" in validate_dataset_config(config)
