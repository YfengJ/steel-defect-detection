"""Compatibility imports for local path and dataset checks."""

from steel_defect.dataset import (
    PathLike,
    load_dataset_config,
    resolved_dataset_config_path,
    validate_model_path,
    validate_file_source,
    validate_directory_source,
    validate_video_source,
    validate_dataset_config,
)

__all__ = [
    "PathLike",
    "load_dataset_config",
    "resolved_dataset_config_path",
    "validate_model_path",
    "validate_file_source",
    "validate_directory_source",
    "validate_video_source",
    "validate_dataset_config",
]
