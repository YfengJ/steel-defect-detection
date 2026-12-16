"""Run artifacts shared by the command line and the desktop app."""

from __future__ import annotations

import csv
import json
import math
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from .classes import display_name
from .results import BatchSummary, Detection, ImageResult

PREDICTIONS = "predictions.jsonl"


@contextmanager
def _write_report(path: Path, *, encoding="utf-8"):
    """Never publish a partial report, including when a prediction stream fails."""
    temporary = NamedTemporaryFile(mode="w", dir=path.parent, encoding=encoding, newline="", delete=False)
    try:
        with temporary:
            yield temporary
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def save_metrics(directory: Path, summary: dict) -> None:
    """Save the same payload the CLI emits on the METRICS_JSON line."""
    path = Path(directory) / "metrics.json"
    with _write_report(path) as output:
        json.dump(summary, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def read_metrics(directory: Path) -> dict:
    """Display a successful evaluation only when it produced a complete report."""
    summary = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or not isinstance(summary.get("classes"), list):
        raise ValueError("验证报告格式错误。")
    for row in [summary, *summary["classes"]]:
        if not isinstance(row, dict) or (row is not summary and not isinstance(row.get("name"), str)):
            raise ValueError("验证报告缺少类别名称。")
        for key in ("precision", "recall", "map50", "map"):
            if not math.isfinite(row[key]):
                raise ValueError(f"验证指标无效：{key}")
    return summary


def _image_result(result) -> ImageResult:
    """Copy only detection data, not pixels or accelerator tensors."""
    boxes = result.boxes.cpu()
    detections = []
    for cls, xywh, conf in zip(boxes.cls.tolist(), boxes.xywhn.tolist(), boxes.conf.tolist(), strict=True):
        index = int(cls)
        detections.append(Detection(index, result.names[index], *xywh, conf))
    return ImageResult(Path(result.path).name, detections)


def save_predictions(results, predictor) -> Path:
    """Exhaust YOLO's stream. Publish the image report only after successful completion."""
    directory = Path(predictor.save_dir).absolute()
    # The predictor creates its directory and configures dataset.mode on first iteration.
    with ExitStack() as stack:
        output = None
        for result in results:
            if predictor.dataset.mode != "image":
                continue
            image = _image_result(result)
            if not (directory / image.name).is_file():
                raise OSError(f"未能写入检测图片：{directory / image.name}。请检查磁盘和写入权限。")
            if output is None:
                output = stack.enter_context(_write_report(directory / PREDICTIONS))
            output.write(json.dumps(asdict(image), ensure_ascii=False, allow_nan=False) + "\n")
    return directory


def read_predictions(directory: Path) -> BatchSummary:
    """Read exactly the images processed, including those with zero detections."""
    images = []
    with (directory / PREDICTIONS).open(encoding="utf-8") as report:
        for line in report:
            row = json.loads(line)
            detections = []
            for item in row["detections"]:
                item["name"] = display_name(item["name"])
                detections.append(Detection(**item))
            images.append(ImageResult(row["name"], detections))
    if not images:
        raise ValueError("检测报告中没有图片。")
    return BatchSummary(image_count=len(images), images=images)


def _cell(text: str) -> str:
    """Keep filenames and model labels as text when opened in a spreadsheet."""
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def export_batch_csv(path: Path, summary: BatchSummary) -> None:
    with _write_report(path, encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["filename", "detections", "top_class", "max_confidence"])
        for image in summary.images:
            best = image.max_conf
            writer.writerow(
                [
                    _cell(image.name),
                    len(image.detections),
                    _cell(image.top_class) if image.detections else "",
                    "" if best is None else best,
                ]
            )
