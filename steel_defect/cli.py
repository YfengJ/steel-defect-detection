"""Shared arguments and console output for module commands and legacy scripts."""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import freeze_support

from .results import METRICS_PREFIX
from .runtime import parse_positive_int
from .video import VideoPredictor
from .workflows import predict, train, validate


def use_utf8_output() -> None:
    """Write stdout/stderr as UTF-8 so Chinese text and emoji never crash a script.

    On Windows, output redirected to a pipe or file defaults to the ANSI code page
    (GBK, cp1252 …), where characters such as "✅" raise UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)  # None under pythonw.exe
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def _positive(value):
    number = parse_positive_int(value)
    if number is None:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def _workers(value):
    number = parse_positive_int(value, allow_zero=True)
    if number is None:
        raise argparse.ArgumentTypeError("必须为非负整数")
    return number


def _batch(value):
    # The vendored trainer supports automatic batch sizing with -1.
    return -1 if value == "-1" else _positive(value)


def _confidence(value):
    conf = float(value)
    if not 0 <= conf <= 1:
        raise argparse.ArgumentTypeError("置信度阈值需在 0 到 1 之间")
    return conf


def _parser(description, *, prog=None, device=None):
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("--device", default=device, help="运行设备，例如 cpu、mps、cuda 或 CUDA 编号 0")
    return parser


def _add_output(parser, name):
    parser.add_argument("--project", default="runs/detect", help="保存根目录")
    parser.add_argument("--name", default=name, help="实验名称")


def _add_confidence(parser):
    parser.add_argument("--conf", type=_confidence, default=0.25, help="置信度阈值")


def parse_train_args(argv=None, *, prog=None):
    parser = _parser("Train a YOLOv8 steel surface defect detector.", prog=prog)
    parser.add_argument("--model", default="yolov8n.pt", help="预训练模型")
    parser.add_argument("--data", required=True, help="数据集 YAML 路径")
    parser.add_argument("--epochs", type=_positive, default=50, help="训练轮数")
    parser.add_argument("--batch", type=_batch, default=16, help="批大小，-1 自动选择")
    parser.add_argument("--imgsz", type=_positive, default=640, help="训练图片尺寸")
    parser.add_argument("--workers", type=_workers, default=2, help="数据加载进程数，Windows 报错时设为 0")
    _add_output(parser, "train_result")
    parser.add_argument("--exist-ok", action="store_true", help="复用已存在的实验目录（会覆盖旧权重）")
    return parser.parse_args(argv)


def parse_val_args(argv=None, *, prog=None):
    parser = _parser("Validate a trained YOLOv8 steel defect detection model.", prog=prog)
    parser.add_argument("--model", required=True, help="模型权重路径")
    parser.add_argument("--data", help="可选，覆盖模型中的 data 配置")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="验证划分")
    _add_output(parser, "val")
    return parser.parse_args(argv)


def parse_predict_args(argv=None, *, prog=None):
    parser = _parser("Run YOLOv8 prediction on an image, video, or folder.", prog=prog)
    parser.add_argument("--model", required=True, help="模型路径")
    parser.add_argument("--source", required=True, help="图片/视频源")
    _add_confidence(parser)
    _add_output(parser, "exp")
    parser.add_argument("--save", action="store_true", help="保存图片（默认已启用）")
    parser.add_argument("--save_txt", action="store_true", help="保存标签（默认已启用）")
    return parser.parse_args(argv)


def parse_video_args(argv=None, *, prog=None):
    parser = _parser("Run YOLOv8 inference on a video file or camera source.", prog=prog)
    parser.add_argument("model", help="模型权重路径，例如 runs/detect/train_result/weights/best.pt")
    parser.add_argument("source", help="视频路径或摄像头编号，例如 0")
    parser.add_argument("--output", default="output.mp4", help="输出视频路径")
    _add_confidence(parser)
    return parser.parse_args(argv)


def _run(action, message, **kwargs):
    try:
        return action(**kwargs)
    except Exception as error:
        print(f"{message}: {error}", file=sys.stderr)
        raise SystemExit(1) from error


def train_main(argv=None, *, prog=None):
    freeze_support()
    args = parse_train_args(argv, prog=prog)
    print(f"模型: {args.model} · 数据: {args.data} · 轮数: {args.epochs} · 设备: {args.device or 'auto'}")
    directory = _run(train, "训练中断", **vars(args))
    print(f"训练流程结束，模型保存路径: {directory}")


def val_main(argv=None, *, prog=None):
    freeze_support()
    args = parse_val_args(argv, prog=prog)
    summary = _run(validate, "验证出错", verbose=True, **vars(args))
    print("验证结果摘要")
    for label, key in (
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("mAP50-95", "map"),
        ("mAP50", "map50"),
        ("mAP75", "map75"),
    ):
        print(f"{label:<9}: {summary[key]:.4f}")
    if summary["classes"]:
        print("各类别 mAP50-95:")
        for item in summary["classes"]:
            print(f"  - {item['name']:<10}: {item['map']:.4f}")
    print(METRICS_PREFIX + json.dumps(summary, ensure_ascii=False))


def predict_main(argv=None, *, prog=None):
    args = parse_predict_args(argv, prog=prog)
    started = time.perf_counter()
    directory = _run(
        predict,
        "预测发生错误",
        model=args.model,
        source=args.source,
        project=args.project,
        name=args.name,
        device=args.device,
        conf=args.conf,
    )
    print(f"预测完成，耗时 {time.perf_counter() - started:.2f}s")
    print(f"结果已保存至: {directory}")


def video_main(argv=None, *, prog=None):
    args = parse_video_args(argv, prog=prog)
    _run(
        VideoPredictor.run,
        "视频处理错误",
        model_path=args.model,
        source=args.source,
        output_path=args.output,
        conf=args.conf,
        device=args.device,
    )


def demo_main(argv=None, *, prog=None):
    freeze_support()
    parser = _parser("Check the full workflow on synthetic images. Defaults to CPU.", device="cpu", prog=prog)
    parser.add_argument("--project", default="runs", help="演示输出根目录，每次生成独立子目录")
    args = parser.parse_args(argv)
    from .demo import run_demo

    print("Synthetic workflow check only. These metrics do not measure steel defect accuracy.")
    directory = _run(run_demo, "演示失败", **vars(args))
    print(f"Demo complete: {directory}")


def gui_main(argv=None, *, prog=None):
    argparse.ArgumentParser(prog=prog, description="Launch the desktop application.").parse_args(argv)
    from .desktop.app import main as launch

    launch()


def main(argv=None):
    """Route to the same parsers as train.py, val.py, predict.py and video_predict.py."""
    commands = {
        "demo": demo_main,
        "gui": gui_main,
        "train": train_main,
        "val": val_main,
        "predict": predict_main,
        "video": video_main,
    }
    parser = argparse.ArgumentParser(prog="python -m steel_defect", description="YOLOv8 steel surface defect detection")
    parser.add_argument("command", choices=commands, help="Run a command with --help for its options.")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    commands[args.command](args.args, prog=f"{parser.prog} {args.command}")
