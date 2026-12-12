"""Video sources shared by the GUI and command-line exporter."""

import math
from contextlib import contextmanager
from pathlib import Path

from .runtime import is_windows
from .workflows import device_options, load_model


def video_source(value: object) -> int | str:
    """Camera index for digit strings ("0"), otherwise the path as given."""
    text = str(value).strip()
    return int(text) if text.isdecimal() else text


def open_video_capture(value: object, platform: str | None = None):
    """Open a file or camera; Windows cameras use DirectShow, which opens far faster than MSMF."""
    import cv2

    source = video_source(value)
    if isinstance(source, int) and is_windows(platform):
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(source)


@contextmanager
def video_capture(source):
    capture = open_video_capture(source)
    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开视频源: {source}。请检查文件或摄像头权限。")
        yield capture
    finally:
        capture.release()


# 中文字体候选（Windows / macOS / Linux），找不到时回退到 PIL 默认字体
FONT_CANDIDATES = (
    "simhei.ttf",
    "msyh.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def load_font(size=20):
    from PIL import ImageFont

    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    print("⚠️ 未找到中文字体，使用系统默认字体")
    return ImageFont.load_default()


def draw_detections(frame, results, names, font):
    """Draw all boxes before converting to PIL once for the text labels."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    labels = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            labels.append((x1, y1, f"{names[cls_id]} {score:.2f}"))

    if labels:
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        for x1, y1, label in labels:
            text_w, text_h = draw.textbbox((0, 0), label, font=font)[2:]
            # 目标贴近画面顶部时把标签放到框内，防止文字被裁掉
            top = y1 - text_h if y1 >= text_h else y1
            draw.rectangle([x1, top, x1 + text_w, top + text_h], fill=(0, 255, 0))
            draw.text((x1, top), label, font=font, fill=(0, 0, 0))
        frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return frame


class VideoPredictor:
    @staticmethod
    def run(model_path, source, output_path="output.mp4", conf=0.25, device=None):
        import cv2

        if not isinstance(video_source(source), int) and "://" not in str(source):
            original, output = Path(source), Path(output_path)
            if original.resolve() == output.resolve() or (
                original.is_file() and output.is_file() and original.samefile(output)
            ):
                raise ValueError("输出视频不能与输入视频相同。")

        options = device_options(device)
        with video_capture(source) as cap:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            if not math.isfinite(fps) or fps <= 0:
                fps = 25
            if width <= 0 or height <= 0:
                raise ValueError(f"视频尺寸无效: {width}x{height}")

            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"无法读取视频首帧: {source}")
            model = load_model(model_path)
            font = load_font(20)
            writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            try:
                if not writer.isOpened():
                    raise OSError(f"无法创建输出视频: {output_path}。请检查目录、写入权限和视频编码支持。")

                print(f"开始处理视频，保存至: {output_path}")
                while ok:
                    results = model(frame, conf=conf, verbose=False, **options)
                    writer.write(draw_detections(frame, results, model.names, font))
                    ok, frame = cap.read()
            finally:
                writer.release()
        print("视频处理完成")
