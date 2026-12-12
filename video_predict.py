"""Command-line entry point for video."""

from steel_defect.cli import video_main as main, parse_video_args as parse_args, use_utf8_output
from steel_defect.video import FONT_CANDIDATES, VideoPredictor, load_font

__all__ = ["main", "parse_args", "VideoPredictor", "load_font", "FONT_CANDIDATES"]

if __name__ == "__main__":
    use_utf8_output()
    main()
