"""Command-line entry point for val."""

from steel_defect.cli import val_main as main, parse_val_args as parse_args, use_utf8_output
from steel_defect.results import metrics_summary

__all__ = ["main", "parse_args", "metrics_summary"]

if __name__ == "__main__":
    use_utf8_output()
    main()
