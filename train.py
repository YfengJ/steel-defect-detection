"""Command-line entry point for train."""

from steel_defect.cli import train_main as main, parse_train_args as parse_args, use_utf8_output

__all__ = ["main", "parse_args"]

if __name__ == "__main__":
    use_utf8_output()
    main()
