"""Run the application from a source checkout with python -m steel_defect."""

from .cli import main, use_utf8_output

if __name__ == "__main__":
    use_utf8_output()
    main()
