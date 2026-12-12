"""Convert local VOC annotations to YOLO labels."""

from cli_support import use_utf8_output
from steel_defect.annotations import (
    CLASSES,
    IMAGE_SUFFIXES,
    SPLITS,
    convert_box,
    convert_xml_to_txt,
    main,
)

__all__ = [
    "use_utf8_output",
    "CLASSES",
    "IMAGE_SUFFIXES",
    "SPLITS",
    "convert_box",
    "convert_xml_to_txt",
    "main",
]

if __name__ == "__main__":
    use_utf8_output()
    raise SystemExit(main())
