"""NEU-DET class IDs in dataset.yaml order, shared by VOC conversion and reporting."""

DEFECT_CLASSES = (
    ("crazing", "龟裂"),
    ("inclusion", "夹杂"),
    ("patches", "斑块"),
    ("pitted_surface", "麻点"),
    ("rolled-in_scale", "氧化铁皮"),
    ("scratches", "划痕"),
)

CLASSES = [name for name, _ in DEFECT_CLASSES]
CLASS_MAP = {index: label for index, (_, label) in enumerate(DEFECT_CLASSES)}
IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
