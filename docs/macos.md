# macOS and Apple Silicon

## v0.1.3 Reproduction Environment

The maintainer verified a one-epoch smoke run and a complete 50-epoch YOLOv8s
training and validation run with the following local environment:

| Component | Value |
| --- | --- |
| Hardware | Apple M5 |
| Operating system | macOS 26.5.2 arm64 |
| Python | 3.11.15 |
| PyTorch | 2.5.1 |
| TorchVision | 0.20.1 |
| NumPy | 2.3.5 |
| Ultralytics | Vendored 8.0.182 |

Command:

```bash
python train.py \
  --model yolov8s.pt \
  --data dataset.yaml \
  --epochs 50 \
  --batch 16 \
  --imgsz 640 \
  --device mps
```

This validates one machine, dataset layout, and dependency set. It does not
guarantee that every model, augmentation, or PyTorch operator supports MPS.
Rerun with `--device cpu` when an operation is unavailable.

The 50-epoch run completed in 3.051 hours. Independent CPU validation of the
local best weight produced mAP50 0.7637 and mAP50-95 0.4455. See the
[baseline experiment log](experiments/yolov8s-neu-det-baseline.md) for all
metrics and limitations.

This project was originally developed in a Windows CUDA environment. On macOS, especially Apple Silicon, use CPU or PyTorch MPS instead of CUDA.

## Recommended Environment

- macOS 12.3 or newer for MPS.
- Apple Silicon Python, not a Rosetta x86 Python, when using MPS.
- Python 3.10 is recommended because the CI workflow uses Python 3.10.
- A local virtual environment.

Official references:

- PyTorch local installation: https://docs.pytorch.org/get-started/locally/
- PyTorch MPS backend: https://docs.pytorch.org/docs/stable/notes/mps.html

## Setup

```bash
git clone https://github.com/YfengJ/steel-defect-detection.git
cd steel-defect-detection

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `python3.10` is not available, install Python 3.10 with Homebrew or pyenv first.

## Check MPS Availability

```bash
python - <<'PY'
import platform
import torch

print("machine:", platform.machine())
print("torch:", torch.__version__)
print("mps built:", torch.backends.mps.is_built())
print("mps available:", torch.backends.mps.is_available())
PY
```

If `mps available` is `False`, use `--device cpu`.

## Local MPS Smoke Check

The following local smoke check was run on Apple Silicon (`arm64`) on
2026-07-10 using a fresh Python 3.11 virtual environment:

```text
python: 3.11.15
torch: 2.5.1
torchvision: 0.20.1
mps built: True
mps available: True
mps tensor smoke: [[2.0, 2.0], [2.0, 2.0]]
vendored ultralytics: 8.0.182
image inference device: mps
image inference result: passed
```

The inference check used a trusted official `yolov8n.pt`, an existing repository
screenshot as input, and output paths under `/tmp`. The temporary weight and
generated results were not committed. This confirms model loading and one image
prediction on MPS; it is not a training benchmark, and other models or operators
may still require CPU fallback.

### Application workflow check (2026-12-13)

On an Apple M5 with Python 3.11.15 and PyTorch 2.5.1, the refactored workflows
completed one epoch on MPS with `yolov8n.yaml`, two synthetic 64 px images per
split, batch 2 and no data loader workers. The generated checkpoint was
reloaded for validation, folder prediction (two output images) and video export
(two frames decoded successfully). Inputs, outputs and weights were temporary.
This checks execution only. See the baseline above for NEU-DET metrics.

All four model commands accept `--device mps`. If the backend is unavailable,
the CLI reports an error and suggests `--device cpu`.

The vendored Ultralytics 8.0.182 loader is not compatible with the
`torch.load(weights_only=True)` default introduced in PyTorch 2.6. The project
therefore caps PyTorch below 2.6 and TorchVision below 0.21. Do not remove those
bounds without model-loading tests across supported platforms.

## Prepare Dataset and Weights

The repository does not include NEU-DET images, labels, or trained model weights. See [dataset.md](dataset.md) for the expected layout.

Recommended local paths:

```text
datasets/NEU-DET/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Download YOLOv8 pretrained weights yourself, for example `yolov8n.pt`, or place your own trained `best.pt` under a local path such as `weights/`.

## Train on Apple Silicon

```bash
python train.py --model yolov8n.pt --data dataset.yaml --epochs 50 --batch 8 --device mps
```

If training is unstable or an operation is not implemented on MPS, fall back to CPU:

```bash
python train.py --model yolov8n.pt --data dataset.yaml --epochs 5 --batch 4 --device cpu
```

## Validate and Predict

```bash
python val.py --model runs/detect/train_result/weights/best.pt --data dataset.yaml
python predict.py \
  --model runs/detect/train_result/weights/best.pt \
  --source path/to/image.jpg \
  --device mps
```

For a complete first inference walkthrough, see
[sample_inference.md](sample_inference.md).

## Launch GUI

```bash
python ui.py
```

The GUI uses PingFang SC on macOS and offers `mps` in every device picker
when PyTorch reports MPS support. If Tkinter or fonts behave differently on
your machine, start with command-line training and prediction first, then open
the GUI after the environment is confirmed. The GUI checks the selected model,
dataset, image, folder and video paths before starting work.
