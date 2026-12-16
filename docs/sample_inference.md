# Sample Inference With Local Files

This workflow verifies image inference without adding a dataset, model weight,
or generated output to the repository. You provide both the weight and image
from trusted local sources.

## 1. Create The Environment

```bash
git clone https://github.com/YfengJ/steel-defect-detection.git
cd steel-defect-detection

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

Python 3.10 is the CI baseline. Python 3.11 is also used for the documented
Apple Silicon smoke check.

### Try it without a checkpoint

```bash
python -m steel_defect demo
```

The demo creates a fresh directory under `runs/`. Look for
`train/weights/best.pt`, `train/dataset.yaml`, `val/metrics.json`,
`predict/predictions.jsonl` and `predict/batch.csv`. Use `--project` to change the
parent directory. These generated files are local. The synthetic model is not
a trained steel detector. Use your own trusted weights for the steps below.

## 2. Prepare Trusted Local Inputs

Choose paths outside git for:

- A trusted YOLOv8 `.pt` weight, such as an official `yolov8n.pt` download or
  your own trained `best.pt`.
- An image you are allowed to process.

Do not load untrusted PyTorch checkpoint files. A `.pt` file can contain
serialized Python objects, so its source matters.

Example local layout:

```text
~/steel-defect-local/
├── weights/
│   └── best.pt
└── images/
    └── sample.jpg
```

These files remain outside the repository. Paths under `weights/`, `datasets/`,
and `runs/` are ignored if you choose to keep local artifacts inside the clone.

## 3. Run CPU Inference

Start with CPU because it is the most portable device:

```bash
python predict.py \
  --model ~/steel-defect-local/weights/best.pt \
  --source ~/steel-defect-local/images/sample.jpg \
  --device cpu \
  --project runs/detect \
  --name sample_cpu
```

The rendered image is written to `runs/detect/sample_cpu/`. YOLO labels with
confidence values are written under `runs/detect/sample_cpu/labels/` for detections.

### Image reports

Use the exact directory printed by the command. Repeated runs append a number
to the directory name so labels from different runs cannot mix. Give images
distinct stems: `sheet.jpg` and `sheet.png` would both write `sheet.txt`.

`predictions.jsonl` is published when the image stream finishes. Each line is
one JSON object. For example, an image with no detections has this record:

```json
{"name":"sheet.png","detections":[]}
```

Each detection has `cls_id`, the model's original `name`, normalized center
coordinates `x`, `y`, normalized dimensions `w`, `h` and confidence `conf`.
Video frames are excluded. The desktop reads this report without rescanning the
input folder. Use **导出 CSV** on the batch page for a spreadsheet with one row
per image: filename, count, most frequent class and maximum confidence. Known
NEU-DET names are translated for this view. The CSV leaves class and confidence
blank for images with no detections.

## 4. Use MPS Or CUDA

On Apple Silicon, first confirm MPS availability as described in
[macos.md](macos.md), then replace the device:

```bash
python predict.py \
  --model ~/steel-defect-local/weights/best.pt \
  --source ~/steel-defect-local/images/sample.jpg \
  --device mps \
  --project runs/detect \
  --name sample_mps
```

On an NVIDIA CUDA environment, use a CUDA index:

```bash
python predict.py \
  --model /path/to/best.pt \
  --source /path/to/sample.jpg \
  --device 0 \
  --project runs/detect \
  --name sample_cuda
```

If MPS or CUDA fails, rerun the same command with `--device cpu` and include the
full error output in a bug report.

## 5. Verify And Clean Up

Check the command contract at any time without loading a model:

```bash
python predict.py --help
```

Only remove generated directories after checking that you no longer need their
weights or reports. Removing a training snapshot can break validation without
`--data`.

For dataset-based training, use [dataset.md](dataset.md). For common runtime
errors, use [troubleshooting.md](troubleshooting.md).
