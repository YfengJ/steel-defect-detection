# Release Notes

## Unreleased

- Run `python -m steel_defect demo` without providing a dataset or pretrained
  weights. The unified entry point also supports train, val, predict, video and gui.
- Store the resolved dataset configuration alongside training outputs. Explicit
  local YAML inputs no longer forward download hooks. Validation saves
  `metrics.json` and still prints the machine-readable metrics line.
- Save image detections to `predictions.jsonl`. Use fresh prediction directories
  and reject ambiguous image names. The desktop uses actual model labels,
  includes images without detections and exports batch summaries as CSV.
- Check training and validation artifacts before displaying success in the GUI.
  Report a CPU alternative for unsupported CUDA builds.
- Organize the application under `steel_defect/` while keeping the existing
  scripts, Windows launcher and vendored YOLO implementation.
- Separate Tk views from task control. Handle cancellation during process
  startup and cancel the training progress timer when a run finishes.
- Stream prediction results to disk. Use the same evaluated classes in the
  validation report and the GUI's `METRICS_JSON` payload.
- Add `--device` to video export, reject input/output collisions and report
  unreadable first frames. Report unavailable MPS explicitly.
- Check the selected evaluation split and reject invalid VOC boxes before
  writing labels.
- Exercise a single Tk root on Windows and Linux (Xvfb). Run synthetic CPU
  training, validation and prediction through the application workflows.

## v0.2.1 - Windows Support

This release makes Windows a first-class platform for the desktop GUI and the
CLI scripts. Behavior on macOS and Linux is unchanged.

### Windows

- Add `scripts\windows\setup.bat`, which creates `.venv` and installs the
  dependencies, with an optional `cuda` argument for the CUDA 12.1 PyTorch
  build. Add `start_gui.bat`, which starts the GUI without a console window.
- Declare DPI awareness, so text stays sharp on scaled displays. Size the
  window to the screen, the taskbar and the DPI scale, and give the app its own
  taskbar entry.
- Run training, validation and prediction subprocesses without console
  windows, and with `python.exe` even when the GUI runs under `pythonw.exe`.
- **停止** and closing the window end the whole process tree with
  `taskkill /T`, so DataLoader workers no longer linger and hold GPU memory.
- Open camera indices through DirectShow, falling back to the default backend.
- Add the [Windows guide](docs/windows.md) and a Windows troubleshooting entry.

### Fixes

- All CLI scripts now write UTF-8 output. On Windows, redirecting their output
  to a pipe or file (for example `predict.py --help > help.txt`) used the ANSI
  code page and crashed with `UnicodeEncodeError` on Chinese text or emoji.

### Quality

- Add a `windows-latest` CI job that runs the unit, GUI-callback, CLI and
  synthetic training smoke tests.
- Add `tests/test_gui_startup.py`, which opens the real window and builds every
  page in both themes. It runs on macOS and Windows and is skipped where no
  display exists.
- Add tests for the platform helpers and the UTF-8 output fix.

## v0.2.0 - Desktop Redesign And Workflow Hardening

This release rebuilds the desktop GUI and fixes several workflow bugs found in
a full project review. The YOLO core, dataset format and CLI defaults stay
compatible with v0.1.3.

### Redesigned GUI

- Replace the tabbed layout with a sidebar workspace. Each page has a settings
  panel and a results area.
- Add dark and light themes registered by the app. They work on ttkbootstrap
  1.x and 2.x. Fonts are chosen per platform (PingFang SC, Microsoft YaHei UI,
  Noto Sans CJK), with no emoji glyphs.
- Add a device picker (auto / cpu / mps / CUDA) and a confidence slider to every
  page that runs a model.
- **Single image:** switch between the original and the annotated image. A table
  lists every detection's class, confidence and area.
- **Batch:** stat tiles, class and confidence charts, a verdict, and a
  per-image table. Double-click a row to open its result. Images without
  detections now count as processed images.
- **Video:** FPS, per-frame defects and processed-frame counters, a camera index
  input, and confidence and device options.
- **Training:** an epoch counter, a progress bar, elapsed and remaining time,
  latest P/R/mAP tiles, and live mAP and loss curves read from `results.csv`.
  A **Stop** button ends the run.
- **Validation:** metric tiles and a per-class precision, recall and mAP table.
- Show notifications inside the app, open the log panel automatically on
  failure, and repaint images when the window is resized.

### Fixes

- Fix GUI tasks that never reported completion on Python builds with
  non-threaded Tcl, such as the uv/python-build-standalone builds common on
  macOS. Worker threads called `after()` directly; Tk accepted the call, but
  the callback never ran. Worker threads now pass all UI updates through a
  queue that the Tk main loop drains.
- Replace comboboxes with menu buttons. Tk 9 on macOS renders combobox dropdowns
  as native menus, which made ttkbootstrap 1.x fail whenever the theme changed.
- `train.py` no longer reuses `runs/detect/train_result` with `exist_ok=True`.
  Before, a second run overwrote the old weights and appended its epochs to the
  old `results.csv`. New runs are numbered automatically; `--exist-ok` restores
  the old behavior on purpose.
- GUI subprocesses run unbuffered from the repository root, so logs stream in
  real time. Relative paths are resolved before launch, so training output no
  longer lands in whatever directory the GUI was started from.
- Closing the window asks before it terminates running tasks, so training no
  longer keeps running as an orphan. Background threads stop posting to a
  destroyed window.
- Confidence, epoch, batch and worker values are validated before launch.
- Intermediate tqdm progress lines no longer flood the GUI log.
- Single-image results with non-jpg/png suffixes (for example `.bmp`) are found.
  Batches with zero detections count as a valid empty result, and duplicate
  training/validation launches are blocked.
- `video_predict.py` draws labels with one color conversion per frame and
  keeps labels inside the frame. It adds `--conf` and tries common CJK fonts on
  every platform.
- `translate.py` converts every existing split. It tolerates a missing
  `<difficult>` tag and skips malformed XML without writing empty labels.
- Stopped and failed GUI tasks reset their state. Video failures release
  capture resources.

### CLI Additions

- `train.py`: `--workers`, `--project`, `--name`, `--exist-ok`.
- `val.py`: `--split`, `--device`, precision and recall in the summary, and a
  machine-readable `METRICS_JSON` line.

### Quality

- Move the GUI's file and parsing logic into the display-free `gui_logic.py`,
  with dedicated unit tests.
- CI now lints `ui.py` and `gui_logic.py` and runs the new tests.
- Regenerate the README screenshots from the new GUI, using the v0.1.3
  baseline weight and NEU-DET validation images.

### Known Limitations

- Windows click-through and CUDA device selection in the GUI have not been
  tested on real hardware yet. See [docs/gui-smoke.md](docs/gui-smoke.md).
- The trained baseline weight is still not published.

## v0.1.3 - Reproducibility And Project Clarity

This maintenance release fixes two clean-environment failures found while
reproducing YOLOv8s training on Apple Silicon. It also makes the repository's
upstream relationship, maintained scope, and experiment evidence easier to
audit. Core YOLO architecture and GUI workflows are unchanged.

### Highlights

- Resolve relative dataset roots from the supplied YAML location before
  invoking the vendored Ultralytics runtime. A stale global `datasets_dir`
  setting can no longer redirect training or validation to another checkout.
- Cap NumPy below 2.4 because Ultralytics 8.0.182 still uses `numpy.trapz`,
  which NumPy 2.4 removed.
- Add focused tests for temporary resolved dataset configurations, dependency
  compatibility, weekly CI, and dataset-archive hygiene.
- Ignore ZIP and common archive formats, and reject tracked ZIP files in the
  repository hygiene check.
- Run the existing full health check every Monday and support manual Actions
  dispatches.
- Move a real detection screenshot and shortest inference path near the top of
  both READMEs.
- Document which project files are maintained locally and which source/docs
  are vendored from Ultralytics 8.0.182.
- Add a transparent YOLOv8s baseline experiment log and ethical bilingual
  outreach notes.

### Apple Silicon Verification

The release environment uses macOS 26.5.2 arm64 on Apple M5, Python 3.11.15,
PyTorch 2.5.1, TorchVision 0.20.1, NumPy 2.3.5, and MPS. A 50-epoch YOLOv8s
run completed in 3.051 hours on 1,440 local training images and 360 local
validation images. Independent CPU validation of the local best weight
reported precision 0.719, recall 0.721, mAP50 0.7637, mAP50-95 0.4455, and
mAP75 0.4530.

Per-class metrics, environment details, limitations, and the local weight
SHA256 are recorded in `docs/experiments/yolov8s-neu-det-baseline.md`. The
`crazing` class was weakest at 0.1861 mAP50-95. Datasets, checkpoints, and
generated `runs/` output remain outside git.

### Upgrade Notes

Create a fresh virtual environment or reinstall the tested NumPy range:

```bash
python -m pip install --upgrade --force-reinstall "numpy>=1.22.2,<2.4"
python -m pip install -r requirements.txt
```

Only load PyTorch checkpoints from trusted sources.

### Known Limitations

- The repository vendors an older Ultralytics runtime for compatibility.
- CI does not train a model, launch the desktop GUI, or exercise CUDA/MPS.
- One Apple Silicon environment does not prove compatibility across all Macs,
  CUDA systems, or Windows/Linux configurations.
- Dataset licensing must be checked before redistributing images or trained
  weights. This release does not bundle either.
- This remains an educational and research workflow, not a production or
  safety-critical inspection system.

### Next Plans

- Add a temporary synthetic CPU training/validation fixture for CI.
- Complete the GUI cross-platform and unavailable-device smoke checklist.
- Decide whether v0.2.0 should keep vendoring Ultralytics or migrate to a
  separately pinned package.

## v0.1.2 - Runtime And Contributor Confidence

This patch release turns the documentation baseline into a tested local
workflow. It completes the three public maintenance issues that followed
v0.1.1, strengthens dependency compatibility, and adds missing contributor
governance without refactoring the vendored YOLO core.

### Highlights

- Added dependency-light validation for model, dataset, image, folder, and
  video paths selected in the GUI.
- Added `predict.py --device` for explicit CPU, Apple Silicon MPS, CUDA, or CUDA
  index selection.
- Added a sample inference guide that uses trusted user-provided weights and
  images without committing either one.
- Verified Apple Silicon MPS with a tensor operation and one temporary image
  inference using Python 3.11.15, PyTorch 2.5.1, TorchVision 0.20.1, and the
  vendored Ultralytics 8.0.182 source.
- Added project-specific contribution guidance, Contributor Covenant 3.0,
  CODEOWNERS, a pull request checklist, and a direct private security-reporting
  path.

### Compatibility Fixes

- Removed the redundant PyPI Ultralytics installation. Runtime imports now
  unambiguously use the repository's vendored 8.0.182 source.
- Capped PyTorch below 2.6 and TorchVision below 0.21. Ultralytics 8.0.182 uses
  the earlier `torch.load` behavior for trusted YOLO checkpoints and cannot load
  standard weights with the PyTorch 2.6+ default.
- Added dependency contract tests so the vendored/runtime version boundary
  cannot be removed accidentally.
- Updated pytest to 9.1.1 to address the vulnerable UNIX temporary-directory
  handling reported in `GHSA-6w46-j5rx-g56g`.
- Fixed the repository hygiene checker so an unstaged YAML deletion does not
  crash local checks.
- Removed an inactive, outdated README translation workflow configuration.

### CI And Tests

- CI still uses Python 3.10 as the compatibility baseline.
- CI installs runtime and development dependencies, then runs focused Ruff
  checks, 23 dependency/path/repository unit tests, CLI smoke tests, repository
  hygiene, and `python -m compileall .`.
- Workflow permissions are read-only, superseded runs are cancelled, and the
  job has a 20-minute timeout.
- Local Apple Silicon verification additionally covered GUI import, MPS device
  discovery, an MPS tensor operation, trusted weight loading, and image
  inference to a temporary output directory.

### Supported Platforms

- Windows: CPU and NVIDIA CUDA workflows remain supported by the existing
  scripts and documentation.
- Linux: CPU and NVIDIA CUDA workflows remain supported by the existing scripts
  and documentation.
- macOS: CPU is the fallback path; Apple Silicon MPS completed the v0.1.2 local
  smoke check.

Windows and CUDA hardware were not available during this release's local
verification. Compatibility-sensitive dependency updates remain manual.

### Upgrade Notes

Create a fresh virtual environment when upgrading from v0.1.1 so the removed
PyPI Ultralytics package and new Torch bounds are resolved cleanly:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Datasets, model weights, and generated `runs/` output are still intentionally
excluded. Only load `.pt` or `.pth` checkpoints from sources you trust.

### Known Limitations

- CI does not train a model, launch the desktop GUI, or run GPU inference.
- The MPS result validates one environment and one image workflow, not every
  model architecture or PyTorch operator.
- GUI subprocess completion currently needs clearer distinction between a
  successful exit and a failed command after launch.
- The project carries an older Ultralytics source snapshot; moving to a newer
  version requires an explicit packaging and compatibility decision.
- This is a learning and demonstration project, not a production inspection or
  safety system.

### Next Plans

- Add a repeatable CPU runtime fixture or scripted public sample download.
- Add training presets for CPU, MPS, and CUDA with small smoke configurations.
- Make GUI completion status reflect subprocess exit codes.
- Improve experiment output naming and release checks.
- Review whether the project should continue vendoring Ultralytics or move to a
  separately pinned package.

## v0.1.1 - Documentation and Maintenance Polish

This release focuses on making the repository easier to read, clone, check, and
maintain before broader feature work. It does not introduce a large refactor of
the core YOLOv8 training or inference behavior.

### Current Functionality

- YOLOv8-based steel surface defect detection workflow.
- Command-line entrypoints for training, validation, image/folder prediction,
  and video prediction.
- Desktop GUI demo built with `ttkbootstrap`.
- Default NEU-DET style class mapping for six steel surface defect categories.
- Local-only handling for datasets, model weights, and `runs/` outputs.

### Supported Platforms

- Windows with CPU or NVIDIA CUDA.
- Linux with CPU or NVIDIA CUDA.
- macOS with CPU.
- Apple Silicon macOS with MPS when the installed PyTorch build and local
  environment support it.
- Python 3.10 is the recommended baseline for local setup and CI.

### Maintenance Changes

- Restored real line endings for README, YAML, and project Python entrypoints so
  Markdown, YAML, and Python parsers can read them reliably.
- Cleaned English and Chinese README Markdown so GitHub renders headings,
  badges, tables, lists, and code blocks correctly.
- Fixed the CI workflow YAML and kept the initial check intentionally simple:
  install dependencies and run `python -m compileall .`.
- Tightened Dependabot queue limits to keep dependency review manageable.
- Added clearer command-line help text for `train.py`, `predict.py`, `val.py`,
  and `video_predict.py`.
- Delayed heavy YOLO/OpenCV imports in CLI entrypoints so `--help` works before
  a full runtime environment is installed.
- Applied low-risk dependency floor updates for `requests` and `tqdm`.
- Added a model card template for future trained steel defect detection weights.

### Known Limitations

- The repository does not include datasets, trained model weights, or generated
  `runs/` outputs.
- CI currently performs repository hygiene checks, lightweight CLI smoke tests,
  and syntax compilation; full training, validation, and GUI smoke tests are
  still manual.
- Apple Silicon MPS behavior depends on the local PyTorch build, macOS version,
  and available operators.
- Major dependency upgrades for PyTorch/TorchVision, OpenCV, NumPy, SciPy,
  Pandas, Pillow, Seaborn, and Ultralytics need compatibility testing before
  merging.
- The GUI is useful for demos and learning workflows, but it is not yet a
  production inspection system.

### Next Plans

- Expand lightweight CLI smoke tests beyond help output and argument parsing.
- Document a small sample-data workflow for first-time users.
- Improve GUI error messages for missing datasets, missing weights, and unsupported devices.
- Continue reviewing dependency updates conservatively across Windows, Linux, and macOS.
