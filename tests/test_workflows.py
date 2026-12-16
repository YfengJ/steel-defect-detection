"""Check CLI and workflow contracts without loading model weights."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import predict
import train
import val
from steel_defect import workflows
from steel_defect.results import parse_metrics_line


def test_prediction_consumes_entire_stream_and_keeps_gui_labels(monkeypatch, tmp_path):
    processed = []

    def stream(**kwargs):
        assert kwargs["stream"] and kwargs["save"] and kwargs["save_txt"] and kwargs["save_conf"]
        assert kwargs["device"] == "cpu"
        for number in range(5):
            processed.append(number)
            yield number

    model = SimpleNamespace(
        predict=stream, predictor=SimpleNamespace(save_dir=tmp_path, dataset=SimpleNamespace(mode="video"))
    )
    monkeypatch.setattr(workflows, "load_model", lambda path: model)
    predict.main(["--model", "local.pt", "--source", "samples", "--save", "--save_txt", "--device", "cpu"])
    assert processed == list(range(5))


def test_validation_reports_only_evaluated_classes(monkeypatch, capsys, tmp_path):
    box = SimpleNamespace(
        ap_class_index=[1],
        class_result=lambda index: (0.8, 0.7, 0.75, 0.5),
        mp=0.8,
        mr=0.7,
        map50=0.75,
        map75=0.4,
        map=0.5,
    )
    model = Mock(names=["absent", "scratches"])
    model.val.return_value = SimpleNamespace(box=box, save_dir=tmp_path)
    monkeypatch.setattr(workflows, "load_model", lambda path: model)

    val.main(["--model", "local.pt", "--split", "test", "--project", str(tmp_path), "--name", "check"])
    model.val.assert_called_once_with(split="test", verbose=True, project=str(tmp_path), name="check")
    output = capsys.readouterr().out
    assert "absent" not in output
    summary = parse_metrics_line(output.splitlines()[-1])
    assert json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8")) == summary
    assert summary["classes"][0]["name"] == "scratches"
    assert summary["classes"][0]["map"] == 0.5


@pytest.mark.parametrize("flag,value", [("--workers", "-1"), ("--imgsz", "0"), ("--epochs", "0"), ("--batch", "0")])
def test_train_rejects_bad_values_before_model_load(flag, value):
    with pytest.raises(SystemExit) as exc:
        train.parse_args(["--data", "dataset.yaml", flag, value])
    assert exc.value.code == 2


def test_train_preserves_auto_batch_and_safe_run_defaults():
    args = train.parse_args(["--data", "dataset.yaml", "--batch", "-1", "--workers", "0"])
    assert (args.batch, args.workers, args.exist_ok) == (-1, 0, False)


@pytest.mark.parametrize("conf", ["-0.5", "1.1", "nan", "inf"])
def test_invalid_confidence_rejected(conf):
    with pytest.raises(SystemExit) as exc:
        predict.parse_args(["--model", "local.pt", "--source", "sample.png", "--conf", conf])
    assert exc.value.code == 2


def test_explicit_unavailable_mps_reports_cpu_alternative(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=SimpleNamespace()))
    with pytest.raises(ValueError, match="--device cpu"):
        workflows.device_options("mps")
    assert workflows.device_options(None) == {}
    assert workflows.device_options("0,1") == {"device": "0,1"}


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "0", 0])
def test_cpu_only_install_reports_cuda_alternative(monkeypatch, device):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda=None)))
    with pytest.raises(ValueError, match="--device cpu"):
        workflows.device_options(device)


def test_gpu_index_zero_is_not_auto(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda="12.1")))
    assert workflows.device_options(0) == {"device": "0"}
