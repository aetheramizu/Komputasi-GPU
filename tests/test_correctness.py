"""Automated correctness tests for dataset, CNN model, ONNX export, and output equivalence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from src.baseline import PyTorchBaseline
from src.dataset import CLASS_NAMES, DatasetConfig, generate_dataset
from src.evaluate import DEFAULT_ATOL, DEFAULT_RTOL, evaluate_correctness
from src.export_onnx import DEFAULT_ONNX_PATH, export_to_onnx
from src.model import SmallLineCNN
from src.optimized import ONNXRuntimeCandidate
from src.train import DEFAULT_WEIGHTS_PATH, train_model


@pytest.fixture(scope="module")
def trained_artifacts() -> tuple[Path, Path]:
    if not DEFAULT_WEIGHTS_PATH.exists():
        train_model()
    if not DEFAULT_ONNX_PATH.exists():
        export_to_onnx()
    return DEFAULT_WEIGHTS_PATH, DEFAULT_ONNX_PATH


def test_dataset_shape_labels_and_reproducibility() -> None:
    cfg = DatasetConfig()
    x_tr1, y_tr1, x_te1, y_te1 = generate_dataset(cfg)
    x_tr2, y_tr2, x_te2, y_te2 = generate_dataset(cfg)

    assert x_tr1.shape == (cfg.total_train_samples, cfg.channels, cfg.image_height, cfg.image_width)
    assert x_te1.shape == (cfg.total_test_samples, cfg.channels, cfg.image_height, cfg.image_width)
    assert x_tr1.dtype == np.float32
    assert x_te1.dtype == np.float32
    assert set(np.unique(y_tr1).tolist()) == {0, 1, 2}
    assert set(np.unique(y_te1).tolist()) == {0, 1, 2}
    assert len(CLASS_NAMES) == 3

    # Balanced class distribution
    for cls_idx in range(3):
        assert int(np.sum(y_tr1 == cls_idx)) == cfg.train_per_class
        assert int(np.sum(y_te1 == cls_idx)) == cfg.test_per_class

    # Strict pixel bounds and deterministic reproduction
    assert float(x_tr1.min()) >= 0.0 and float(x_tr1.max()) <= 1.0
    assert np.array_equal(x_tr1, x_tr2)
    assert np.array_equal(y_tr1, y_tr2)
    assert np.array_equal(x_te1, x_te2)
    assert np.array_equal(y_te1, y_te2)


def test_model_output_dimensions() -> None:
    model = SmallLineCNN(in_channels=1, num_classes=3)
    model.eval()
    for batch_size in (1, 4, 32):
        dummy = torch.zeros((batch_size, 1, 32, 32), dtype=torch.float32)
        with torch.inference_mode():
            out = model(dummy)
        assert tuple(out.shape) == (batch_size, 3)


def test_onnx_model_validity_and_dynamic_batch(trained_artifacts: tuple[Path, Path]) -> None:
    _, onnx_path = trained_artifacts
    assert onnx_path.exists()
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    candidate = ONNXRuntimeCandidate(onnx_path=onnx_path, intra_op_num_threads=4)
    assert "CPUExecutionProvider" in candidate.active_providers

    for batch_size in (1, 8, 32):
        sample = np.zeros((batch_size, 1, 32, 32), dtype=np.float32)
        logits = candidate.predict_logits(sample)
        assert logits.shape == (batch_size, 3)


def test_pytorch_and_onnxruntime_equivalence(trained_artifacts: tuple[Path, Path]) -> None:
    weights_path, onnx_path = trained_artifacts
    _, _, x_test, _ = generate_dataset(DatasetConfig())

    baseline = PyTorchBaseline(weights_path=weights_path, num_threads=4)
    candidate = ONNXRuntimeCandidate(onnx_path=onnx_path, intra_op_num_threads=4)

    pt_logits = baseline.predict_logits(x_test)
    ort_logits = candidate.predict_logits(x_test)

    assert pt_logits.shape == ort_logits.shape == (len(x_test), 3)
    assert np.array_equal(pt_logits.argmax(axis=1), ort_logits.argmax(axis=1))
    assert np.allclose(pt_logits, ort_logits, rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL)


def test_evaluate_correctness_report(trained_artifacts: tuple[Path, Path], tmp_path: Path) -> None:
    weights_path, onnx_path = trained_artifacts
    report_path = tmp_path / "correctness.json"
    rep = evaluate_correctness(
        weights_path=weights_path,
        onnx_path=onnx_path,
        report_path=report_path,
    )
    assert report_path.exists()
    assert rep["passed"] is True
    assert rep["prediction_agreement_rate"] == 1.0
    assert rep["max_abs_diff"] < DEFAULT_ATOL
