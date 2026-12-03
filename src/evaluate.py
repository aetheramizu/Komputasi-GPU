"""Correctness validation comparing PyTorch Eager baseline and ONNX Runtime outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.baseline import PyTorchBaseline
from src.dataset import DatasetConfig, generate_dataset
from src.export_onnx import DEFAULT_ONNX_PATH
from src.optimized import ONNXRuntimeCandidate
from src.train import DEFAULT_WEIGHTS_PATH, PROJECT_ROOT

DEFAULT_CORRECTNESS_PATH = PROJECT_ROOT / "results" / "summary" / "correctness_report.json"

# Standard FP32 numerical tolerance accounting for operator fusion (e.g. Conv+BN folding)
# and differing SIMD/BLAS accumulation order across runtimes.
DEFAULT_RTOL = 1e-4
DEFAULT_ATOL = 1e-4


def evaluate_correctness(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    report_path: Path = DEFAULT_CORRECTNESS_PATH,
    num_threads: int = 4,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> Dict[str, Any]:
    cfg = DatasetConfig()
    _, _, x_test, y_test = generate_dataset(cfg)

    baseline = PyTorchBaseline(weights_path=weights_path, num_threads=num_threads)
    candidate = ONNXRuntimeCandidate(
        onnx_path=onnx_path,
        intra_op_num_threads=num_threads,
        inter_op_num_threads=1,
    )

    pt_logits = baseline.predict_logits(x_test)
    ort_logits = candidate.predict_logits(x_test)

    pt_preds = pt_logits.argmax(axis=1)
    ort_preds = ort_logits.argmax(axis=1)

    abs_diff = np.abs(pt_logits - ort_logits)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    allclose_passed = bool(np.allclose(pt_logits, ort_logits, rtol=rtol, atol=atol))

    num_samples = int(len(y_test))
    agreement_count = int(np.sum(pt_preds == ort_preds))
    agreement_rate = float(agreement_count / num_samples)

    pt_accuracy = float(np.mean(pt_preds == y_test))
    ort_accuracy = float(np.mean(ort_preds == y_test))

    passed = bool(allclose_passed and agreement_count == num_samples)

    report = {
        "passed": passed,
        "num_test_samples": num_samples,
        "pytorch_test_accuracy": round(pt_accuracy, 6),
        "onnxruntime_test_accuracy": round(ort_accuracy, 6),
        "prediction_agreement_count": agreement_count,
        "prediction_agreement_rate": round(agreement_rate, 6),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "rtol": rtol,
        "atol": atol,
        "allclose_passed": allclose_passed,
        "onnxruntime_active_providers": candidate.active_providers,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = evaluate_correctness()
    print(
        f"Correctness passed={rep['passed']} | agreement={rep['prediction_agreement_count']}/"
        f"{rep['num_test_samples']} ({rep['prediction_agreement_rate']*100:.2f}%) | "
        f"max_abs_diff={rep['max_abs_diff']:.3e} | "
        f"pt_acc={rep['pytorch_test_accuracy']*100:.2f}% | "
        f"ort_acc={rep['onnxruntime_test_accuracy']*100:.2f}%"
    )
