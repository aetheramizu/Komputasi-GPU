"""Candidate optimized inference runner using ONNX Runtime (CPUExecutionProvider)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort

from src.export_onnx import DEFAULT_ONNX_PATH


class ONNXRuntimeCandidate:
    """ONNX Runtime CPU inference wrapper with explicit graph optimization and thread control."""

    def __init__(
        self,
        onnx_path: Path = DEFAULT_ONNX_PATH,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        providers: List[str] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.inter_op_num_threads = int(inter_op_num_threads)

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.intra_op_num_threads
        sess_options.inter_op_num_threads = self.inter_op_num_threads
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        requested_providers = providers or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=requested_providers,
        )
        self.active_providers = list(self.session.get_providers())
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def prepare_input(self, x_np: np.ndarray) -> np.ndarray:
        """Ensure float32 C-contiguous NumPy array for ONNX Runtime."""
        return np.ascontiguousarray(x_np, dtype=np.float32)

    def infer_array(self, x_arr: np.ndarray) -> np.ndarray:
        """Execute ONNX Runtime session.run (steady-state timing boundary)."""
        return self.session.run([self.output_name], {self.input_name: x_arr})[0]

    def predict_logits(self, x_np: np.ndarray) -> np.ndarray:
        """Run inference from NumPy input and return float32 NumPy logits."""
        arr = self.prepare_input(x_np)
        return self.infer_array(arr)

    def predict_classes(self, x_np: np.ndarray) -> np.ndarray:
        """Return predicted integer class labels."""
        return self.predict_logits(x_np).argmax(axis=1)
