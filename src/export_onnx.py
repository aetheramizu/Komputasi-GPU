"""Export trained SmallLineCNN to ONNX with dynamic batch size and validate it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.model import SmallLineCNN
from src.train import DEFAULT_WEIGHTS_PATH, PROJECT_ROOT

DEFAULT_ONNX_PATH = PROJECT_ROOT / "artifacts" / "small_line_cnn.onnx"
DEFAULT_EXPORT_INFO_PATH = PROJECT_ROOT / "results" / "summary" / "onnx_export_info.json"
DEFAULT_OPSET = 18


def export_to_onnx(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    export_info_path: Path = DEFAULT_EXPORT_INFO_PATH,
    opset_version: int = DEFAULT_OPSET,
) -> Dict[str, Any]:
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    in_channels = int(checkpoint["in_channels"])
    num_classes = int(checkpoint["num_classes"])
    image_shape = list(checkpoint["image_shape"])  # [C, H, W]

    model = SmallLineCNN(in_channels=in_channels, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_info_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, *image_shape, dtype=torch.float32)

    # Use dynamo=True with explicit dynamic_shapes for PyTorch 2.x, falling back cleanly if needed.
    export_mode = "dynamo"
    try:
        batch_dim = torch.export.Dim("batch_size", min=1, max=1024)
        onnx_program = torch.onnx.export(
            model,
            (dummy_input,),
            input_names=["input"],
            output_names=["logits"],
            dynamic_shapes={"x": {0: batch_dim}},
            opset_version=opset_version,
            dynamo=True,
        )
        assert onnx_program is not None
        onnx_program.save(str(onnx_path))
    except Exception:
        export_mode = "torchscript_fallback"
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )

    # Validate ONNX graph integrity
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Validate dynamic batch shapes with ONNX Runtime CPUExecutionProvider
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]

    validated_shapes = {}
    for batch_size in (1, 8, 32):
        sample = np.zeros((batch_size, *image_shape), dtype=np.float32)
        out = session.run([output_meta.name], {input_meta.name: sample})[0]
        expected = [batch_size, num_classes]
        if list(out.shape) != expected:
            raise ValueError(
                f"Unexpected ONNX output shape for batch={batch_size}: "
                f"got {list(out.shape)}, expected {expected}"
            )
        validated_shapes[f"batch_{batch_size}"] = {
            "input_shape": list(sample.shape),
            "output_shape": list(out.shape),
        }

    try:
        onnx_rel = str(onnx_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        onnx_rel = str(onnx_path)

    info = {
        "onnx_path": onnx_rel,
        "file_size_bytes": onnx_path.stat().st_size,
        "opset_version": int(onnx_model.opset_import[0].version),
        "export_mode": export_mode,
        "ir_version": int(onnx_model.ir_version),
        "input_name": input_meta.name,
        "input_shape": [str(d) for d in input_meta.shape],
        "output_name": output_meta.name,
        "output_shape": [str(d) for d in output_meta.shape],
        "available_providers": ort.get_available_providers(),
        "active_providers": session.get_providers(),
        "validated_batch_shapes": validated_shapes,
    }
    export_info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    info = export_to_onnx()
    print(
        f"ONNX export valid: opset={info['opset_version']}, "
        f"mode={info['export_mode']}, size={info['file_size_bytes']} bytes, "
        f"providers={info['active_providers']}"
    )
