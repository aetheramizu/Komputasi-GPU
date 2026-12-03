"""Baseline inference runner using PyTorch Eager mode on CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.model import SmallLineCNN
from src.train import DEFAULT_WEIGHTS_PATH


class PyTorchBaseline:
    """PyTorch Eager CPU inference wrapper with explicit evaluation and thread control."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS_PATH,
        num_threads: int = 4,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.num_threads = int(num_threads)
        torch.set_num_threads(self.num_threads)

        checkpoint = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        self.in_channels = int(checkpoint["in_channels"])
        self.num_classes = int(checkpoint["num_classes"])
        self.image_shape = tuple(int(v) for v in checkpoint["image_shape"])

        self.model = SmallLineCNN(
            in_channels=self.in_channels,
            num_classes=self.num_classes,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.device = torch.device("cpu")

    def prepare_input(self, x_np: np.ndarray) -> torch.Tensor:
        """Convert a float32 NumPy array into a contiguous CPU torch.Tensor."""
        arr = np.ascontiguousarray(x_np, dtype=np.float32)
        return torch.from_numpy(arr)

    def infer_tensor(self, x_tensor: torch.Tensor) -> torch.Tensor:
        """Execute forward pass inside inference_mode (steady-state timing boundary)."""
        with torch.inference_mode():
            return self.model(x_tensor)

    def predict_logits(self, x_np: np.ndarray) -> np.ndarray:
        """Run inference from NumPy input and return float32 NumPy logits."""
        tensor = self.prepare_input(x_np)
        out = self.infer_tensor(tensor)
        return out.detach().cpu().numpy()

    def predict_classes(self, x_np: np.ndarray) -> np.ndarray:
        """Return predicted integer class labels."""
        return self.predict_logits(x_np).argmax(axis=1)
