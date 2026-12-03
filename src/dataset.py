"""Reproducible synthetic dataset generator for 3-class line orientation classification.

Classes:
    0: vertical lines
    1: horizontal lines
    2: diagonal lines

This synthetic dataset is designed strictly for controlled inference benchmarking,
not as a proxy for real-world computer vision accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

CLASS_NAMES: Tuple[str, ...] = ("vertical", "horizontal", "diagonal")
IMAGE_CHANNELS: int = 1
IMAGE_HEIGHT: int = 32
IMAGE_WIDTH: int = 32
DEFAULT_SEED: int = 42
DEFAULT_TRAIN_PER_CLASS: int = 400
DEFAULT_TEST_PER_CLASS: int = 100


@dataclass(frozen=True)
class DatasetConfig:
    image_height: int = IMAGE_HEIGHT
    image_width: int = IMAGE_WIDTH
    channels: int = IMAGE_CHANNELS
    train_per_class: int = DEFAULT_TRAIN_PER_CLASS
    test_per_class: int = DEFAULT_TEST_PER_CLASS
    noise_std: float = 0.08
    seed: int = DEFAULT_SEED

    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)

    @property
    def total_train_samples(self) -> int:
        return self.train_per_class * self.num_classes

    @property
    def total_test_samples(self) -> int:
        return self.test_per_class * self.num_classes


def _draw_vertical(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    img = np.zeros((height, width), dtype=np.float32)
    num_lines = int(rng.integers(2, 5))
    cols = rng.choice(np.arange(2, width - 2), size=num_lines, replace=False)
    for col in cols:
        thickness = int(rng.integers(1, 3))
        intensity = float(rng.uniform(0.75, 1.0))
        c_end = min(width, col + thickness)
        img[:, col:c_end] = np.maximum(img[:, col:c_end], intensity)
    return img


def _draw_horizontal(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    img = np.zeros((height, width), dtype=np.float32)
    num_lines = int(rng.integers(2, 5))
    rows = rng.choice(np.arange(2, height - 2), size=num_lines, replace=False)
    for row in rows:
        thickness = int(rng.integers(1, 3))
        intensity = float(rng.uniform(0.75, 1.0))
        r_end = min(height, row + thickness)
        img[row:r_end, :] = np.maximum(img[row:r_end, :], intensity)
    return img


def _draw_diagonal(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    img = np.zeros((height, width), dtype=np.float32)
    num_lines = int(rng.integers(2, 5))
    offsets = rng.choice(np.arange(-height // 2, width // 2), size=num_lines, replace=False)
    anti_diag = bool(rng.integers(0, 2))
    rows_idx, cols_idx = np.indices((height, width))
    for offset in offsets:
        thickness = int(rng.integers(1, 3))
        intensity = float(rng.uniform(0.75, 1.0))
        if not anti_diag:
            dist = np.abs((cols_idx - rows_idx) - offset)
        else:
            dist = np.abs((cols_idx + rows_idx) - (width - 1 + offset))
        mask = dist < thickness
        img[mask] = np.maximum(img[mask], intensity)
    return img


def _generate_split(
    samples_per_class: int,
    config: DatasetConfig,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    generators = (_draw_vertical, _draw_horizontal, _draw_diagonal)
    images = []
    labels = []

    for class_idx, gen_fn in enumerate(generators):
        for _ in range(samples_per_class):
            base = gen_fn(rng, config.image_height, config.image_width)
            noise = rng.normal(
                loc=0.0,
                scale=config.noise_std,
                size=(config.image_height, config.image_width),
            ).astype(np.float32)
            noisy = np.clip(base + noise, 0.0, 1.0)
            images.append(noisy[np.newaxis, :, :])
            labels.append(class_idx)

    x = np.stack(images, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)

    perm = rng.permutation(len(y))
    return np.ascontiguousarray(x[perm]), np.ascontiguousarray(y[perm])


def generate_dataset(
    config: DatasetConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic (x_train, y_train, x_test, y_test) splits.

    Train and test splits use distinct deterministic seeds derived from config.seed
    so there is strict separation between training and evaluation samples.
    """
    cfg = config or DatasetConfig()
    x_train, y_train = _generate_split(cfg.train_per_class, cfg, seed=cfg.seed)
    x_test, y_test = _generate_split(cfg.test_per_class, cfg, seed=cfg.seed + 10_000)
    return x_train, y_train, x_test, y_test
