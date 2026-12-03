"""Train SmallLineCNN once with deterministic settings and save weights + metadata."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import CLASS_NAMES, DatasetConfig, generate_dataset
from src.model import SmallLineCNN, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "artifacts" / "small_line_cnn.pt"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "results" / "summary" / "training_summary.json"


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    epochs: int = 12,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 42,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
) -> Dict[str, Any]:
    set_deterministic_seed(seed)
    device = torch.device("cpu")

    cfg = DatasetConfig(seed=seed)
    x_train, y_train, x_test, y_test = generate_dataset(cfg)

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    model = SmallLineCNN(in_channels=cfg.channels, num_classes=cfg.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * bx.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == by).sum().item())
            total += int(by.size(0))

        train_loss = running_loss / total
        train_acc = correct / total
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 6),
            }
        )

    model.eval()
    with torch.inference_mode():
        test_logits = model(torch.from_numpy(x_test).to(device))
        test_loss = float(criterion(test_logits, torch.from_numpy(y_test).to(device)).item())
        test_preds = test_logits.argmax(dim=1).cpu().numpy()
        test_acc = float((test_preds == y_test).mean())

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "in_channels": cfg.channels,
        "num_classes": cfg.num_classes,
        "class_names": list(CLASS_NAMES),
        "image_shape": [cfg.channels, cfg.image_height, cfg.image_width],
        "seed": seed,
    }
    torch.save(checkpoint, weights_path)

    try:
        weights_rel = str(weights_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        weights_rel = str(weights_path)

    summary = {
        "model_name": "SmallLineCNN",
        "trainable_parameters": count_parameters(model),
        "input_shape": [cfg.channels, cfg.image_height, cfg.image_width],
        "num_classes": cfg.num_classes,
        "class_names": list(CLASS_NAMES),
        "dataset": {
            "type": "synthetic_line_patterns",
            "train_samples": cfg.total_train_samples,
            "test_samples": cfg.total_test_samples,
            "train_per_class": cfg.train_per_class,
            "test_per_class": cfg.test_per_class,
            "noise_std": cfg.noise_std,
            "seed": cfg.seed,
        },
        "training": {
            "device": str(device),
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "Adam",
            "learning_rate": learning_rate,
            "loss_function": "CrossEntropyLoss",
            "final_train_loss": history[-1]["train_loss"],
            "final_train_accuracy": history[-1]["train_accuracy"],
            "test_loss": round(test_loss, 6),
            "test_accuracy": round(test_acc, 6),
            "history": history,
        },
        "weights_path": weights_rel,
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_model()
    print(
        f"Training complete: params={result['trainable_parameters']}, "
        f"train_acc={result['training']['final_train_accuracy']:.4f}, "
        f"test_acc={result['training']['test_accuracy']:.4f}, "
        f"weights={result['weights_path']}"
    )
