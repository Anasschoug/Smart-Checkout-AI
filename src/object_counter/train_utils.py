from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def collate_fn(batch: list[tuple[torch.Tensor, dict[str, Any]]]) -> tuple[tuple[torch.Tensor, ...], tuple[dict[str, Any], ...]]:
    return tuple(zip(*batch))


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch_number: int,
) -> float:
    model.train()
    total_loss = 0.0

    progress_bar = tqdm(dataloader, desc=f"Training epoch {epoch_number}", leave=False)
    for images, targets in progress_bar:
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        loss_value = losses.item()
        total_loss += loss_value
        progress_bar.set_postfix(loss=f"{loss_value:.4f}")

    return total_loss / max(len(dataloader), 1)


def save_training_checkpoint(model: torch.nn.Module, checkpoint_path: Path, config: dict[str, Any]) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
        },
        checkpoint_path,
    )
