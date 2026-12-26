from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import trange

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from object_counter.config import get_device, load_config, project_path
from object_counter.dataset import COCODetectionDataset
from object_counter.model import build_model
from object_counter.train_utils import collate_fn, save_training_checkpoint, train_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the COCO object counting baseline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "baseline.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--limit-images",
        type=int,
        default=None,
        help="Optional limit to train on a small subset first.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    train_images = project_path(PROJECT_ROOT, config["dataset"]["train_images"])
    train_annotations = project_path(PROJECT_ROOT, config["dataset"]["train_annotations"])

    dataset = COCODetectionDataset(train_images, train_annotations)
    if args.limit_images is not None:
        limit = min(args.limit_images, len(dataset))
        dataset = Subset(dataset, list(range(limit)))
        print(f"Training on a subset of {limit} images.")

    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        collate_fn=collate_fn,
    )

    device = get_device(config["training"]["device"])
    model = build_model(
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    ).to(device)

    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=config["training"]["learning_rate"],
        momentum=config["training"]["momentum"],
        weight_decay=config["training"]["weight_decay"],
    )

    checkpoint_path = project_path(PROJECT_ROOT, config["training"]["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = config["training"]["epochs"]
    for epoch in trange(epochs, desc="Epochs"):
        average_loss = train_one_epoch(model, dataloader, optimizer, device, epoch + 1)
        print(f"Epoch {epoch + 1}/{epochs} - average loss: {average_loss:.4f}")

    save_training_checkpoint(model, checkpoint_path, config)
    print(f"Saved checkpoint to: {checkpoint_path}")


if __name__ == "__main__":
    main()
