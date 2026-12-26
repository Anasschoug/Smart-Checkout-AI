from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torchvision.datasets import CocoDetection
from torchvision.transforms.functional import pil_to_tensor


class COCODetectionDataset(CocoDetection):
    def __init__(self, images_dir: Path, annotations_file: Path) -> None:
        super().__init__(root=str(images_dir), annFile=str(annotations_file))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        image, annotations = super().__getitem__(index)
        image_id = self.ids[index]

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for annotation in annotations:
            x, y, width, height = annotation["bbox"]
            if width <= 0 or height <= 0:
                continue

            boxes.append([x, y, x + width, y + height])
            labels.append(annotation["category_id"])
            areas.append(annotation.get("area", width * height))
            iscrowd.append(annotation.get("iscrowd", 0))

        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
            areas_tensor = torch.tensor(areas, dtype=torch.float32)
            iscrowd_tensor = torch.tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            areas_tensor = torch.zeros((0,), dtype=torch.float32)
            iscrowd_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas_tensor,
            "iscrowd": iscrowd_tensor,
        }

        image_tensor = pil_to_tensor(image).float() / 255.0
        return image_tensor, target
