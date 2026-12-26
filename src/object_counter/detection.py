from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
from object_counter.coco_labels import COCO_INSTANCE_CATEGORIES
from object_counter.config import get_device, load_config, project_path
from object_counter.model import build_model, load_checkpoint

@dataclass
class Detection:
    name: str
    score: float
    box: tuple[int, int, int, int]

def load_detector(root: Path):
    cfg = load_config(root / 'configs' / 'baseline.yaml')
    device = get_device(cfg.get('training', {}).get('device', 'auto'))
    model_cfg = cfg.get('model', {})
    model = build_model(int(model_cfg.get('num_classes', 91)), bool(model_cfg.get('pretrained', True)))
    checkpoint = project_path(root, cfg.get('training', {}).get('checkpoint_path', 'checkpoints/fasterrcnn_coco_baseline.pth'))
    if checkpoint.exists():
        load_checkpoint(model, checkpoint, device)
        status = f'Checkpoint projet chargé : {checkpoint.name}'
    else:
        status = 'Poids COCO génériques chargés. Aucun checkpoint entraîné du projet trouvé.'
    model.to(device).eval()
    return model, device, status

def detect(model, device, bgr: np.ndarray, threshold: float = .25):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2,0,1).contiguous().float().div(255).to(device)
    with torch.inference_mode():
        pred = model([tensor])[0]
    results=[]
    for box, label, score in zip(pred['boxes'].cpu(), pred['labels'].cpu(), pred['scores'].cpu()):
        s=float(score)
        idx=int(label)
        if s < threshold or idx <= 0 or idx >= len(COCO_INSTANCE_CATEGORIES):
            continue
        name=COCO_INSTANCE_CATEGORIES[idx]
        if name == 'N/A':
            continue
        results.append(Detection(name,s,tuple(int(v) for v in box.tolist())))
    return results

def draw(bgr, detections):
    out=bgr.copy()
    for d in detections:
        x1,y1,x2,y2=d.box
        cv2.rectangle(out,(x1,y1),(x2,y2),(34,197,94),2)
        cv2.putText(out,f'{d.name} {d.score:.2f}',(x1,max(22,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.55,(34,197,94),2,cv2.LINE_AA)
    return out
