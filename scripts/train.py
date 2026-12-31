"""Fine-tune YOLOv8n to detect number plates on the synthetic dataset.

    python -m anpr.synthetic --n 1500
    python scripts/train.py --epochs 20
"""
import argparse

from ultralytics import YOLO

import os
os.makedirs("runs", exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/synthetic/data.yaml")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--imgsz", type=int, default=416)
a = ap.parse_args()

model = YOLO("yolov8n.pt")  # small pretrained model, downloaded on first run
model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=16, device="cpu", workers=2, project="runs/detect", name="plates", exist_ok=True)
metrics = model.val()
print(f"mAP50: {metrics.box.map50:.3f}  mAP50-95: {metrics.box.map:.3f}  precision: {metrics.box.mp:.3f}  recall: {metrics.box.mr:.3f}")
