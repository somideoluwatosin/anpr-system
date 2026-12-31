"""Fine-tune YOLOv8n to detect number plates on the synthetic dataset.

    python -m anpr.synthetic --n 1500
    python scripts/train.py --epochs 20
"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # run from anywhere
import argparse
import shutil
from pathlib import Path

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
best = Path(model.trainer.best)  # wherever this version of ultralytics saved it
Path("models").mkdir(exist_ok=True)
shutil.copy(best, "models/best.pt")
shutil.copytree(best.parent.parent, "runs/plates", dirs_exist_ok=True)  # charts and results.csv
print(f"Best weights: {best} -> models/best.pt")
metrics = YOLO("models/best.pt").val(data=a.data, imgsz=a.imgsz, device="cpu")
print(f"mAP50: {metrics.box.map50:.3f}  mAP50-95: {metrics.box.map:.3f}  precision: {metrics.box.mp:.3f}  recall: {metrics.box.mr:.3f}")
