"""Read number plates from an image: detect (YOLOv8) -> crop -> OCR (EasyOCR) -> correct.

Usage:
    python -m anpr.pipeline path/to/image.jpg --weights runs/detect/plates/weights/best.pt
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from anpr.plate_format import PlateReading, correct


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    confidence: float
    reading: PlateReading


class PlateReader:
    def __init__(self, weights: str, min_conf: float = 0.4):
        from ultralytics import YOLO  # imported here so the core logic has no heavy dependencies
        import easyocr

        self.detector = YOLO(weights)
        self.ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.min_conf = min_conf

    def read(self, image) -> list[Detection]:
        import numpy as np
        from PIL import Image

        img = np.array(Image.open(image).convert("RGB")) if isinstance(image, str) else image
        results = self.detector(img, conf=self.min_conf, verbose=False)[0]
        found = []
        for box, conf in zip(results.boxes.xyxy.tolist(), results.boxes.conf.tolist()):
            x1, y1, x2, y2 = (int(v) for v in box)
            crop = img[max(y1, 0):y2, max(x1, 0):x2]
            text = "".join(self.ocr.readtext(crop, detail=0, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "))
            found.append(Detection((x1, y1, x2, y2), round(conf, 3), correct(text)))
        return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--weights", default="runs/detect/plates/weights/best.pt")
    a = ap.parse_args()
    for d in PlateReader(a.weights).read(a.image):
        status = "valid" if d.reading.is_valid else "unreadable"
        print(f"{d.reading.display():10s}  conf={d.confidence:.2f}  {status}  raw='{d.reading.raw}'")
