"""End-to-end accuracy on the validation images: how many plates are read exactly right."""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # run from anywhere
import argparse
import csv
from pathlib import Path

from anpr.pipeline import PlateReader

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/synthetic")
ap.add_argument("--weights", default="models/best.pt")
ap.add_argument("--limit", type=int, default=200)
a = ap.parse_args()

reader = PlateReader(a.weights)
rows = [r for r in csv.DictReader(open(Path(a.data) / "plates.csv")) if r["split"] == "val"][: a.limit]
import os
os.makedirs("runs", exist_ok=True)
detected = raw_ok = fixed_ok = 0
for r in rows:
    found = reader.read(str(Path(a.data) / "images" / "val" / r["image"]))
    if not found:
        continue
    detected += 1
    best = max(found, key=lambda d: d.confidence)
    raw_ok += best.reading.raw.replace(" ", "").upper() == r["plate"]
    fixed_ok += best.reading.plate == r["plate"]
n = len(rows)
if n == 0:
    raise SystemExit("No validation images found - generate the dataset first")
print(f"Images: {n}")
print(f"Plate detected:            {detected / n:.1%}")
print(f"Exact read, OCR only:      {raw_ok / n:.1%}")
print(f"Exact read, with correction: {fixed_ok / n:.1%}")
