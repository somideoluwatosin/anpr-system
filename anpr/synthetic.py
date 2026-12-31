"""Generate a synthetic UK number plate dataset in YOLO format.

Each image is a random "scene" with one plate pasted onto it at a random size,
angle, blur and brightness. Labels are written in YOLO format (class x y w h,
normalised) plus a CSV of the true plate text, for measuring OCR accuracy.

The data is synthetic so the project can be shared publicly without real
vehicle registrations.
"""
from __future__ import annotations

import argparse
import csv
import random
import string
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

LETTERS = [c for c in string.ascii_uppercase if c not in "IQ"]  # not used in the random letters
AGE_IDS = [f"{n:02d}" for n in list(range(2, 26)) + list(range(51, 76))]
YELLOW, WHITE, BLACK = (247, 209, 23), (245, 245, 245), (15, 15, 15)
FONT_CANDIDATES = ["arialbd.ttf", "DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def random_plate(rng: random.Random) -> str:
    """A random plate in the current UK format, e.g. AB12CDE."""
    return "".join(rng.choices(LETTERS, k=2)) + rng.choice(AGE_IDS) + "".join(rng.choices(LETTERS, k=3))


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_plate(text: str, rear: bool, font: ImageFont.FreeTypeFont) -> Image.Image:
    """Draw a plate roughly in the UK 520 x 111 mm proportions."""
    w, h = 520, 111
    img = Image.new("RGB", (w, h), YELLOW if rear else WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline=BLACK, width=3)
    label = f"{text[:4]} {text[4:]}"
    box = d.textbbox((0, 0), label, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    d.text(((w - tw) / 2 - box[0], (h - th) / 2 - box[1]), label, fill=BLACK, font=font)
    return img


def random_background(rng: random.Random, size: tuple[int, int]) -> Image.Image:
    base = tuple(rng.randint(30, 220) for _ in range(3))
    img = Image.new("RGB", size, base)
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(5, 15)):  # rough "car body", road and clutter shapes
        x0, y0 = rng.randint(0, size[0]), rng.randint(0, size[1])
        x1, y1 = x0 + rng.randint(20, size[0] // 2), y0 + rng.randint(20, size[1] // 2)
        d.rectangle([x0, y0, x1, y1], fill=tuple(rng.randint(0, 255) for _ in range(3)))
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 2)))


def make_scene(rng: random.Random, font, size=(640, 480)):
    text = random_plate(rng)
    plate = render_plate(text, rear=rng.random() < 0.5, font=font)
    scale = rng.uniform(0.18, 0.5)
    pw = int(size[0] * scale)
    plate = plate.resize((pw, int(pw * 111 / 520)))
    angle = rng.uniform(-8, 8)
    mask = Image.new("L", plate.size, 255).rotate(angle, expand=True)  # keeps the corners transparent
    plate = plate.rotate(angle, expand=True)
    scene = random_background(rng, size)
    x = rng.randint(0, size[0] - plate.width)
    y = rng.randint(0, size[1] - plate.height)
    scene.paste(plate, (x, y), mask)
    scene = ImageEnhance.Brightness(scene).enhance(rng.uniform(0.6, 1.3))
    scene = scene.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
    cx, cy = (x + plate.width / 2) / size[0], (y + plate.height / 2) / size[1]
    return scene, text, (cx, cy, plate.width / size[0], plate.height / size[1])


def build_dataset(out: Path, n: int, val_share: float = 0.2, seed: int = 42) -> None:
    rng = random.Random(seed)
    font = load_font(80)
    rows = []
    for i in range(n):
        split = "val" if i < int(n * val_share) else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        scene, text, (cx, cy, w, h) = make_scene(rng, font)
        name = f"plate_{i:05d}"
        scene.save(out / "images" / split / f"{name}.jpg", quality=90)
        (out / "labels" / split / f"{name}.txt").write_text(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        rows.append((split, f"{name}.jpg", text))
    with open(out / "plates.csv", "w", newline="") as f:
        csv.writer(f).writerows([("split", "image", "plate"), *rows])
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build_dataset(Path(a.out), a.n, seed=a.seed)
    print(f"Wrote {a.n} images to {a.out}")
