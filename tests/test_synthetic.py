import random
import re

from anpr.plate_format import correct
from anpr.synthetic import build_dataset, random_plate


def test_random_plates_are_valid_current_format():
    rng = random.Random(1)
    for _ in range(200):
        p = random_plate(rng)
        assert re.fullmatch(r"[A-Z]{2}\d{2}[A-Z]{3}", p)
        assert correct(p).format == "current"


def test_dataset_labels_are_normalised(tmp_path):
    build_dataset(tmp_path, n=10)
    labels = list((tmp_path / "labels").rglob("*.txt"))
    assert len(labels) == 10
    for f in labels:
        cls, *box = f.read_text().split()
        assert cls == "0" and all(0 <= float(v) <= 1 for v in box)
    assert (tmp_path / "data.yaml").exists()
