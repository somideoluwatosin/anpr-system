# ANPR System - UK number plate recognition

![tests](https://github.com/somideoluwatosin/anpr-system/actions/workflows/tests.yml/badge.svg)

Reads UK vehicle number plates from images: **YOLOv8** finds the plate, **EasyOCR** reads the characters, and a **UK plate-format correction** step fixes the look-alike mistakes OCR makes. The model is trained and evaluated on **GitHub Actions**, so the whole pipeline is reproducible from one click.

## Results

From the latest training run (YOLOv8n fine-tuned for 5 epochs on 1,200 synthetic images, evaluated on 200 unseen ones):

| Stage | Result |
|---|---|
| Plate detection - mAP50 | **1.000** |
| Plate detection - mAP50-95 | **0.982** |
| Plates found in the test images | **100%** |
| Plate read exactly right - OCR only | **53.5%** |
| Plate read exactly right - **with UK format correction** | **68.5%** (+15 points) |

**What this shows:** detection is solved for this data; reading is the hard part. The correction step alone turns 30 extra plates in 200 from wrong to exactly right, with no extra model and no extra training.

**Honest caveat:** the data is synthetic (generated plates on simple backgrounds, in a standard font rather than the UK Charles Wright typeface), so detection is easier than on real road images. The numbers show the pipeline works and how much the correction helps, not real-world accuracy. Synthetic data keeps the repo free of real people's registrations.

## How it works

```mermaid
flowchart LR
  I[Image] --> D[YOLOv8n plate detector]
  D -->|crop| O[EasyOCR]
  O -->|raw text e.g. 0X65 KLM| C[UK format correction]
  C -->|OX65 KLM| R[Plate + confidence]
```

### UK format correction

UK plates follow fixed patterns, so each position must be a letter or a digit:

| Format | Pattern | Example |
|---|---|---|
| Current (2001 on) | `LL DD LLL` | AB12 CDE |
| Prefix (1983-2001) | `L DDD LLL` | A123 BCD |
| Suffix (1963-1983) | `LLL DDD L` | ABC 123D |

When OCR returns a digit where a letter must be (or the reverse), it is swapped for its look-alike: `0↔O`, `1↔I`, `2↔Z`, `5↔S`, `8↔B`, `6↔G`, `3→E`, `4↔A`, `7↔T`. Each format is tried and the one needing the **fewest** corrections wins; ties go to the current format. A genuine older plate like **A812 CDE** is recognised as a prefix plate and left alone rather than "fixed" into AB12 CDE.

## Project layout

```
anpr/plate_format.py   UK formats and OCR correction (no heavy dependencies)
anpr/synthetic.py      synthetic UK plate dataset in YOLO format
anpr/pipeline.py       detect -> crop -> OCR -> correct
scripts/train.py       fine-tune YOLOv8n
scripts/evaluate.py    end-to-end accuracy: detection, OCR only, with correction
tests/                 15 tests for formats, corrections and the dataset
```

## CI

- **tests** runs on every push (pytest, no GPU or model needed)
- **train model** runs on demand from the Actions tab: generates the dataset, trains YOLOv8n on CPU, evaluates the full pipeline, writes the results to the run summary and saves the model as an artifact

## Run it locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m anpr.synthetic --n 1500
python scripts/train.py --epochs 5
python scripts/evaluate.py
python -m anpr.pipeline path/to/car.jpg
```

## Next steps

- Train and test on a public real-world plate dataset
- Render synthetic plates in the Charles Wright font with motion blur and night lighting
- Fine-tune the OCR on plate crops, and add character-level confidence to the correction step
