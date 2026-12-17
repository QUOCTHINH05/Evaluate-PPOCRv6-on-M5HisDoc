# Chinese OCR on M5HisDoc

## Group

| Name                 | Student ID |
| -------------------- | ---------- |
| Đỗ Quốc Thịnh        | 23120089   |
| Cù Văn Nhựt          | 23120153   |
| Đặng Nguyễn Thái Đạt | 23120227   |

| Field        | Value                                                                                                                   |
| ------------ | ----------------------------------------------------------------------------------------------------------------------- |
| Course topic | Chinese OCR                                                                                                             |
| Protocol     | Line crops from official M5HisDoc labels                                                                                |
| Baseline     | Stock PP-OCRv6_medium_rec (recognition only on crops)                                                                   |
| Proposed     | Line crops perspective-rectified from the label polygon, plus a PP-OCRv6_medium_rec checkpoint fine-tuned on full-train rectified crops (weights in `02_code/models/ft_ctc_final/`) |

## Environment

Python **3.12** (as `python` on PATH, check with `python --version`).

```powershell
$py = "python"
& $py -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
& $py -m pip install -r 02_code/requirements.txt
```

Recorded stack for this submission:

- Python 3.12.10, Windows, CPU
- paddlepaddle 3.2.0, paddleocr 3.8.0
- Recognition checkpoint: `PP-OCRv6_medium_rec` (PaddleX official cache)

## Dataset path

`m5hisdoc_root` in `02_code/configs/default.yaml` is set to `data/M5HisDoc`, relative to this submission folder. Place the extracted class M5HisDoc data there (the dataset itself is not included in the ZIP).

Expected layout (under `data/M5HisDoc/`):

```text
data/M5HisDoc/
  M5HisDoc_regular/   # R
    images/
    label_textline/
  M5HisDoc_hard/      # H
    images/
    label_textline/
  split_train.txt
  split_val.txt
  split_test.txt
```

This package’s scored run uses the **full official test split** (1,000 pages listed in `01_data/test_ids.txt`, same IDs for H and R; 102,350 lines total).

## Reproduce predictions and AR

From this folder:

```powershell
$py = "python"

# Crop Protocol A lines, bounding-box mode for the baseline
# (writes 01_data/crops and manifest_test.jsonl)
& $py 02_code/scripts/crop_lines.py --config 02_code/configs/default.yaml --split test --crop-mode bbox --project-root .

# Crop Protocol A lines, rectified mode for the proposed method
# (writes 01_data/crops_quad and manifest_test_quad.jsonl)
& $py 02_code/scripts/crop_lines.py --config 02_code/configs/default.yaml --split test --crop-mode quad --project-root .

# Baseline (stock recognizer on bounding-box crops)
& $py 02_code/predict.py --config 02_code/configs/default.yaml --method baseline `
  --manifest 01_data/manifest_test.jsonl --out 03_predictions/ppocrv6_baseline.jsonl --project-root .

# Proposed (stock recognizer on rectified crops)
& $py 02_code/predict.py --config 02_code/configs/default.yaml --method proposed `
  --manifest 01_data/manifest_test_quad.jsonl --out 03_predictions/proposed_method.jsonl --project-root .

# AR (shared scorer, each prediction file against its own manifest)
& $py 02_code/evaluate_ar.py --manifest 01_data/manifest_test.jsonl `
  --pred 03_predictions/ppocrv6_baseline.jsonl --out 04_results/baseline_ar.csv
& $py 02_code/evaluate_ar.py --manifest 01_data/manifest_test_quad.jsonl `
  --pred 03_predictions/proposed_method.jsonl --out 04_results/proposed_ar.csv
& $py 02_code/scripts/make_comparison.py --baseline 04_results/baseline_ar.csv `
  --proposed 04_results/proposed_ar.csv --out 04_results/comparison.csv
```

One-shot subset helper (quad crops for both methods + AR; note this helper's baseline is the rectified-crop stock run, not the bounding-box baseline in the table below):

```powershell
& $py 02_code/scripts/run_subset_pipeline.py --config 02_code/configs/default.yaml --method both
```

## Prediction JSONL schema

```json
{"split":"R","page_id":"image_2000","line_id":"0","pred":"...","score":0.95}
```

Always emit a row even when `pred` is empty.

## Results (full official test self-run)

| Method                     | Source           | AR_H (%) | AR_R (%) |
| -------------------------- | ---------------- | -------- | -------- |
| PP-OCRv6 baseline (bounding-box crops) | Self-run | 63.34 | 79.48 |
| Proposed (rectified crops + fine-tuned checkpoint) | Self-run | 86.12 | 87.04 |
| Ma et al.                  | M5HisDoc Table 4 | 90.83    | 92.10    |

See `report.pdf` for method details, fine-tune attempt notes, and error analysis.

## References

- M5HisDoc: https://github.com/HCIILAB/M5HisDoc
- PaddleOCR / PP-OCRv6 docs
