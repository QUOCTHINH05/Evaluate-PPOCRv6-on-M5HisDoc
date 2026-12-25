# SN14 / Chinese OCR on M5HisDoc

**Protocol A** (line crops): stock PP-OCRv6 baseline versus a proposed method that rectifies each label polygon and fine-tunes the recognizer on those crops.

## Group

| Name                 | Student ID |
| -------------------- | ---------- |
| Đỗ Quốc Thịnh        | 23120089   |
| Cù Văn Nhựt          | 23120153   |
| Đặng Nguyễn Thái Đạt | 23120227   |

---

## 1. Problem and method

We follow **Protocol A** from the course guideline. Each text line is cropped from the official M5HisDoc polygon or box labels, then recognition runs on those crops only. The baseline and the proposed method share the same pages, the same label polygons, and the same AR scorer. The baseline uses stock PP-OCRv6. The proposed method improves that stack with rectified crops and a fine-tuned recognizer. We report character Accuracy Rate (AR) separately on M5HisDoc-H (Hard) and M5HisDoc-R (Regular).

$$
\mathrm{AR}(\%) = 100 \times \left[1 - \frac{S + D + I}{N}\right]
$$

\(N\) is the number of ground-truth characters. \(S\), \(D\), and \(I\) are substitutions, deletions, and insertions from character-level edit distance. The same scorer is used for both methods.

This work follows **Track 1: Improve PP-OCRv6**: beat our own self-run PP-OCRv6 baseline under identical conditions, and report the gaps on H and on R.

### 1.1 Baseline (stock PP-OCRv6 on bounding-box crops)

Stock **PP-OCRv6_medium_rec** via PaddleOCR 3.8.0 and paddlepaddle 3.2.0 on CPU. Each line crop is the **axis-aligned bounding box** of the label polygon (min and max \(x\), \(y\)). Tall crops (height much larger than width) are rotated once by 90° so the recognizer sees a horizontal strip. The baseline uses no fine-tuning and no polygon rectification.

### 1.2 Proposed method (rectified crops + fine-tuned recognizer)

The proposed method changes two parts of the Protocol A pipeline:

1. **Perspective rectification of the label polygon.** The label polygon is warped to a straight rectangle with `cv2.getPerspectiveTransform` and `warpPerspective` (white border). Four-point labels are corner-ordered directly. Labels with more than four points (common on H) use the minimum-area rectangle of the polygon. Crops are written to `01_data/crops_quad/` with manifests `manifest_*_quad.jsonl` (`02_code/scripts/crop_lines.py --crop-mode quad`; config default `crop_mode: "quad"`).

2. **Fine-tuned recognizer on rectified crops.** Starting from stock `PP-OCRv6_medium_rec`, the recognizer was fine-tuned on rectified line crops from the official train split (202,736 lines, both R and H). Training ran on a separate GPU environment (PaddlePaddle 3.3, cu129) in stages: a 19k-line sample for 3 epochs at learning rate $1 \times 10^{-4}$\; two full-data passes in 50k-line chunks at $5 \times 10^{-5}$ and $3 \times 10^{-5}$; then a final CTC-only pass at $3 \times 10^{-5}$ (NRTR loss weight set to 0, to test whether its 25-character label truncation drove deletions). The exported inference model is in `02_code/models/ft_ctc_final/` and runs on the same CPU inference stack as the baseline. Tall crops use the same 90° rule (`rotate: auto`). Soft contrast (grayscale percentile autocontrast) was tried and rejected: on expanded validation, stock scored 79.87 / 81.26 with soft contrast versus 79.72 / 81.45 without it, and soft contrast also hurt the fine-tuned model. The final method applies no image preprocessing before recognition.

**Why rectification helps.** H pages are geometrically transformed, so line polygons are slanted. An axis-aligned box around a slanted line also covers parts of neighbouring columns, and the text stays slanted after the 90° rotation, so the recognizer can see several interleaved lines. Rectification removes both problems using only the polygon that Protocol A already supplies for cropping. On R, polygons are already nearly axis-aligned (median validation crop width 79 px on R versus 272 px on H), so rectification changes little there. That pattern matches the results in Section 3.

Other variants (full contrast, sharpening, binarization, padding, upscaling, wider or taller recognizer input, score-based ensembling, and character substitution maps) were evaluated on validation and discarded when they failed to transfer. Section 4.2 summarises the retained ablation. The two changes that survive validation are rectification (large effect on H) and domain fine-tuning (further gain on expanded validation: stock H 79.72 / R 81.45 to fine-tuned H 86.78 / R 87.03).

---

## 2. Experimental setup

**Data.** M5HisDoc is placed at `data/M5HisDoc` under the root (`m5hisdoc_root` in `02_code/configs/default.yaml`). The dataset itself is not included in the ZIP. Evaluation uses the **full official test split**: 1,000 pages in `01_data/test_ids.txt`, each in Regular and Hard form, for **51,175 H lines + 51,175 R lines** (102,350 crops; $N = 543{,}751$ characters per split). `crop_lines.py` writes bounding-box crops to `01_data/crops/` for the baseline and rectified crops to `01_data/crops_quad/` for the proposed method, with manifests `01_data/manifest_test.jsonl` and `01_data/manifest_test_quad.jsonl`.

**Validation protocol.** Configurations were selected on validation data. An expanded validation set of 20 pages was sampled every 50th page ID across the official validation range (`image_1000` to `image_1950`, 2,402 lines). Stock recognition scores H 79.72 / R 81.45 there; per-page AR ranges from about 56% to 95% by source edition. Candidates were compared on this set (`04_results/ablation_expanded_val.csv`). The test split was held out for the final numbers. Variants that looked strong on a few pages but failed across editions were discarded (Section 4.2). The proposed recognizer was fine-tuned on rectified crops from the full official train split (202,736 lines), with checkpoint selection on expanded validation.

**Software.** Inference and scoring: Python 3.12.10, Windows, CPU; paddlepaddle 3.2.0; paddleocr 3.8.0; stock `PP-OCRv6_medium_rec` for the baseline; fine-tuned export in `02_code/models/ft_ctc_final/` for the proposed method. Training used a separate venv with paddlepaddle-gpu 3.3.0 (cu129). Entry points: `02_code/scripts/crop_lines.py`, `02_code/predict.py`, `02_code/evaluate_ar.py`, `02_code/scripts/make_comparison.py`, `02_code/scripts/finetune_rec_simple.py`, and the chunked training configs in `02_code/configs/finetune_full/`.

---

## 3. Results (Protocol A, full official test)

| Method                                             | Source              | AR on H (%) | AR on R (%) |
| -------------------------------------------------- | ------------------- | ----------- | ----------- |
| PP-OCRv6 baseline (bounding-box crops)             | Self-run, full test | 63.34       | 79.48       |
| Proposed (rectified crops + fine-tuned recognizer) | Self-run, full test | **86.12**   | **87.04**   |
| Ma et al. (published reference)                    | M5HisDoc Table 4    | 90.83       | 92.10       |

**Track 1 deltas** (proposed minus baseline): H **+22.78** pp, R **+7.56** pp.

Edit counts on the full test:

| Method   | Split | S       | D      | I     |
| -------- | ----- | ------- | ------ | ----- |
| Baseline | H     | 120,981 | 77,102 | 1,253 |
| Baseline | R     | 95,717  | 14,736 | 1,131 |
| Proposed | H     | 39,227  | 35,792 | 448   |
| Proposed | R     | 33,731  | 36,276 | 451   |

Most of the H gain over the bounding-box baseline comes from rectification, which removes neighbour-column contamination and slant on Hard crops (Section 4.1). Fine-tuning on rectified full-train crops then cuts most remaining substitutions (expanded validation: stock H 79.72 / R 81.45 to fine-tuned H 86.78 / R 87.03), with more deletions in return (Section 4.1).

---

## 4. Analysis

### 4.1 Error patterns

Bounding-box cropping fails on slanted H lines in two ways.

1. **Neighbour-column contamination.** Example (validation, H `image_1000` line 1): the bounding box is 286×997 px and contains three columns of text, while the Regular version of the same line is 61×1013 px. The baseline predicts an empty string. After rectification the crop is 53×1012 px with a single straight column, and the recognizer reads the line correctly. Crops below are rotated 90° for display.

![H image_1000 line 1: bounding-box crop vs rectified crop vs Regular bounding-box crop](01_data/figures/ex_image1000_line1_compare.png)

2. **Residual slant.** Even when neighbouring columns are mostly excluded, slanted text after rotation still causes substitutions.

Remaining errors of the proposed method on the full test are mainly deletions of rare glyphs and variant-glyph substitutions. Example, H `image_2002` line 1 (rectified crop used by the proposed method, rotated 90° for display):

![H image_2002 line 1 rectified crop](01_data/figures/ex_image2002_H_line1_quad.png)

- Ground truth: `𫝆上皇帝祝延聖壽内外臣僚同資禄位都㑹首顔徽曽𦀡陶瑴張嗣林桷陳芳林昭`
- Prediction: `上皇帝祝延聖壽内外臣僚同資祿位都顏徽曽結陶轂張嗣林陳芳林昭`

The opening rare glyph and several uncommon glyphs are dropped or substituted, with traditional and variant character-form differences.

Of the 102,350 test lines, **47,154** are read perfectly by the proposed method. Baseline deletions concentrate on H (D = 77,102 of 199,336 total edits), consistent with empty outputs from polluted slanted boxes. The fine-tuned model trades deletions back in (H D = 35,792) for far fewer substitutions (H S from 120,981 to 39,227), for a large net gain on both splits.

### 4.2 Validation ablation and discarded variants

On expanded validation (20 pages across the official range, 2,402 rectified lines), stock recognition scores H 79.72 / R 81.45. Per-page AR ranges from about 56% to 95% by source edition. Image-level variants were mostly neutral or negative:

| Variant                     | AR_H  | AR_R  |
| --------------------------- | ----- | ----- |
| Stock (none / auto)         | 79.72 | 81.45 |
| Soft contrast               | 79.87 | 81.26 |
| Soft + sharp score ensemble | 80.10 | 81.47 |
| Full contrast               | 79.69 | 81.36 |
| Padding 8 px                | 78.32 | 79.78 |

Rotation ensembling stayed at or below stock. Sharpening and binarization looked better on individual easy pages but were brittle across editions (binarization especially, under different ink and scan conditions) and were discarded. Full numbers are in `04_results/ablation_expanded_val.csv`.

A train-derived character substitution map was also tested. It was built from baseline predictions on a 50-page train sample across the official train range (5,556 lines; stock AR H 76.27 / R 79.70), keeping mappings with at least 5 occurrences and at least 0.6 precision. On expanded validation it was neutral (H 79.70 / R 81.46 versus stock 79.72 / 81.45). On fine-tuned predictions it hurt both splits, because variant-glyph conventions differ by source edition. It was discarded.

Two earlier ideas were abandoned: splitting long lines into overlapping chunks (validation H 60.99 / R 60.77, merging failures) and wider or taller recognizer inputs (320 to 640 px width; H 91.55 / R 91.69 on the easy first validation pages only; not retained).

Fine-tuning on rectified crops was scaled on GPU (separate Paddle 3.3 cu129 venv). CPU training measured about 0.28 samples/s and was abandoned; GPU training ran at about 45 samples/s. Progression on expanded validation (2,402 lines):

| Stage                                  | AR_H  | AR_R  |
| -------------------------------------- | ----- | ----- |
| Stock                                  | 79.72 | 81.45 |
| Fine-tuned on 19k-line sample          | 81.85 | 82.94 |
| After full-data pass 1 (202,736 lines) | 86.06 | 86.27 |
| After full-data pass 2                 | 86.63 | 86.91 |
| After CTC-only full-data pass (final)  | 86.78 | 87.03 |

The CTC-only pass barely changed deletions (expanded validation D = 654 / 685 versus 704 / 733 for pass 2), so NRTR truncation was not the main cause of deletions. The fine-tuned model trades substitutions for deletions. Gains flattened in the last pass (+0.15 / +0.12).

Both the pass-2 checkpoint and the final CTC checkpoint were evaluated on the full official test (102,350 lines; final predictions in `03_predictions/proposed_method.jsonl`):

| Checkpoint       | AR_H  | AR_R  |
| ---------------- | ----- | ----- |
| Pass 2           | 85.76 | 86.63 |
| Final CTC (used) | 86.12 | 87.04 |

### 4.3 Limitations and bonus claim

Section 3 reports the **full official test split** (1,000 pages, both splits). That is the basis for the **Track 1: Improve PP-OCRv6** bonus request: the proposed method beats our own PP-OCRv6 baseline by +22.78 points on H and +7.56 points on R under identical pages, labels, and scorer.

Expanded validation (stock H 79.72 / R 81.45 over 20 spread pages) shows wide page-level difficulty (about 56% to 95% AR). A few pages are not representative, which is why every headline number here is a full-test measurement. Further gains would likely need longer training (the last full pass added only about 0.15 points on expanded validation) or a stronger base recognizer.

---

## 5. Conclusion

We implemented Protocol A end to end: shared pages and label polygons, a stock PP-OCRv6 baseline, and a shared AR scorer. The proposed method improves two steps: warping each label polygon to a straight rectangle instead of taking its axis-aligned bounding box, and fine-tuning the recognizer on rectified crops from the full official train split.

On the full official test this raises the self-run baseline from H 63.34% / R 79.48% to H 86.12% / R 87.04% (**+22.78** pp on H, **+7.56** pp on R). Stronger preprocessing, character maps, and ensembling were evaluated on validation and discarded when they failed to transfer.

Artifacts for re-scoring: `03_predictions/`, `04_results/comparison.csv`, `04_results/ablation_expanded_val.csv`, `02_code/models/ft_ctc_final/`, and `02_code/configs/finetune_full/`.

---

## References

1. M5HisDoc dataset and Ma et al. Table 4.
2. PaddleOCR / PP-OCRv6 documentation.
