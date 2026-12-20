# Computer Vision Project — Chest X-Ray Classification (Normal / Pneumonia)

Implementation and comparison (Approach 2): three models plus the effect of data augmentation,
on the same data, with the same split and the same random seed, with a submission-ready
English report (DOCX + PDF).

## Dataset
**Chest X-Ray Images (Pneumonia)** — Kermany et al., 2018 (the same data as the Kaggle set
`paultimothymooney/chest-xray-pneumonia`). It is downloaded here from the Parquet copy on
Hugging Face: `hf-vision/chest-xray-pneumonia`.

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| train | 1,142 | 3,309 | 4,451 |
| val | 199 | 566 | 765 |
| test | 234 | 390 | 624 |

- The test set is the official one, left as it is.
- Validation is drawn from the training set (15%) with a **patient-level split** (every image of
  the same patient sits on one side).
- The official validation set (16 images) is excluded because it is far too small to judge on.

## Models
| Model | Parameters | Size | Note |
|---|---|---|---|
| SimpleCNN | 294,129 | 1.2 MB | from scratch, baseline |
| MobileNetV2 | 2,225,153 | 8.9 MB | transfer learning from ImageNet |
| ResNet18 | 11,177,025 | 44.7 MB | transfer learning from ImageNet |

Every model is trained twice: without augmentation and with augmentation (rotation ±8°,
translation 6%, zoom 0.9–1.08, brightness/contrast 15%). There is no horizontal flip, because
flipping an X-ray flips the anatomy of the chest.

## Running
```bash
pip install -r requirements.txt
python src/download_data.py                  # ~1.2 GB from Hugging Face
python src/prepare_data.py                   # numpy cache + train/val/test split
python src/run_experiments.py --epochs 8     # 6 experiments, ~2 hours on one CPU core
python src/make_figures.py                   # the figures
python src/report_builder_en.py              # the English report (DOCX)
soffice --headless --convert-to pdf report/Ahmed_Hossam_CV_Project.docx
```

A single experiment:
```bash
python src/train.py --model resnet18 --aug basic --epochs 8
```

## Outputs
- `results/metrics.csv` — summary table for every experiment
- `results/<tag>_result.json` — all metrics, details and training curves
- `results/<tag>_preds.npz` — the model's probabilities on validation and test
- `results/<tag>_best.pt` — best-epoch weights (by validation AUC)
- `results/figures/` — all the figures
- `report/Ahmed_Hossam_CV_Project.docx` / `.pdf` — the English report
- `report/Report_Arabic_Version.docx` / `.pdf` — the original Arabic report

## Environment it was run on
PyTorch 2.14.1 (CPU), no GPU, one processor core, 2 GB RAM. Training is at 96×96 grayscale
so that it is possible on a CPU. Every number in the report comes from a real training run in
this environment.
