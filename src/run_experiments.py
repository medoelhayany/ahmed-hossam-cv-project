"""تشغيل كل التجارب: 3 موديلات × (بدون/مع augmentation) على نفس التقسيمة،
ثم كتابة جدول ملخص في results/metrics.csv و results/summary.json.

    python src/run_experiments.py                # كل التجارب
    python src/run_experiments.py --epochs 8
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED
from train import run_one

MODELS = ["simple_cnn", "mobilenet_v2", "resnet18"]
AUGS = [False, True]

FIELDS = ["tag", "model", "augment", "params", "size_mb", "train_time_sec",
          "epoch_sec_mean", "infer_ms_per_img",
          "test_acc", "test_precision", "test_recall", "test_f1", "test_specificity",
          "test_auc", "tn", "fp", "fn", "tp",
          "test_acc_t", "test_precision_t", "test_recall_t", "test_f1_t", "threshold_t",
          "val_auc", "epochs"]


def row_from(result):
    t = result["test_at_05"]
    tt = result["test_at_val_threshold"]
    return {
        "tag": result["tag"], "model": result["model"], "augment": result["augment"],
        "params": result["params"], "size_mb": result["size_mb"],
        "train_time_sec": result["train_time_sec"], "epoch_sec_mean": result["epoch_sec_mean"],
        "infer_ms_per_img": result["infer_ms_per_img"],
        "test_acc": round(t["accuracy"], 4), "test_precision": round(t["precision"], 4),
        "test_recall": round(t["recall"], 4), "test_f1": round(t["f1"], 4),
        "test_specificity": round(t["specificity"], 4), "test_auc": round(t["roc_auc"], 4),
        "tn": t["tn"], "fp": t["fp"], "fn": t["fn"], "tp": t["tp"],
        "test_acc_t": round(tt["accuracy"], 4), "test_precision_t": round(tt["precision"], 4),
        "test_recall_t": round(tt["recall"], 4), "test_f1_t": round(tt["f1"], 4),
        "threshold_t": round(result["val_best_threshold"], 3),
        "val_auc": round(result["val_at_05"]["roc_auc"], 4), "epochs": result["epochs"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--augs", default="none,basic")
    a = ap.parse_args()
    models = a.models.split(",")
    augs = [x == "basic" for x in a.augs.split(",")]

    rows = []
    t0 = time.time()
    for m in models:
        for aug in augs:
            tag = f"{m}_{'aug' if aug else 'noaug'}"
            print(f"\n=== {tag} ===", flush=True)
            res = run_one(m, aug, epochs=a.epochs, seed=SEED, tag=tag)
            rows.append(row_from(res))
            with open(RESULTS_DIR / "metrics.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nخلصت {len(rows)} تجربة في {(time.time()-t0)/60:.1f} دقيقة", flush=True)


if __name__ == "__main__":
    main()
