"""توليد كل الرسومات من نتائج التجارب -> results/figures/*.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CACHE_DIR, FIG_DIR, RESULTS_DIR

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
TAGS = ["simple_cnn_noaug", "simple_cnn_aug", "mobilenet_v2_noaug", "mobilenet_v2_aug",
        "resnet18_noaug", "resnet18_aug"]
PRETTY = {"simple_cnn": "SimpleCNN", "mobilenet_v2": "MobileNetV2", "resnet18": "ResNet18"}
COLORS = {"simple_cnn": "#4C78A8", "mobilenet_v2": "#F58518", "resnet18": "#54A24B"}


def load():
    rows = []
    for tag in TAGS:
        f = RESULTS_DIR / f"{tag}_result.json"
        if f.exists():
            rows.append(json.loads(f.read_text(encoding="utf-8")))
    return rows


def pretty(tag):
    return PRETTY[tag.rsplit("_", 1)[0]] + (" +aug" if tag.endswith("_aug") else " base")


def fig_class_balance():
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    splits, normal, pneum = [], [], []
    for s in ["train", "val", "test"]:
        y = np.load(CACHE_DIR / f"{s}_labels.npy")
        splits.append(s)
        normal.append(int((y == 0).sum()))
        pneum.append(int((y == 1).sum()))
    x = np.arange(len(splits))
    ax.bar(x - 0.2, normal, 0.4, label="NORMAL", color="#4C78A8")
    ax.bar(x + 0.2, pneum, 0.4, label="PNEUMONIA", color="#E45756")
    for i, (a, b) in enumerate(zip(normal, pneum)):
        ax.text(i - 0.2, a + 30, str(a), ha="center", fontsize=8)
        ax.text(i + 0.2, b + 30, str(b), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(splits)
    ax.set_ylabel("images"); ax.set_title("Class balance per split")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "01_class_balance.png"); plt.close(fig)


def fig_samples():
    y = np.load(CACHE_DIR / "train_labels.npy")
    imgs = np.load(CACHE_DIR / "train_images.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.6))
    for row, cls in enumerate([0, 1]):
        idx = rng.choice(np.where(y == cls)[0], 4, replace=False)
        for ax, i in zip(axes[row], idx):
            ax.imshow(np.array(imgs[i]), cmap="gray")
            ax.set_title("NORMAL" if cls == 0 else "PNEUMONIA", fontsize=9)
            ax.axis("off")
    fig.suptitle("Sample chest X-rays from the dataset", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_samples.png"); plt.close(fig)


def fig_curves(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for r in rows:
        h = pd.DataFrame(r["history"])
        ls = "--" if r["augment"] else "-"
        axes[0].plot(h.epoch, h.val_auc, ls, marker="o", ms=3,
                     color=COLORS[r["model"]], label=pretty(r["tag"]))
        axes[1].plot(h.epoch, h.val_loss, ls, marker="o", ms=3,
                     color=COLORS[r["model"]], label=pretty(r["tag"]))
    axes[0].set_title("Validation AUC per epoch"); axes[0].set_xlabel("epoch")
    axes[1].set_title("Validation loss per epoch"); axes[1].set_xlabel("epoch")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "03_training_curves.png"); plt.close(fig)


def fig_metrics_bar(rows):
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    tags = [r["tag"] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(metrics)
    x = np.arange(len(tags))
    for j, (m, lab) in enumerate(zip(metrics, labels)):
        vals = [r["test_at_05"][m] for r in rows]
        ax.bar(x + j * w - 0.4 + w / 2, vals, w, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([pretty(t) for t in tags], rotation=15, ha="right")
    ax.set_ylim(0.5, 1.02); ax.set_ylabel("score on test set")
    ax.set_title("Test-set metrics at threshold 0.5")
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.42))
    fig.tight_layout(); fig.savefig(FIG_DIR / "04_metrics_bar.png"); plt.close(fig)


def fig_confusions(rows):
    n = len(rows)
    cols = 3
    rows_n = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.1 * cols, 2.8 * rows_n))
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, rows):
        t = r["test_at_05"]
        cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=10,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["pred N", "pred P"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["true N", "true P"], fontsize=8)
        ax.set_title(f"{pretty(r['tag'])}\nacc={t['accuracy']:.3f} F1={t['f1']:.3f}", fontsize=8)
        ax.grid(False)
    for ax in axes[len(rows):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices on the 624-image test set", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG_DIR / "05_confusion_matrices.png"); plt.close(fig)


def fig_roc(rows):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for r in rows:
        d = np.load(RESULTS_DIR / f"{r['tag']}_preds.npz")
        fpr, tpr, _ = roc_curve(d["test_true"], d["test_prob"])
        ls = "--" if r["augment"] else "-"
        ax.plot(fpr, tpr, ls, color=COLORS[r["model"]], lw=1.6,
                label=f"{pretty(r['tag'])} (AUC {r['test_at_05']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="gray", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_roc_curves.png"); plt.close(fig)


def fig_aug_delta(rows):
    by = {(r["model"], r["augment"]): r for r in rows}
    models = [m for m in ["simple_cnn", "mobilenet_v2", "resnet18"] if (m, True) in by and (m, False) in by]
    metrics = ["accuracy", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Recall", "F1", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.8 / len(metrics)
    x = np.arange(len(models))
    for j, (m, lab) in enumerate(zip(metrics, labels)):
        d = [by[(mm, True)]["test_at_05"][m] - by[(mm, False)]["test_at_05"][m] for mm in models]
        ax.bar(x + j * w - 0.4 + w / 2, d, w, label=lab)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([PRETTY[m] for m in models])
    ax.set_ylabel("augmented − baseline (test score)")
    ax.set_title("Effect of augmentation (same data, same seed)")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_aug_delta.png"); plt.close(fig)


def fig_efficiency(rows):
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for r in rows:
        ax.scatter(r["size_mb"], r["test_at_05"]["f1"], s=r["train_time_sec"] / 4 + 30,
                   color=COLORS[r["model"]], alpha=0.8,
                   marker="o" if not r["augment"] else "^", edgecolor="black", linewidth=0.5)
        ax.annotate(pretty(r["tag"]), (r["size_mb"], r["test_at_05"]["f1"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("model size (MB, log scale)")
    ax.set_ylabel("test F1")
    ax.set_title("Accuracy vs model size (bubble = training time)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "08_efficiency.png"); plt.close(fig)


def fig_threshold(best):
    d = np.load(RESULTS_DIR / f"{best['tag']}_preds.npz")
    thrs = np.linspace(0.05, 0.95, 91)
    from sklearn.metrics import f1_score, precision_score, recall_score
    f1s, ps, rs = [], [], []
    for t in thrs:
        pred = (d["val_prob"] >= t).astype(int)
        f1s.append(f1_score(d["val_true"], pred, zero_division=0))
        ps.append(precision_score(d["val_true"], pred, zero_division=0))
        rs.append(recall_score(d["val_true"], pred, zero_division=0))
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(thrs, f1s, label="F1", lw=2)
    ax.plot(thrs, ps, label="Precision", ls="--")
    ax.plot(thrs, rs, label="Recall", ls=":")
    ax.axvline(best["val_best_threshold"], color="red", lw=1,
               label=f"chosen = {best['val_best_threshold']:.2f}")
    ax.set_xlabel("decision threshold"); ax.set_ylabel("score on validation set")
    ax.set_title(f"Threshold tuning on validation — {pretty(best['tag'])}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "09_threshold.png"); plt.close(fig)


def fig_errors(best):
    import torch
    from dataset import XRayDataset
    from models import build_model
    d = np.load(RESULTS_DIR / f"{best['tag']}_preds.npz")
    probs = d["test_prob"]
    ds = XRayDataset("test")
    model = build_model(best["model"], pretrained=False)
    model.load_state_dict(torch.load(RESULTS_DIR / f"{best['tag']}_best.pt", map_location="cpu"))
    model.eval()
    thr = 0.5
    pred = (probs >= thr).astype(int)
    fp = np.where((pred == 1) & (d["test_true"] == 0))[0]
    fn = np.where((pred == 0) & (d["test_true"] == 1))[0]
    picks = [("false positive", i) for i in fp[:3]] + [("false negative", i) for i in fn[:3]]
    if not picks:
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(2.4 * len(picks), 2.9))
    axes = np.atleast_1d(axes)
    for ax, (kind, i) in zip(axes, picks):
        ax.imshow(np.array(ds.images[i]), cmap="gray")
        ax.set_title(f"{kind}\np={probs[i]:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Misclassified test images — {pretty(best['tag'])}", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_DIR / "10_errors.png"); plt.close(fig)


def main():
    rows = load()
    if not rows:
        print("مفيش نتائج لسه")
        return
    fig_class_balance()
    fig_samples()
    fig_curves(rows)
    fig_metrics_bar(rows)
    fig_confusions(rows)
    fig_roc(rows)
    if any(r["augment"] for r in rows) and any(not r["augment"] for r in rows):
        fig_aug_delta(rows)
    fig_efficiency(rows)
    best = max(rows, key=lambda r: (r["test_at_05"]["f1"], r["test_at_05"]["roc_auc"]))
    fig_threshold(best)
    fig_errors(best)
    print("الرسومات اتعملت:", sorted(p.name for p in FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
