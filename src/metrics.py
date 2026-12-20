"""حساب المقاييس: دقة، precision/recall/F1، AUC، مصفوفة الالتباس، ونقطة تشغيل مثلى."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y_true)),
    }


def best_threshold(y_true, y_prob):
    """نقطة التشغيل اللي بتعطي أعلى F1 على مجموعة التحقق."""
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    f1s = [f1_score(y_true, (np.asarray(y_prob) >= t).astype(int), zero_division=0) for t in thr]
    i = int(np.argmax(f1s))
    return float(thr[i]), float(f1s[i])
