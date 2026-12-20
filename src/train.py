"""تدريب موديل واحد وتقييمه. يُستدعى من run_experiments.py أو من سطر الأوامر.

مثال:
    python src/train.py --model resnet18 --aug basic --epochs 6
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASS_NAMES, IMG_SIZE, RESULTS_DIR, SEED
from dataset import XRayDataset, class_weights
from metrics import best_threshold, compute_metrics
from models import build_model, model_size_mb, param_count

torch.set_num_threads(1)   # المعالج هنا نواة واحدة


def predict(model, loader):
    model.eval()
    probs, ys = [], []
    t0 = time.time()
    with torch.no_grad():
        for x, y in loader:
            logits = model(x).view(-1)
            probs.append(torch.sigmoid(logits).numpy())
            ys.append(y.numpy())
    dt = time.time() - t0
    n = sum(len(p) for p in probs)
    return np.concatenate(ys), np.concatenate(probs), dt / max(n, 1)


def run_one(model_name="simple_cnn", augment=False, epochs=6, lr=None,
            batch_size=32, seed=SEED, tag=None, img_size=IMG_SIZE, verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tag = tag or f"{model_name}_{'aug' if augment else 'noaug'}"
    lr = lr if lr is not None else (1e-3 if model_name == "simple_cnn" else 3e-4)

    train_ds = XRayDataset("train", augment=augment, img_size=img_size)
    val_ds = XRayDataset("val", augment=False, img_size=img_size)
    test_ds = XRayDataset("test", augment=False, img_size=img_size)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(model_name, pretrained=(model_name != "simple_cnn"))
    n_params, size_mb = param_count(model), model_size_mb(model)
    w = class_weights(np.load(Path(train_ds.images.filename).with_name("train_labels.npy")))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=w[1].reshape(1))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    history = []
    best_auc, best_state = -1.0, None
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        tot_loss, correct, seen = 0.0, 0, 0
        for x, y in train_dl:
            opt.zero_grad()
            logits = model(x).view(-1)
            loss = loss_fn(logits, y.float())
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            correct += ((torch.sigmoid(logits) >= 0.5).long() == y).sum().item()
            seen += len(y)
        sched.step()
        y_val, p_val, _ = predict(model, val_dl)
        vm = compute_metrics(y_val, p_val, 0.5)
        row = {"epoch": ep, "train_loss": tot_loss / seen, "train_acc": correct / seen,
               "val_loss": float(-np.mean(y_val * np.log(p_val + 1e-7) +
                                          (1 - y_val) * np.log(1 - p_val + 1e-7))),
               "val_acc": vm["accuracy"], "val_f1": vm["f1"], "val_auc": vm["roc_auc"],
               "epoch_sec": time.time() - t_ep}
        history.append(row)
        if verbose:
            print(f"  ep{ep}: loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | "
                  f"val acc {row['val_acc']:.3f} f1 {row['val_f1']:.3f} auc {row['val_auc']:.3f} "
                  f"({row['epoch_sec']:.0f}s)", flush=True)
        if row["val_auc"] > best_auc:
            best_auc = row["val_auc"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t_start

    if best_state is not None:
        model.load_state_dict(best_state)

    y_val, p_val, val_ms = predict(model, val_dl)
    y_te, p_te, test_ms = predict(model, test_dl)
    thr_star, f1_star = best_threshold(y_val, p_val)

    result = {
        "tag": tag, "model": model_name, "augment": bool(augment),
        "epochs": epochs, "lr": lr, "batch_size": batch_size, "seed": seed,
        "img_size": img_size,
        "params": int(n_params), "size_mb": round(size_mb, 2),
        "train_time_sec": round(train_time, 1),
        "epoch_sec_mean": round(float(np.mean([h["epoch_sec"] for h in history])), 1),
        "infer_ms_per_img": round(test_ms * 1000, 3),
        "val_at_05": compute_metrics(y_val, p_val, 0.5),
        "val_best_threshold": thr_star, "val_best_f1": f1_star,
        "test_at_05": compute_metrics(y_te, p_te, 0.5),
        "test_at_val_threshold": compute_metrics(y_te, p_te, thr_star),
        "history": history,
    }
    (RESULTS_DIR / f"{tag}_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(RESULTS_DIR / f"{tag}_preds.npz", val_true=y_val, val_prob=p_val,
             test_true=y_te, test_prob=p_te)
    torch.save(model.state_dict(), RESULTS_DIR / f"{tag}_best.pt")
    if verbose:
        t = result["test_at_05"]
        print(f"  النتيجة على الاختبار (عتبة 0.5): acc {t['accuracy']:.3f} "
              f"P {t['precision']:.3f} R {t['recall']:.3f} F1 {t['f1']:.3f} AUC {t['roc_auc']:.3f}")
        print(f"  زمن التدريب {train_time/60:.1f} دقيقة، حجم الموديل {size_mb:.1f} MB", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="simple_cnn", choices=["simple_cnn", "resnet18", "mobilenet_v2"])
    ap.add_argument("--aug", default="none", choices=["none", "basic"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    run_one(a.model, a.aug == "basic", a.epochs, a.lr, a.batch_size, a.seed, a.tag, a.img_size)


if __name__ == "__main__":
    main()
