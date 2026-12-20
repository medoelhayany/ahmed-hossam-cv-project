"""تدريب قابل للاستكمال (resume) بميزانية زمنية لكل تشغيل.

البيئة هنا بتوقف العمليات الخلفية، فالتدريب بيتقسم لدفعات: كل تشغيل يكمّل من آخر
checkpoint ويدرّب لحد ما الميزانية الزمنية تخلص، وبعدها يحفظ ويخرج.

    python src/train_budget.py --img-size 96 --subset 2600 --epochs 3 --budget 50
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
from config import IMG_SIZE, RESULTS_DIR, SEED
from dataset import XRayDataset, class_weights
from metrics import best_threshold, compute_metrics
from models import build_model, model_size_mb, param_count

torch.set_num_threads(1)

CONFIGS = [("simple_cnn", False), ("simple_cnn", True),
           ("mobilenet_v2", False), ("mobilenet_v2", True),
           ("resnet18", False), ("resnet18", True)]


def tag_of(model, aug):
    return f"{model}_{'aug' if aug else 'noaug'}"


def predict(model, loader):
    model.eval()
    probs, ys = [], []
    t0 = time.time()
    with torch.no_grad():
        for x, y in loader:
            probs.append(torch.sigmoid(model(x).view(-1)).numpy())
            ys.append(y.numpy())
    dt = time.time() - t0
    n = sum(len(p) for p in probs)
    return np.concatenate(ys), np.concatenate(probs), dt / max(n, 1)


def build_loaders(args, augment):
    train_ds = XRayDataset("train", augment=augment, img_size=args.img_size, subset_n=args.subset)
    val_ds = XRayDataset("val", augment=False, img_size=args.img_size)
    test_ds = XRayDataset("test", augment=False, img_size=args.img_size)
    g = torch.Generator().manual_seed(SEED)
    return (DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, generator=g),
            DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0),
            DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0))


def run_chunk(args):
    t_call = time.time()
    for model_name, augment in CONFIGS:
        tag = tag_of(model_name, augment)
        out_json = RESULTS_DIR / f"{tag}_result.json"
        if out_json.exists():
            continue
        ck_path = RESULTS_DIR / f"ckpt_{tag}.pt"
        train_dl, val_dl, test_dl = build_loaders(args, augment)
        model = build_model(model_name, pretrained=(model_name != "simple_cnn"))
        w = class_weights(np.load(Path(train_dl.dataset.images.filename).with_name("train_labels.npy")))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=w[1].reshape(1))
        lr = args.lr or (1e-3 if model_name == "simple_cnn" else 3e-4)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
        history, best_auc, best_state, epoch_done = [], -1.0, None, 0
        if ck_path.exists():
            ck = torch.load(ck_path, map_location="cpu")
            if ck.get("epochs") == args.epochs and ck.get("img_size") == args.img_size and ck.get("subset") == args.subset:
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                sched.load_state_dict(ck["sched"])
                history, best_auc, best_state, epoch_done = ck["history"], ck["best_auc"], ck["best_state"], ck["epoch_done"]
                print(f"[{tag}] استكمال من epoch {epoch_done}", flush=True)
            else:
                print(f"[{tag}] إعدادات مختلفة -> إعادة من الأول", flush=True)

        t_start = time.time()
        while epoch_done < args.epochs:
            if time.time() - t_call > args.budget:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "history": history, "best_auc": best_auc, "best_state": best_state,
                            "epoch_done": epoch_done, "epochs": args.epochs,
                            "img_size": args.img_size, "subset": args.subset}, ck_path)
                print(f"[{tag}] اتحفظ عند epoch {epoch_done}/{args.epochs} — كمّل في التشغيل الجاي", flush=True)
                return False
            epoch_done += 1
            model.train()
            t_ep = time.time()
            tot, correct, seen = 0.0, 0, 0
            for x, y in train_dl:
                opt.zero_grad()
                logits = model(x).view(-1)
                loss = loss_fn(logits, y.float())
                loss.backward()
                opt.step()
                tot += loss.item() * len(y)
                correct += ((torch.sigmoid(logits) >= 0.5).long() == y).sum().item()
                seen += len(y)
            sched.step()
            y_val, p_val, _ = predict(model, val_dl)
            vm = compute_metrics(y_val, p_val, 0.5)
            row = {"epoch": epoch_done, "train_loss": tot / seen, "train_acc": correct / seen,
                   "val_loss": float(-np.mean(y_val * np.log(p_val + 1e-7) + (1 - y_val) * np.log(1 - p_val + 1e-7))),
                   "val_acc": vm["accuracy"], "val_f1": vm["f1"], "val_auc": vm["roc_auc"],
                   "epoch_sec": time.time() - t_ep}
            history.append(row)
            print(f"[{tag}] ep{epoch_done}/{args.epochs}: loss {row['train_loss']:.4f} "
                  f"acc {row['train_acc']:.3f} | val acc {row['val_acc']:.3f} f1 {row['val_f1']:.3f} "
                  f"auc {row['val_auc']:.3f} ({row['epoch_sec']:.0f}s)", flush=True)
            if row["val_auc"] > best_auc:
                best_auc = row["val_auc"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "history": history, "best_auc": best_auc, "best_state": best_state,
                        "epoch_done": epoch_done, "epochs": args.epochs,
                        "img_size": args.img_size, "subset": args.subset}, ck_path)

        if best_state is not None:
            model.load_state_dict(best_state)
        y_val, p_val, val_ms = predict(model, val_dl)
        y_te, p_te, test_ms = predict(model, test_dl)
        thr, f1_star = best_threshold(y_val, p_val)
        result = {
            "tag": tag, "model": model_name, "augment": bool(augment), "epochs": args.epochs,
            "lr": lr, "batch_size": args.batch_size, "seed": SEED, "img_size": args.img_size,
            "train_images": len(train_dl.dataset), "params": int(param_count(model)),
            "size_mb": round(model_size_mb(model), 2), "train_time_sec": round(time.time() - t_start, 1),
            "epoch_sec_mean": round(float(np.mean([h["epoch_sec"] for h in history])), 1),
            "infer_ms_per_img": round(test_ms * 1000, 3),
            "val_at_05": compute_metrics(y_val, p_val, 0.5),
            "val_best_threshold": thr, "val_best_f1": f1_star,
            "test_at_05": compute_metrics(y_te, p_te, 0.5),
            "test_at_val_threshold": compute_metrics(y_te, p_te, thr),
            "history": history,
        }
        out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez(RESULTS_DIR / f"{tag}_preds.npz", val_true=y_val, val_prob=p_val,
                 test_true=y_te, test_prob=p_te)
        torch.save(model.state_dict(), RESULTS_DIR / f"{tag}_best.pt")
        ck_path.unlink(missing_ok=True)
        t = result["test_at_05"]
        print(f"[{tag}] خلص. test: acc {t['accuracy']:.3f} P {t['precision']:.3f} R {t['recall']:.3f} "
              f"F1 {t['f1']:.3f} AUC {t['roc_auc']:.3f}", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--subset", type=int, default=None, help="عدد صور التدريب (None = الكل)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--budget", type=float, default=50, help="ثواني التدريب قبل الحفظ والخروج")
    a = ap.parse_args()
    done = run_chunk(a)
    print("DONE" if done else "PAUSED", flush=True)


if __name__ == "__main__":
    main()
