"""تحويل الصور من parquet إلى كاش numpy + تقسيم train/val/test على مستوى المريض.

- الاختبار: مجموعة الاختبار الرسمية (624 صورة) كما هي.
- التدريب/التحقق: من مجموعة التدريب الرسمية، تقسيم طبقى (stratified) بنسبة 85/15
  مع منع تسريب نفس المريض بين التدريب والتحقق (كل صور المريض في جانب واحد).
- مجموعة التحقق الرسمية (16 صورة فقط) تُستبعد لأنها أصغر من أن تُقاس عليها.
- القراءة تتم على دفعات (batches) عشان الذاكرة تفضل صغيرة.

المخرجات في data/cache/:
    {split}_images.npy  uint8 [N,160,160] رمادي
    {split}_labels.npy  int64 [N]
    {split}_meta.csv    filename,label,class_name,patient
"""
import csv
import io
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CACHE_DIR, CACHE_SIZE, CLASS_NAMES, HF_FILES, RAW_DIR, SEED, VAL_FRAC

Image.MAX_IMAGE_PIXELS = None
BATCH = 24


def patient_id(filename: str, label: int) -> str:
    """مفتاح المريض من اسم الملف.

    NORMAL:  IM-0001-0001.jpeg / NORMAL2-IM-0001-0001.jpeg -> IM-0001
    PNEUMONIA: person1_bacteria_1.jpeg / person3_virus_15.jpeg -> person1
    """
    stem = Path(filename).stem
    if label == 1:
        return "P_" + stem.split("_")[0]
    parts = stem.split("-")
    if len(parts) >= 3:                      # ...IM-0001-0001
        return "N_" + "-".join(parts[:-1])
    return "N_" + stem


def stream_split(files, split_name):
    """قراءة + فك ترميز على دفعات، وإرجاع المصفوفات كاملة."""
    total = sum(pq.ParquetFile(RAW_DIR / f).metadata.num_rows for f in files)
    print(f"[{split_name}] {total} صورة")
    imgs = np.zeros((total, CACHE_SIZE, CACHE_SIZE), dtype=np.uint8)
    labels = np.zeros(total, dtype=np.int64)
    meta = []
    i = 0
    for f in files:
        pf = pq.ParquetFile(RAW_DIR / f)
        for batch in pf.iter_batches(batch_size=BATCH):
            img_col = batch.column("image")
            names = img_col.field("path").to_pylist()
            raws = img_col.field("bytes").to_pylist()
            labs = batch.column("label").to_pylist()
            for name, raw, lab in zip(names, raws, labs):
                im = Image.open(io.BytesIO(raw)).convert("L")
                im = im.resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR)
                imgs[i] = np.asarray(im, dtype=np.uint8)
                labels[i] = int(lab)
                meta.append({"filename": name, "label": int(lab),
                             "class_name": CLASS_NAMES[int(lab)],
                             "patient": patient_id(name, int(lab))})
                i += 1
            if i % 480 == 0:
                print(f"  {i}/{total}")
    assert i == total, (i, total)
    print(f"  توزيع الفئات: {dict(Counter(labels.tolist()))}")
    return imgs, labels, meta


def patient_split(meta, val_frac, seed):
    """تقسيم على مستوى المريض مع الحفاظ على نسبة الفئات."""
    rng = random.Random(seed)
    by_class = defaultdict(set)
    for m in meta:
        by_class[m["label"]].add(m["patient"])
    val_patients = set()
    for lab, pats in by_class.items():
        pats = sorted(pats)
        rng.shuffle(pats)
        n_val = max(1, round(len(pats) * val_frac))
        val_patients.update(pats[:n_val])
    return [m["patient"] in val_patients for m in meta]


def save(split, imgs, labels, meta):
    np.save(CACHE_DIR / f"{split}_images.npy", imgs)
    np.save(CACHE_DIR / f"{split}_labels.npy", labels)
    with open(CACHE_DIR / f"{split}_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label", "class_name", "patient"])
        w.writeheader()
        for m in meta:
            w.writerow({k: m[k] for k in ("filename", "label", "class_name", "patient")})
    print(f"{split}: حُفظ {len(labels)} صورة ({imgs.nbytes/1e6:.0f} MB)")


def main():
    tr_imgs, tr_labels, tr_meta = stream_split([Path(f).name for f in HF_FILES["train"]], "train")
    te_imgs, te_labels, te_meta = stream_split([Path(f).name for f in HF_FILES["test"]], "test")

    is_val = patient_split(tr_meta, VAL_FRAC, SEED)
    tr_idx = [i for i, v in enumerate(is_val) if not v]
    va_idx = [i for i, v in enumerate(is_val) if v]

    print(f"تدريب {len(tr_idx)} | تحقق {len(va_idx)} | اختبار {len(te_labels)}")
    print(f"مرضى: تدريب {len({tr_meta[i]['patient'] for i in tr_idx})} | "
          f"تحقق {len({tr_meta[i]['patient'] for i in va_idx})} | "
          f"اختبار {len({te_meta[i]['patient'] for i in range(len(te_meta))})}")
    print(f"نسبة الالتهاب: تدريب {tr_labels[tr_idx].mean():.3f} | "
          f"تحقق {tr_labels[va_idx].mean():.3f} | اختبار {te_labels.mean():.3f}")

    save("train", tr_imgs[tr_idx], tr_labels[tr_idx], [tr_meta[i] for i in tr_idx])
    save("val", tr_imgs[va_idx], tr_labels[va_idx], [tr_meta[i] for i in va_idx])
    save("test", te_imgs, te_labels, te_meta)


if __name__ == "__main__":
    main()
