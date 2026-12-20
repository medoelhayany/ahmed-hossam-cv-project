"""تحميل داتاسيت Chest X-Ray Pneumonia (نسخة parquet من Hugging Face) مع التحقق من العدد.

الاستخدام:
    python src/download_data.py            # يحمّل الملفات الناقصة فقط
    python src/download_data.py --force    # يعيد التحميل
"""
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HF_REPO, HF_FILES, RAW_DIR

BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
EXPECTED_ROWS = {"train": 5216, "test": 624}


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  -> {dest.name}")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for split, files in HF_FILES.items():
        print(f"[{split}]")
        for rel in files:
            dest = RAW_DIR / Path(rel).name
            if dest.exists() and not args.force:
                print(f"  موجود: {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
                continue
            fetch(BASE + rel, dest)

    try:
        import pyarrow.parquet as pq
        for split, files in HF_FILES.items():
            rows = sum(pq.ParquetFile(RAW_DIR / Path(f).name).metadata.num_rows for f in files)
            ok = "OK" if rows == EXPECTED_ROWS[split] else "!! عدد غير متوقع"
            print(f"{split}: {rows} صورة {ok}")
    except ImportError:
        print("pyarrow غير مثبت - تخطي التحقق من عدد الصفوف")


if __name__ == "__main__":
    main()
