"""إعدادات المشروع: المسارات، الحجم، البذور."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
for d in (DATA_DIR, RAW_DIR, CACHE_DIR, RESULTS_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# الداتاسيت: Chest X-Ray Images (Pneumonia) - Kermany et al. 2018
# نفس داتا كاجل paultimothymooney/chest-xray-pneumonia (5216 train / 624 test / 16 val)
HF_REPO = "hf-vision/chest-xray-pneumonia"
HF_FILES = {
    "train": [f"data/train-0000{i}-of-00007.parquet" for i in range(7)],
    "test": ["data/test-00000-of-00001.parquet"],
}
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]  # 0 = سليم، 1 = التهاب رئوي

CACHE_SIZE = 160          # مقاس الكاش (يُقصّ لاحقًا أثناء التدريب)
IMG_SIZE = 128            # مقاس إدخال الموديل
VAL_FRAC = 0.15           # نسبة التحقق من مجموعة التدريب (مقسّمة على مستوى المريض)
SEED = 42
