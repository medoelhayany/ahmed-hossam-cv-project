"""تحميل الكاش كـ Dataset + التحويلات (مع/بدون augmentation)."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CACHE_DIR, IMG_SIZE

# متوسطات ImageNet لأن موديلات transfer learning اتدربت عليها
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_transforms(augment: bool, img_size: int = IMG_SIZE):
    """augment=False: تحويل حتمى فقط. augment=True: تشويهات معقولة لأشعة الصدر.

    ملاحظة: مفيش flip أفقي، لأن قلب الأشعة بيقلب تشريح الصدر (القلب يمين/شمال)
    وده تشويه غير واقعي طبيًا.
    """
    steps = [v2.Resize((img_size, img_size), antialias=True)]
    if augment:
        steps += [
            v2.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.9, 1.08),
                            interpolation=v2.InterpolationMode.BILINEAR),
            v2.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    return v2.Compose(steps)


class XRayDataset(Dataset):
    """يقرأ من ملفات npy (memmap) عشان الذاكرة تفضل صغيرة."""

    def __init__(self, split: str, augment: bool = False, img_size: int = IMG_SIZE,
                 subset_n: int = None, seed: int = 42):
        self.images = np.load(CACHE_DIR / f"{split}_images.npy", mmap_mode="r")
        self.labels = np.load(CACHE_DIR / f"{split}_labels.npy")
        self.index = np.arange(len(self.labels))
        if subset_n and subset_n < len(self.labels):
            # عيّنة جزئية بتحافظ على نسبة الفئات (للتدريب على CPU ضعيف)
            rng = np.random.default_rng(seed)
            keep = []
            for cls in np.unique(self.labels):
                idx = np.where(self.labels == cls)[0]
                n_cls = max(1, int(round(subset_n * len(idx) / len(self.labels))))
                keep.extend(rng.choice(idx, n_cls, replace=False).tolist())
            self.index = np.sort(np.array(keep))
        self.tf = build_transforms(augment, img_size)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        arr = np.array(self.images[self.index[i]])                        # نسخة قابلة للكتابة
        x = torch.from_numpy(arr).unsqueeze(0).float().div_(255.0)  # [1,H,W]
        x = x.repeat(3, 1, 1)                                 # 3 قنوات للموديلات المدربة
        return self.tf(x), int(self.labels[self.index[i]])


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """أوزان عكسية لتكرار الفئة، لمعالجة عدم التوازن (سليم 26% / التهاب 74%)."""
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    w = counts.sum() / (2.0 * counts)
    return torch.tensor(w, dtype=torch.float32)
