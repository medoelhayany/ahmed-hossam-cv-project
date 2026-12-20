# مشروع كمبيوتر فيجن — تصنيف أشعة الصدر (سليم / التهاب رئوي)

تطبيق ومقارنة (الطريقة الثانية): ثلاثة موديلات + أثر الـData Augmentation، على نفس الداتا،
بنفس التقسيمة ونفس البذرة العشوائية، مع تقرير عربي جاهز للتسليم.

## الداتاسيت
**Chest X-Ray Images (Pneumonia)** — Kermany et al., 2018 (نفس داتا كاجل `paultimothymooney/chest-xray-pneumonia`).
بيتحمّل هنا من نسخة parquet على Hugging Face: `hf-vision/chest-xray-pneumonia`.

| المجموعة | سليم | التهاب رئوي | الإجمالي |
|---|---|---|---|
| تدريب | 1140 | 3311 | 4451 |
| تحقق | 199 | 566 | 765 |
| اختبار | 234 | 390 | 624 |

- مجموعة الاختبار هي الرسمية زي ما هي.
- التحقق مسحوب من مجموعة التدريب (15%) **بتقسيم على مستوى المريض** (كل صور نفس المريض في جانب واحد).
- مجموعة التحقق الرسمية (16 صورة) مستبعدة لأنها صغيرة جدًا للحكم.

## الموديلات
| الموديل | بارامترات | حجم | ملاحظة |
|---|---|---|---|
| SimpleCNN | 294,129 | 1.2 MB | من الصفر، خط أساس |
| MobileNetV2 | 2,225,153 | 8.9 MB | transfer learning من ImageNet |
| ResNet18 | 11,177,025 | 44.7 MB | transfer learning من ImageNet |

كل موديل بيتدرّب مرتين: بدون augmentation ومع augmentation (دوران ±8°، إزاحة 6%،
تكبير 0.9–1.08، سطوع/تباين 15%). مفيش flip أفقي لأن قلب الأشعة بيقلب تشريح الصدر.

## التشغيل
```bash
pip install -r requirements.txt
python src/download_data.py                  # ~1.2GB من Hugging Face
python src/prepare_data.py                   # كاش numpy + تقسيم train/val/test
python src/run_experiments.py --epochs 8     # 6 تجارب، ~ساعتين على CPU واحد
python src/make_figures.py                   # الرسومات
python src/report_builder.py                 # تقرير Word عربي
soffice --headless --convert-to pdf report/*.docx
```

تجربة واحدة بس:
```bash
python src/train.py --model resnet18 --aug basic --epochs 8
```

## المخرجات
- `results/metrics.csv` — جدول ملخص لكل تجربة
- `results/<tag>_result.json` — كل المقاييس والتفاصيل ومنحنيات التدريب
- `results/<tag>_preds.npz` — احتمالات الموديل على التحقق والاختبار
- `results/<tag>_best.pt` — أوزان أفضل epoch (حسب AUC على التحقق)
- `results/figures/` — كل الرسومات
- `report/` — التقرير (docx + pdf)

## البيئة اللي اشتغل عليها
PyTorch 2.14.1 (CPU)، بدون GPU، نواة معالج واحدة، 2GB رام. التدريب على 96×96 رمادي
عشان يبقى ممكن على CPU. الأرقام في التقرير كلها من تدريب فعلي على البيئة دي.
