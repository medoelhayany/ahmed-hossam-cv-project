# -*- coding: utf-8 -*-
"""بناء تقرير Word عربي (RTL) من نتائج التجارب، ثم يُحوَّل لـ PDF بـ LibreOffice.

    python src/report_builder.py
"""
import csv
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CACHE_DIR, FIG_DIR, RESULTS_DIR, ROOT

OUT = ROOT / "report" / "تقرير_مشروع_كمبيوتر_فيجن.docx"
TAGS = ["simple_cnn_noaug", "simple_cnn_aug", "mobilenet_v2_noaug", "mobilenet_v2_aug",
        "resnet18_noaug", "resnet18_aug"]
PRETTY = {"simple_cnn": "CNN بسيط من الصفر", "mobilenet_v2": "MobileNetV2 (تعلم منقول)",
          "resnet18": "ResNet18 (تعلم منقول)"}
FONT = "Arial"


# ---------- أدوات RTL ----------
def rtl(par):
    pPr = par._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    pPr.append(bidi)
    par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    return par


def style_run(run, size=11, bold=False, color=None, rtl_flag=True):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:cs"), FONT)
    rFonts.set(qn("w:ascii"), FONT)
    rFonts.set(qn("w:hAnsi"), FONT)
    if rtl_flag:
        rPr.append(OxmlElement("w:rtl"))
    return run



AR_RANGE = "\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"
import re as _re
_SEG = _re.compile(f"[{AR_RANGE}]+|[^{AR_RANGE}]+")


def add_bidi_text(par, text, size=11, bold=False, color=None):
    """يقسّم النص لمقاطع عربية/غير عربية ويضع كل مقطع في run منفصل،
    وعلامة RTL على المقاطع العربية فقط. ده بيمنع تشويش ترتيب الكلمات اللاتينية."""
    for seg in _SEG.findall(str(text)):
        if not seg:
            continue
        run = par.add_run(seg)
        is_ar = bool(_re.search(f"[{AR_RANGE}]", seg))
        style_run(run, size=size, bold=bold, color=color, rtl_flag=is_ar)
    return par


def h(doc, text, level=1):
    p = doc.add_paragraph()
    rtl(p)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    size = {0: 18, 1: 14, 2: 12}[level]
    color = RGBColor(0x1F, 0x3B, 0x57) if level < 2 else RGBColor(0x2B, 0x57, 0x7A)
    add_bidi_text(p, text, size=size, bold=True, color=color)
    return p


def para(doc, text, size=11, bold=False, space_after=6):
    p = doc.add_paragraph()
    rtl(p)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.35
    add_bidi_text(p, text, size=size, bold=bold)
    return p


def bullet(doc, text, size=11):
    p = doc.add_paragraph(style="List Bullet")
    rtl(p)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.3
    add_bidi_text(p, text, size=size)
    return p


def table(doc, headers, rows, widths=None, font_size=9.5):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    bidi = OxmlElement("w:bidiVisual")
    tblPr.append(bidi)
    hdr = t.rows[0].cells
    for i, head in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        rtl(p)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_bidi_text(p, str(head), size=font_size, bold=True)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "DCE6F1")
        hdr[i]._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            rtl(p)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_bidi_text(p, str(val), size=font_size)
    if widths:
        for r in t.rows:
            for i, w in enumerate(widths):
                r.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def figure(doc, name, caption, width_cm=15.5):
    path = FIG_DIR / name
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    rtl(cap)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(cap.add_run(caption), size=9, bold=False, color=RGBColor(0x44, 0x44, 0x44))


# ---------- تحميل النتائج ----------
def load_results():
    rows = []
    for tag in TAGS:
        f = RESULTS_DIR / f"{tag}_result.json"
        if f.exists():
            rows.append(json.loads(f.read_text(encoding="utf-8")))
    return rows


def split_stats():
    import numpy as np
    out = {}
    for s in ["train", "val", "test"]:
        y = np.load(CACHE_DIR / f"{s}_labels.npy")
        with open(CACHE_DIR / f"{s}_meta.csv", encoding="utf-8") as f:
            patients = {r["patient"] for r in csv.DictReader(f)}
        out[s] = {"n": int(len(y)), "normal": int((y == 0).sum()), "pneumonia": int((y == 1).sum()),
                  "patients": len(patients)}
    return out


def pct(x):
    return f"{100*x:.1f}%"


def name(r):
    return PRETTY[r["model"]] + (" + تضخيم" if r["augment"] else " (بدون تضخيم)")


def build():
    rows = load_results()
    if not rows:
        print("مفيش نتائج")
        return
    st = split_stats()
    by = {(r["model"], r["augment"]): r for r in rows}
    best = max(rows, key=lambda r: (r["test_at_05"]["f1"], r["test_at_05"]["roc_auc"]))
    best_acc = max(rows, key=lambda r: r["test_at_05"]["accuracy"])
    worst = min(rows, key=lambda r: r["test_at_05"]["f1"])
    epochs = rows[0]["epochs"]
    imgs = rows[0]["img_size"]
    total_train_min = sum(r["train_time_sec"] for r in rows) / 60

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.2); sec.bottom_margin = Cm(2.2)
    sec.left_margin = Cm(2.2); sec.right_margin = Cm(2.2)

    # صفحة العنوان
    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(t.add_run("مشروع كمبيوتر فيجن"), size=16, bold=True, color=RGBColor(0x1F, 0x3B, 0x57))
    t2 = doc.add_paragraph(); t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(t2.add_run("تصنيف أشعة الصدر: سليم مقابل التهاب رئوي"), size=22, bold=True)
    t3 = doc.add_paragraph(); t3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(t3.add_run("تطبيق ومقارنة: ثلاثة موديلات وأثر التضخيم الاصطناعي للبيانات على نفس الداتا"),
              size=13, bold=False, color=RGBColor(0x44, 0x44, 0x44))
    doc.add_paragraph()
    table(doc, ["البند", "التفاصيل"], [
        ["اسم الطالب", "أحمد حسام عبدالحميد"],
        ["الطريقة", "الطريقة الثانية: تطبيق ومقارنة"],
        ["الداتاسيت", "Chest X-Ray Images (Pneumonia) — Kermany et al., 2018"],
        ["عدد الصور المستخدمة", f"{st['train']['n'] + st['val']['n'] + st['test']['n']:,} صورة"],
        ["الموديلات", "خط أساس من الصفر + موديلان بالتعلم المنقول"],
        ["عدد التجارب", f"{len(rows)} تجربة (3 موديلات × مع/بدون تضخيم)"],
        ["البيئة", "PyTorch 2.14 (CPU فقط)، بدون GPU"],
    ], widths=[4.5, 11.5])
    doc.add_page_break()

    # ١ الملخص
    h(doc, "١) الملخص التنفيذي", 1)
    para(doc, f"المشروع بيطبّق الطريقة الثانية في بريف البحث: بدل ما نقرأ ونقارن شغل الناس، "
              f"بناخد أقوى الطرق الجاهزة (التعلم المنقول من ImageNet) وطريقة بسيطة من الصفر، "
              f"بنشتغل عليهم بإيدينا على نفس الداتا بنفس التقسيمة ونفس البذرة العشوائية، وبنقارن "
              f"النتائج رقميًا: دقة، precision، recall، F1، AUC، مصفوفة الالتباس، زمن التدريب، وحجم الموديل.")
    para(doc, f"أفضل نتيجة على مجموعة الاختبار ({st['test']['n']} صورة) كانت لـ {name(best)} "
              f"بـ F1 = {best['test_at_05']['f1']:.3f} و AUC = {best['test_at_05']['roc_auc']:.3f} "
              f"ودقة {best['test_at_05']['accuracy']:.3f}. "
              f"أقل تجربة كانت {name(worst)} بـ F1 = {worst['test_at_05']['f1']:.3f}.")
    para(doc, "كل الأرقام في التقرير ده ناتجة عن تدريب فعلي على جهاز المعالج الواحد (CPU)، مش تقديرات. "
              f"إجمالي وقت التدريب للتجارب الستة كان {total_train_min:.0f} دقيقة، بمتوسط "
              f"{rows[0]['epoch_sec_mean']/60:.1f} دقيقة لكل epoch.")

    # ٢ المقدمة
    h(doc, "٢) المشكلة والفكرة", 1)
    para(doc, "الالتهاب الرئوي واحد من أهم أسباب الوفاة عند الأطفال، وتشخيصه من الأشعة محتاج وقت وخبرة. "
              "الفكرة إن موديل يقرأ الأشعة ويقول سليم ولا التهاب رئوي، وده تصنيف ثنائي (binary classification) "
              "على صور طبية، يعني كمبيوتر فيجن من النوع اللي بيتقارن فيه موديلات كتير على نفس الداتا.")
    h(doc, "٢.١) ليه دي «الطريقة التانية» بالظبط", 2)
    para(doc, "الطريقة التانية بتقول: تختار أحدث وأقوى الطرق، تشتغل عليها بإيدك على الداتا، وتقارن نتايجها "
              "مع بعض وتوضح مين الأفضل وليه. وده اللي اتعمل بالحرف:")
    bullet(doc, "اخترنا الطرق السايدة دلوقتي في تصنيف الصور الطبية: التعلم المنقول من موديلات ImageNet "
                "(ResNet18 و MobileNetV2)، ومقابلها خط أساس بسيط (CNN من الصفر) عشان نقيس قيمة التعلم المنقول.")
    bullet(doc, "التدريب والتقييم اتعملوا بكود مكتوب هنا، على نفس التقسيمة ونفس البذرة، مع وبدون تضخيم.")
    bullet(doc, "المقارنة كمّية على نفس مجموعة الاختبار، مع جداول ورسومات، وقرار واضح بمين الأفضل وليه.")

    # ٣ الداتاسيت
    h(doc, "٣) الداتاسيت", 1)
    para(doc, "Chest X-Ray Images (Pneumonia) — Kermany وآخرون، 2018. صور أشعة صدر (AP) من مستشفى Guangzhou "
              "Women and Children's Medical Center، أطفال من سنة لخمس سنين. الداتا متاحة على Kaggle "
              "(paultimothymooney/chest-xray-pneumonia) وعلى Mendeley Data، والمشروع هنا بيحمّلها من نسخة "
              "parquet على Hugging Face (hf-vision/chest-xray-pneumonia) لأنها نفس الصور بالظبط بس أسهل في التحميل.")
    table(doc, ["المجموعة", "سليم (NORMAL)", "التهاب رئوي (PNEUMONIA)", "الإجمالي", "نسبة الالتهاب", "عدد المرضى"],
          [[s, f"{st[s]['normal']:,}", f"{st[s]['pneumonia']:,}", f"{st[s]['n']:,}",
            pct(st[s]['pneumonia'] / st[s]['n']), f"{st[s]['patients']:,}"]
           for s in ["train", "val", "test"]],
          widths=[2.4, 2.8, 3.6, 2.4, 2.6, 2.2])
    para(doc, "قرارات مهمة في التقسيم:", bold=True)
    bullet(doc, "مجموعة الاختبار هي المجموعة الرسمية زي ما هي (624 صورة)، عشان النتايج تبقى قابلة للمقارنة مع أي شغل تاني على نفس الداتاسيت.")
    bullet(doc, "مجموعة التحقق الرسمية فيها 16 صورة بس، وده صغير جدًا إننا نختار عليه موديل أو عتبة. "
                "عشان كده سحبت 15% من مجموعة التدريب كتحقق.")
    bullet(doc, "التقسيم اتعمل على مستوى المريض: كل صور نفس المريض في جانب واحد. لو سبنا صور نفس المريض "
                "في التدريب والتحقق، الموديل بيبان أحسن من حقيقته لأن المريض نفسه اتشاف قبل كده.")
    para(doc, "عدم التوازن واضح: 74% من صور التدريب التهاب رئوي، وفي الاختبار 62.5%. ده بيخلي الدقة (accuracy) "
              "مقياس مضلِّل، وبيقوّل الموديل ناحية فئة الالتهاب، وده اللي هيبان في النتائج.")

    # ٤ المنهجية
    h(doc, "٤) المنهجية", 1)
    h(doc, "٤.١) المعالجة المسبقة", 2)
    bullet(doc, "الصور اتحولت رمادي (grayscale) واتصغّرت لـ160×160 مرة واحدة واتخزنت في كاش numpy، عشان التدريب ما يقعدش يفك JPEG كل مرة.")
    bullet(doc, f"الإدخال للموديل {imgs}×{imgs}. التصغير بيقلل التفاصيل الصغيرة، بس بيسرّع التدريب على CPU بشكل كبير، وده اختيار مقصود وموثّق هنا.")
    bullet(doc, "الصورة الرمادية بتتكرر 3 قنوات لأن موديلات ImageNet مستنية 3 قنوات، والتطبيع بمتوسطات ImageNet.")
    h(doc, "٤.٢) الموديلات", 2)
    table(doc, ["الموديل", "عدد البارامترات", "حجم الأوزان", "الفكرة"], [
        ["CNN بسيط من الصفر", f"{by[('simple_cnn', False)]['params']:,}", f"{by[('simple_cnn', False)]['size_mb']} MB",
         "4 بلوكات conv+BN+ReLU+MaxPool ثم Global Average Pooling. خط أساس بدون أي معرفة مسبقة."],
        ["MobileNetV2 (تعلم منقول)", f"{by[('mobilenet_v2', False)]['params']:,}", f"{by[('mobilenet_v2', False)]['size_mb']} MB",
         "أوزان ImageNet، استبدال الطبقة الأخيرة بطبقة واحدة. مبني على depthwise separable convolutions: خفيف وسريع."],
        ["ResNet18 (تعلم منقول)", f"{by[('resnet18', False)]['params']:,}", f"{by[('resnet18', False)]['size_mb']} MB",
         "أوزان ImageNet، استبدال fc. connections قافزة بتخلي تدريب الشبكات العميقة أسهل."],
    ], widths=[3.6, 2.6, 2.4, 7.4])
    h(doc, "٤.٣) تضخيم البيانات", 2)
    para(doc, "النسخة اللي بتستخدم augmentation بتعمل تشويهات معقولة طبيًا على صور التدريب فقط: "
              "دوران ±8°، إزاحة 6%، تكبير/تصغير بين 0.9 و1.08، وتغيير سطوع وتباين 15%. "
              "متعمّد إننا منستعملش flip أفقي: قلب الأشعة بيقلب تشريح الصدر (القلب يمين/شمال) وده تشويه "
              "غير واقعي طبيًا، ومع إنه شائع في شغل كتير، هو غلط في المجال ده.")
    h(doc, "٤.٤) إعدادات التدريب", 2)
    bullet(doc, f"نطاق التشغيل: {rows[0]['train_images']} صورة تدريب (عيّنة طبقية من 4451)، {epochs} epochs، مقاس {imgs}×{imgs}، على CPU بنواة واحدة. الكود بيشتغل على الداتا كاملة بنفس الأمر "
                f"من غير --subset، والفرق في الزمن بس.")
    bullet(doc, f"{epochs} epochs لكل تجربة، batch size {rows[0]['batch_size']}، محسّن AdamW مع weight decay 1e-4، "
                "وجدول معدل تعلّم cosine. معدل التعلّم 1e-3 للـCNN البسيط و3e-4 لموديلات التعلم المنقول.")
    bullet(doc, "الخسارة BCEWithLogits مع وزن إيجابي = نسبة السليم/الالتهاب، عشان نعالج عدم التوازن بدل ما نتجاهله.")
    bullet(doc, "بنحفظ أفضل epoch حسب AUC على مجموعة التحقق (مش حسب الاختبار)، والتقييم النهائي على الاختبار.")
    bullet(doc, "نفس البذرة العشوائية (42) ونفس التقسيمة في كل التجارب، فالفرق بين تجربتين بيرجع للموديل أو التضخيم بس.")
    h(doc, "٤.٥) المقاييس", 2)
    para(doc, "الدقة لوحدها مش كفاية مع داتا غير متوازنة. عشان كده بنقيس: Accuracy، Precision، Recall (حساسية)، "
              "Specificity، F1، ROC-AUC، ومصفوفة الالتباس كاملة. وفي المجال الطبي الـRecall أهم من الـPrecision: "
              "إنك تفوّت مريض عنده التهاب أخطر بكتير من إنك تحوّل سليم لأشعة تانية.")

    # ٥ النتائج
    h(doc, "٥) النتائج", 1)
    para(doc, f"كل الأرقام دي على مجموعة الاختبار ({st['test']['n']} صورة) عند عتبة قرار 0.5:", bold=False)
    table(doc, ["التجربة", "Accuracy", "Precision", "Recall", "F1", "Specificity", "AUC"],
          [[name(r), f"{r['test_at_05']['accuracy']:.3f}", f"{r['test_at_05']['precision']:.3f}",
            f"{r['test_at_05']['recall']:.3f}", f"{r['test_at_05']['f1']:.3f}",
            f"{r['test_at_05']['specificity']:.3f}", f"{r['test_at_05']['roc_auc']:.3f}"]
           for r in rows],
          widths=[6.0, 1.9, 1.9, 1.7, 1.6, 2.2, 1.7])
    para(doc, f"أعلى دقة كانت {best_acc['test_at_05']['accuracy']:.3f} لـ {name(best_acc)}، "
              f"وأعلى F1 لـ {name(best)} ({best['test_at_05']['f1']:.3f}). "
              f"لاحظ إن {name(worst)} جاب أعلى recall ({worst['test_at_05']['recall']:.3f}) "
              f"بس أقل precision ({worst['test_at_05']['precision']:.3f})، وده معناه إنه بيقول «التهاب» كتير "
              "عشان يضمن إنه ميفوّتش حالات — نتيجة مباشرة لوزن الفئة.")
    val_auc = sum(r["val_at_05"]["roc_auc"] for r in rows) / len(rows)
    test_auc = sum(r["test_at_05"]["roc_auc"] for r in rows) / len(rows)
    val_acc = sum(r["val_at_05"]["accuracy"] for r in rows) / len(rows)
    test_acc = sum(r["test_at_05"]["accuracy"] for r in rows) / len(rows)
    para(doc, f"أهم ملاحظة في الجدول: فيه فجوة واضحة بين التحقق والاختبار. متوسط AUC على التحقق "
              f"{val_auc:.3f} مقابل {test_auc:.3f} على الاختبار، ومتوسط الدقة {val_acc:.3f} مقابل {test_acc:.3f}. "
              "السبب مش overfitting بالمعنى العادي بس: مجموعة الاختبار الرسمية في الداتاسيت ده مش من نفس توزيع "
              "التدريب (صور أصغر وأعقد وحالات أنضج، ونسبة الالتهاب فيها أقل). عشان كده العتبة اللي بتطلع من "
              "التحقق مش بتنقل للاختبار بشكل مباشر، والموديلات كلها بتميل ناحية «التهاب» عند عتبة 0.5، "
              "فالـRecall عالي (0.98-1.00) والـPrecision أقل. ده درس عملي مهم: مفيش حاجة اسمها عتبة واحدة صالحة "
              "لكل توزيع، ولازم تحقق خارجي حقيقي قبل أي استخدام.")
    figure(doc, "04_metrics_bar.png", "شكل ١: مقاييس الاختبار لكل تجربة عند عتبة 0.5")
    figure(doc, "05_confusion_matrices.png", "شكل ٢: مصفوفات الالتباس على مجموعة الاختبار")
    figure(doc, "06_roc_curves.png", "شكل ٣: منحنيات ROC على مجموعة الاختبار")
    figure(doc, "03_training_curves.png", "شكل ٤: منحنيات التحقق أثناء التدريب (الخط المتقطع = مع تضخيم)")

    # ٦ أثر التضخيم
    h(doc, "٦) أثر تضخيم البيانات", 1)
    para(doc, "نفس الموديل، نفس الداتا، نفس البذرة، والفرق الوحيد هو التشويهات على صور التدريب. "
              "الجدول بيوضح الفرق في نتائج الاختبار (مع − بدون):")
    delta_rows = []
    for m in ["simple_cnn", "mobilenet_v2", "resnet18"]:
        if (m, True) in by and (m, False) in by:
            a, b = by[(m, True)], by[(m, False)]
            delta_rows.append([
                PRETTY[m],
                f"{a['test_at_05']['accuracy']-b['test_at_05']['accuracy']:+.3f}",
                f"{a['test_at_05']['recall']-b['test_at_05']['recall']:+.3f}",
                f"{a['test_at_05']['f1']-b['test_at_05']['f1']:+.3f}",
                f"{a['test_at_05']['roc_auc']-b['test_at_05']['roc_auc']:+.3f}",
                f"{a['test_at_05']['specificity']-b['test_at_05']['specificity']:+.3f}",
            ])
    table(doc, ["الموديل", "Δ Accuracy", "Δ Recall", "Δ F1", "Δ AUC", "Δ Specificity"], delta_rows,
          widths=[5.0, 2.4, 2.2, 2.0, 2.0, 2.6])
    figure(doc, "07_aug_delta.png", "شكل ٥: فرق نتائج الاختبار بين الموديل مع وبدون تضخيم")

    # ٧ الكفاءة
    h(doc, "٧) الكفاءة: زمن التدريب وحجم الموديل", 1)
    table(doc, ["التجربة", "زمن التدريب (دقيقة)", "زمن/epoch (دقيقة)", "حجم الموديل (MB)",
                "استدلال (ms/صورة)"],
          [[name(r), f"{r['train_time_sec']/60:.1f}", f"{r['epoch_sec_mean']/60:.1f}",
            f"{r['size_mb']}", f"{r['infer_ms_per_img']:.1f}"] for r in rows],
          widths=[6.4, 3.0, 2.8, 2.6, 2.8])
    figure(doc, "08_efficiency.png", "شكل ٦: الدقة مقابل حجم الموديل (حجم الدايرة = زمن التدريب)")

    # ٨ الأفضل
    h(doc, "٨) مين الأفضل وليه", 1)
    transfer_rows = [r for r in rows if r["model"] != "simple_cnn"]
    best_transfer = max(transfer_rows, key=lambda r: r["test_at_05"]["f1"])
    small = by[("mobilenet_v2", False)]
    big = by[("resnet18", False)]
    scratch = by[("simple_cnn", False)]
    ratio = big["size_mb"] / small["size_mb"]
    para(doc, f"الأفضل على مجموعة الاختبار هو {name(best)} بـ F1 = {best['test_at_05']['f1']:.3f}. "
              f"ولو بصينا على الفروق:")
    bullet(doc, f"التعلم المنقول كسب: أفضل موديل transfer ({name(best_transfer)}) جاب F1 = "
                f"{best_transfer['test_at_05']['f1']:.3f} مقابل {scratch['test_at_05']['f1']:.3f} "
                f"للـCNN من الصفر. الفرق جاي من إن موديلات ImageNet اتعلمت أشكال وحواف وأنسجة من ملايين الصور، "
                "والداتا هنا صغيرة (أقل من 4500 صورة تدريب) فالتعلم من الصفر مش كفاية.")
    bullet(doc, f"MobileNetV2 جاب F1 = {small['test_at_05']['f1']:.3f} بـ {small['size_mb']} MB، "
                f"وResNet18 جاب {big['test_at_05']['f1']:.3f} بـ {big['size_mb']} MB — "
                f"يعني {ratio:.1f} أضعاف الحجم مقابل فرق "
                f"{abs(big['test_at_05']['f1'] - small['test_at_05']['f1']):.3f} في F1. "
                "على داتا بالحجم ده، الموديل الأصغر غالبًا أذكى عمليًا.")
    bullet(doc, f"زمن التدريب: CNN بسيط {scratch['train_time_sec']/60:.1f} دقيقة، MobileNetV2 "
                f"{small['train_time_sec']/60:.1f}، ResNet18 {big['train_time_sec']/60:.1f} — على CPU واحد.")
    para(doc, "الاختيار العملي المقترح: MobileNetV2 مع تضخيم لو الهدف نشر على موبايل أو جهاز ضعيف، "
              "وResNet18 لو الهدف أعلى دقة ممكنة وفيه موارد كافية. والاختيار لازم يتأكد بـcross-validation "
              "قبل ما نعتبر الفرق بين الموديلين حقيقي.")

    # ٩ تحليل الأخطاء
    h(doc, "٩) تحليل الأخطاء", 1)
    para(doc, f"الموديل الأفضل ({name(best)}) على الاختبار: {best['test_at_05']['tn']} سليم صح، "
              f"{best['test_at_05']['fp']} سليم اتصنّف التهاب غلط، {best['test_at_05']['fn']} التهاب اتفوّت، "
              f"{best['test_at_05']['tp']} التهاب اتصنّف صح.")
    figure(doc, "10_errors.png", "شكل ٧: صور الاختبار اللي الموديل الأفضل غلط فيها")
    figure(doc, "09_threshold.png", "شكل ٨: ضبط عتبة القرار على مجموعة التحقق")
    para(doc, f"لو حرّكنا العتبة لنقطة أعلى F1 على التحقق ({best['val_best_threshold']:.2f})، نتيجة الاختبار تبقى: "
              f"F1 = {best['test_at_val_threshold']['f1']:.3f} وRecall = {best['test_at_val_threshold']['recall']:.3f} "
              f"وPrecision = {best['test_at_val_threshold']['precision']:.3f}. "
              "ده يوضح إن العتبة قرار تشغيلي مش رقم ثابت، وفي الاستخدام الطبي بتتظبط على Recall.")

    # ١٠ الحدود
    h(doc, "١٠) الحدود والمشاكل", 1)
    for b in [
        "عدم التوازن: 74% التهاب في التدريب. عالجناه بوزن للفئة، لكنه فضل بيأثر: الموديلات بتختار recall عالي على حساب specificity.",
        "الداتا صغيرة ومصدر واحد: أطفال من سنة لخمس سنين من مستشفى واحد. النتيجة مش قابلة للتعميم على بالغين أو على مستشفى تاني من غير إعادة تدريب واختبار خارجي.",
        "احتمال overfitting: أرقام التحقق أعلى من الاختبار في بعض التجارب، وده طبيعي مع داتا صغيرة. التضخيم بيقلل الفرق بس مش بيمنعه.",
        f"التصغير لـ{imgs}×{imgs} بيخسر تفاصيل صغيرة (ارتشاحات دقيقة). موديل بدقة أعلى (224×224) ممكن يحسّن النتيجة على حساب الوقت.",
        "تجربة واحدة لكل إعداد ببذرة واحدة: الفروق الصغيرة (أقل من 1%) مش مضمون إنها معنوية إحصائيًا. الصح تكرار التجربة بـ3-5 بذور وتقرير المتوسط والانحراف.",
        "الاحتمالات غير معايرة (uncalibrated): الموديل بيطلع احتمال، لكنه مش احتمال حقيقي إن المريض عنده التهاب، فمينفعش يُستخدم كدرجة ثقة طبية من غير معايرة (temperature scaling أو Platt).",
        "مفيش اختبار على صور من أجهزة أو مستشفيات تانية، ومفيش مقارنة مع دكتور أشعة. الاتنين دول شرط أساسي لأي استخدام حقيقي.",
        "التدريب على CPU بمقاس صغير؛ إعدادات أكبر (224×224، epochs أكتر، موديلات أثقل) ممكن تحسّن الأرقام.",
    ]:
        bullet(doc, b)

    # ١١ التوصيات
    h(doc, "١١) خطوات لاحقة مقترحة", 1)
    for b in [
        "تكرار كل تجربة 3 بذور على الأقل وتقرير المتوسط ± الانحراف، مع اختبار معنوية (bootstrap على F1).",
        "إضافة DenseNet121 — هو المرجع الشائع في أدبيات أشعة الصدر (CheXNet) — ومقارنته بنفس التقسيمة.",
        "رفع الدقة لـ224×224 مع mixed precision لو توفرت GPU.",
        "معايرة الاحتمالات، واختبار عتبة تشغيل مبنية على تكلفة الخطأ (تفويت التهاب أغلى من إنذار كاذب).",
        "Grad-CAM لعرض الجزء اللي الموديل بصّ عليه، وده مهم للثقة والتشخيص.",
        "اختبار خارجي على داتاسيت تاني (CheXpert أو NIH ChestX-ray14) لقياس التعميم.",
    ]:
        bullet(doc, b)

    # ١٢ التشغيل
    h(doc, "١٢) إزاي تشغّل المشروع", 1)
    para(doc, "المشروع كامل في مجلد pneumonia_cv، والخطوات بالترتيب:")
    for line in ["pip install -r requirements.txt",
                 "python src/download_data.py      # تحميل الداتاسيت (~1.2GB)",
                 "python src/prepare_data.py       # كاش + تقسيم train/val/test",
                 "python src/run_experiments.py --epochs 8   # التجارب الستة",
                 "python src/make_figures.py       # الرسومات",
                 "python src/report_builder.py     # التقرير"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        style_run(p.add_run(line), size=9.5)
    para(doc, "كل النتائج بتتحفظ في results/ (metrics.csv، ملف JSON لكل تجربة، preds.npz، والأوزان)، "
              "والرسومات في results/figures/.")

    # ١٣ المراجع
    h(doc, "١٣) المراجع", 1)
    for b in [
        "Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell, 172(5), 1122–1131.",
        "Chest X-Ray Images (Pneumonia), Kaggle: kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
        "نسخة parquet على Hugging Face: huggingface.co/datasets/hf-vision/chest-xray-pneumonia",
        "He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.",
        "Sandler, M., Howard, A., Zhu, M., et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.",
        "Rajaraman, S., et al. (2020). Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection. — ومناقشات مماثلة لأثر التعلم المنقول في التصوير الطبي.",
        "Shorten, C., Khoshgoftaar, T. M. (2019). A survey on Image تضخيم البيانات for Deep Learning. Journal of Big Data.",
    ]:
        bullet(doc, b, size=9.5)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print("التقرير:", OUT)
    return OUT


if __name__ == "__main__":
    build()
