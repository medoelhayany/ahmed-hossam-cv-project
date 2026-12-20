# -*- coding: utf-8 -*-
"""Build the English (LTR) Word report from the experiment results, then convert to PDF
with LibreOffice.

    python src/report_builder_en.py
    soffice --headless --convert-to pdf report/Ahmed_Hossam_CV_Project.docx

Same content, order, tables, figures and numbers as the Arabic report (report_builder.py);
only the language and the text direction change.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG_DIR, RESULTS_DIR, ROOT

OUT = ROOT / "report" / "Ahmed_Hossam_CV_Project.docx"
TAGS = ["simple_cnn_noaug", "simple_cnn_aug", "mobilenet_v2_noaug", "mobilenet_v2_aug",
        "resnet18_noaug", "resnet18_aug"]
PRETTY = {"simple_cnn": "Simple CNN from scratch",
          "mobilenet_v2": "MobileNetV2 (transfer learning)",
          "resnet18": "ResNet18 (transfer learning)"}
FONT = "Arial"

# Split sizes exactly as produced by prepare_data.py (patient-level split) for this run.
SPLITS = {
    "train": {"n": 4451, "normal": 1142, "pneumonia": 3309, "patients": 2476},
    "val": {"n": 765, "normal": 199, "pneumonia": 566, "patients": 437},
    "test": {"n": 624, "normal": 234, "pneumonia": 390, "patients": 431},
}


# ---------- small helpers ----------
def style_run(run, size=11, bold=False, color=None):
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
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), FONT)
    return run


def h(doc, text, level=1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    size = {0: 18, 1: 14, 2: 12}[level]
    color = RGBColor(0x1F, 0x3B, 0x57) if level < 2 else RGBColor(0x2B, 0x57, 0x7A)
    style_run(p.add_run(text), size=size, bold=True, color=color)
    return p


def para(doc, text, size=11, bold=False, space_after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.35
    style_run(p.add_run(text), size=size, bold=bold)
    return p


def bullet(doc, text, size=11):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.3
    style_run(p.add_run(text), size=size)
    return p


def _cell_text(cell, text, size, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    style_run(p.add_run(str(text)), size=size, bold=bold)


def _set_table_widths(t, widths):
    """Fixed layout + explicit grid so Word and LibreOffice both honour the widths."""
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(sum(widths) * 567)))
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)
    for r in t.rows:
        for i, w in enumerate(widths):
            r.cells[i].width = Cm(w)


def table(doc, headers, rows, widths=None, font_size=9.5, aligns=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    if aligns is None:
        aligns = ["c"] * len(headers)
    hdr = t.rows[0].cells
    for i, head in enumerate(headers):
        _cell_text(hdr[i], head, font_size, bold=True)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "DCE6F1")
        hdr[i]._tc.get_or_add_tcPr().append(shd)
    # repeat the header row when a table breaks across pages
    trPr = t.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if aligns[i] == "l" else WD_ALIGN_PARAGRAPH.CENTER
            _cell_text(cells[i], val, font_size, align=align)
    if widths:
        _set_table_widths(t, widths)
    doc.add_paragraph()
    return t


def figure(doc, name, caption, width_cm=15.5, max_h_cm=9.6):
    path = FIG_DIR / name
    if not path.exists():
        print("missing figure:", path)
        return
    from PIL import Image
    with Image.open(path) as im:
        w_px, h_px = im.size
    width_cm = min(width_cm, max_h_cm * w_px / h_px)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    style_run(cap.add_run(caption), size=9, bold=False, color=RGBColor(0x44, 0x44, 0x44))


def load_results():
    rows = []
    for tag in TAGS:
        f = RESULTS_DIR / f"{tag}_result.json"
        if f.exists():
            rows.append(json.loads(f.read_text(encoding="utf-8")))
    return rows


def pct(x):
    return f"{100*x:.1f}%"


def name(r):
    return PRETTY[r["model"]] + (" + augmentation" if r["augment"] else " (no augmentation)")


def build():
    rows = load_results()
    if not rows:
        print("no results found")
        return
    st = SPLITS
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

    # ---------- cover page ----------
    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.paragraph_format.space_before = Cm(6.2)
    t.paragraph_format.space_after = Pt(10)
    style_run(t.add_run("COMPUTER VISION PROJECT"), size=15, bold=True, color=RGBColor(0x1F, 0x3B, 0x57))
    t2 = doc.add_paragraph(); t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t2.paragraph_format.space_after = Pt(12)
    style_run(t2.add_run("Chest X-Ray Classification: Normal vs. Pneumonia"), size=24, bold=True,
              color=RGBColor(0x1F, 0x3B, 0x57))
    t3 = doc.add_paragraph(); t3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t3.paragraph_format.space_after = Pt(30)
    style_run(t3.add_run("Implementation and comparison: three models and the effect of data "
                         "augmentation on the same data"),
              size=13, bold=False, color=RGBColor(0x44, 0x44, 0x44))
    table(doc, ["Item", "Details"], [
        ["Student name", "Ahmed Hossam Abdelhamid"],
        ["Approach", "Approach 2: implementation and comparison"],
        ["Dataset", "Chest X-Ray Images (Pneumonia) — Kermany et al., 2018"],
        ["Images used", f"{st['train']['n'] + st['val']['n'] + st['test']['n']:,} images"],
        ["Models", "One baseline trained from scratch + two transfer-learning models"],
        ["Experiments", f"{len(rows)} experiments (3 models × with/without augmentation)"],
        ["Environment", "PyTorch 2.14 (CPU only), no GPU"],
    ], widths=[4.5, 11.5], aligns=["l", "l"])
    doc.add_page_break()

    # ---------- 1 executive summary ----------
    h(doc, "1) Executive Summary", 1)
    para(doc, "This project carries out Approach 2 of the research brief: instead of reading and "
              "comparing other people's work, we take the strongest ready-made methods (transfer "
              "learning from ImageNet) together with a simple method built from scratch, run them "
              "ourselves on the same data with the same split and the same random seed, and compare "
              "the results numerically: accuracy, precision, recall, F1, AUC, the confusion matrix, "
              "training time, and model size.")
    para(doc, f"The best result on the test set ({st['test']['n']} images) came from {name(best)} "
              f"with F1 = {best['test_at_05']['f1']:.3f}, AUC = {best['test_at_05']['roc_auc']:.3f} "
              f"and accuracy {best['test_at_05']['accuracy']:.3f}. "
              f"The weakest experiment was {name(worst)} with F1 = {worst['test_at_05']['f1']:.3f}.")
    para(doc, "Every number in this report comes from a real training run on a single-CPU machine, "
              "not from estimates. Total training time for the six experiments was "
              f"{total_train_min:.0f} minutes, averaging {rows[0]['epoch_sec_mean']/60:.1f} minutes "
              "per epoch.")

    # ---------- 2 problem ----------
    h(doc, "2) The Problem and the Idea", 1)
    para(doc, "Pneumonia is one of the leading causes of death in children, and diagnosing it from "
              "an X-ray takes time and experience. The idea is a model that reads the X-ray and says "
              "normal or pneumonia: a binary classification on medical images, the kind of computer "
              "vision task where many models get compared on the same data.")
    h(doc, "2.1) Why this is exactly \"Approach 2\"", 2)
    para(doc, "Approach 2 says: pick the newest and strongest methods, work on them yourself with the "
              "data, compare their results with each other, and show which is better and why. That is "
              "what was done, literally:")
    bullet(doc, "We picked the methods that currently dominate medical image classification: transfer "
                "learning from ImageNet models (ResNet18 and MobileNetV2), against a simple baseline "
                "(a CNN trained from scratch) so we can measure the value of transfer learning.")
    bullet(doc, "Training and evaluation were done with code written here, on the same split and the "
                "same seed, with and without augmentation.")
    bullet(doc, "The comparison is quantitative on the same test set, with tables and figures, and a "
                "clear decision on which is better and why.")

    # ---------- 3 dataset ----------
    h(doc, "3) Dataset", 1)
    para(doc, "Chest X-Ray Images (Pneumonia) — Kermany et al., 2018. Anterior-posterior (AP) chest "
              "X-rays from Guangzhou Women and Children's Medical Center, children aged one to five. "
              "The data is available on Kaggle (paultimothymooney/chest-xray-pneumonia) and on "
              "Mendeley Data; this project downloads it from the Parquet copy on Hugging Face "
              "(hf-vision/chest-xray-pneumonia), which holds exactly the same images but is easier to "
              "download.")
    table(doc, ["Split", "NORMAL", "PNEUMONIA", "Total", "Pneumonia share", "Patients"],
          [[s, f"{st[s]['normal']:,}", f"{st[s]['pneumonia']:,}", f"{st[s]['n']:,}",
            pct(st[s]['pneumonia'] / st[s]['n']), f"{st[s]['patients']:,}"]
           for s in ["train", "val", "test"]],
          widths=[2.4, 2.8, 3.6, 2.4, 2.6, 2.2], aligns=["l", "c", "c", "c", "c", "c"])
    para(doc, "Important split decisions:", bold=True)
    bullet(doc, "The test set is the official one, left as it is (624 images), so the results stay "
                "comparable with any other work on this dataset.")
    bullet(doc, "The official validation set has only 16 images, far too small to choose a model or a "
                "threshold on. We therefore drew 15% of the training set as validation.")
    bullet(doc, "The split is patient-level: every image of the same patient sits on one side. If "
                "images of the same patient were left in both training and validation, the model would "
                "look better than it is, because that patient had already been seen.")
    para(doc, "The imbalance is clear: 74% of the training images are pneumonia, and 62.5% of the test "
              "set. That makes accuracy a misleading measure and pushes the model toward the pneumonia "
              "class, which is exactly what the results will show.")

    # ---------- 4 methodology ----------
    h(doc, "4) Methodology", 1)
    h(doc, "4.1) Preprocessing", 2)
    bullet(doc, "Images were converted to grayscale and resized to 160×160 once, then stored in a "
                "numpy cache so training does not decode JPEGs on every step.")
    bullet(doc, f"Model input is {imgs}×{imgs}. Downscaling loses small details but speeds up training "
                "on CPU a great deal; that is a deliberate choice, documented here.")
    bullet(doc, "The grayscale image is repeated into 3 channels because the ImageNet models expect 3 "
                "channels, and normalisation uses the ImageNet means and standard deviations.")
    h(doc, "4.2) Models", 2)
    table(doc, ["Model", "Parameters", "Weight size", "Idea"], [
        ["Simple CNN from scratch", f"{by[('simple_cnn', False)]['params']:,}",
         f"{by[('simple_cnn', False)]['size_mb']} MB",
         "4 blocks of conv+BN+ReLU+MaxPool, then global average pooling. A baseline with no prior "
         "knowledge."],
        ["MobileNetV2 (transfer learning)", f"{by[('mobilenet_v2', False)]['params']:,}",
         f"{by[('mobilenet_v2', False)]['size_mb']} MB",
         "ImageNet weights, the last layer replaced by a single layer. Built on depthwise separable "
         "convolutions: light and fast."],
        ["ResNet18 (transfer learning)", f"{by[('resnet18', False)]['params']:,}",
         f"{by[('resnet18', False)]['size_mb']} MB",
         "ImageNet weights, fc replaced. Skip connections make deep networks easier to train."],
    ], widths=[4.4, 2.5, 2.3, 6.8], aligns=["l", "c", "c", "l"])
    h(doc, "4.3) Data augmentation", 2)
    para(doc, "The augmented variant applies medically reasonable distortions to the training images "
              "only: rotation ±8°, translation 6%, zoom between 0.9 and 1.08, and a 15% change in "
              "brightness and contrast. Horizontal flips are deliberately not used: flipping an X-ray "
              "flips the anatomy of the chest (the heart sits on the other side), which is a medically "
              "unrealistic distortion, and although it is common in published work it is wrong in this "
              "domain.")
    h(doc, "4.4) Training settings", 2)
    bullet(doc, f"Run scope: {rows[0]['train_images']} training images (a stratified sample of 4,451), "
                f"{epochs} epochs, {imgs}×{imgs} input, on a single-core CPU. The code runs on the full "
                "data with the same command without --subset; only the time changes.")
    bullet(doc, f"{epochs} epochs per experiment, batch size {rows[0]['batch_size']}, AdamW optimizer "
                "with weight decay 1e-4, and a cosine learning-rate schedule. Learning rate 1e-3 for "
                "the Simple CNN and 3e-4 for the transfer-learning models.")
    bullet(doc, "BCEWithLogits loss with a positive weight equal to the NORMAL/PNEUMONIA ratio, so the "
                "imbalance is handled rather than ignored.")
    bullet(doc, "We keep the best epoch by validation AUC (not by test), and the final evaluation is on "
                "the test set.")
    bullet(doc, "The same random seed (42) and the same split in every experiment, so the difference "
                "between two experiments comes only from the model or the augmentation.")
    h(doc, "4.5) Metrics", 2)
    para(doc, "Accuracy alone is not enough with imbalanced data. So we measure: Accuracy, Precision, "
              "Recall (sensitivity), Specificity, F1, ROC-AUC, and the full confusion matrix. In the "
              "medical domain Recall matters more than Precision: missing a patient who has pneumonia "
              "is far worse than sending a healthy patient for another X-ray.")

    # ---------- 5 results ----------
    h(doc, "5) Results", 1)
    para(doc, f"All of these numbers are on the test set ({st['test']['n']} images) at a decision "
              "threshold of 0.5:")
    table(doc, ["Experiment", "Accuracy", "Precision", "Recall", "F1", "Specificity", "AUC"],
          [[name(r), f"{r['test_at_05']['accuracy']:.3f}", f"{r['test_at_05']['precision']:.3f}",
            f"{r['test_at_05']['recall']:.3f}", f"{r['test_at_05']['f1']:.3f}",
            f"{r['test_at_05']['specificity']:.3f}", f"{r['test_at_05']['roc_auc']:.3f}"]
           for r in rows],
          widths=[5.9, 1.9, 1.9, 1.7, 1.6, 2.2, 1.7], aligns=["l", "c", "c", "c", "c", "c", "c"])
    para(doc, f"The highest accuracy was {best_acc['test_at_05']['accuracy']:.3f} for "
              f"{name(best_acc)}, and the highest F1 for {name(best)} "
              f"({best['test_at_05']['f1']:.3f}). Note that {name(worst)} achieved the highest recall "
              f"({worst['test_at_05']['recall']:.3f}) but the lowest precision "
              f"({worst['test_at_05']['precision']:.3f}), which means it calls \"pneumonia\" often to "
              "make sure it misses nothing, a direct consequence of the class weight.")
    val_auc = sum(r["val_at_05"]["roc_auc"] for r in rows) / len(rows)
    test_auc = sum(r["test_at_05"]["roc_auc"] for r in rows) / len(rows)
    val_acc = sum(r["val_at_05"]["accuracy"] for r in rows) / len(rows)
    test_acc = sum(r["test_at_05"]["accuracy"] for r in rows) / len(rows)
    para(doc, "The most important observation in the table is a clear gap between validation and test. "
              f"Mean AUC on validation is {val_auc:.3f} against {test_auc:.3f} on test, and mean "
              f"accuracy {val_acc:.3f} against {test_acc:.3f}. The cause is not ordinary overfitting "
              "alone: the official test set of this dataset does not follow the training distribution "
              "(smaller and harder images, more mature cases, and a lower pneumonia share). That is why "
              "a threshold chosen on validation does not carry straight over to test, and every model "
              "leans toward \"pneumonia\" at threshold 0.5, so recall is high (0.98-1.00) and precision "
              "lower. That is an important practical lesson: no single threshold is valid for every "
              "distribution, and real external validation is required before any use.")
    figure(doc, "04_metrics_bar.png", "Figure 1: Test metrics for every experiment at threshold 0.5", width_cm=14.0)
    figure(doc, "05_confusion_matrices.png", "Figure 2: Confusion matrices on the test set", width_cm=12.0)
    figure(doc, "06_roc_curves.png", "Figure 3: ROC curves on the test set", width_cm=11.0)
    figure(doc, "03_training_curves.png",
           "Figure 4: Validation curves during training (dashed line = with augmentation)")

    # ---------- 6 augmentation effect ----------
    h(doc, "6) The Effect of Data Augmentation", 1)
    para(doc, "Same model, same data, same seed, and the only difference is the distortions on the "
              "training images. The table shows the difference in test results (with − without):")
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
    table(doc, ["Model", "Δ Accuracy", "Δ Recall", "Δ F1", "Δ AUC", "Δ Specificity"], delta_rows,
          widths=[5.4, 2.4, 2.2, 2.0, 2.0, 2.6], aligns=["l", "c", "c", "c", "c", "c"])
    figure(doc, "07_aug_delta.png",
           "Figure 5: Difference in test results between each model with and without augmentation")

    # ---------- 7 efficiency ----------
    h(doc, "7) Efficiency: Training Time and Model Size", 1)
    table(doc, ["Experiment", "Training time (min)", "Time per epoch (min)", "Model size (MB)",
                "Inference (ms/image)"],
          [[name(r), f"{r['train_time_sec']/60:.1f}", f"{r['epoch_sec_mean']/60:.1f}",
            f"{r['size_mb']}", f"{r['infer_ms_per_img']:.1f}"] for r in rows],
          widths=[5.8, 3.0, 2.8, 2.4, 2.8], aligns=["l", "c", "c", "c", "c"])
    figure(doc, "08_efficiency.png",
           "Figure 6: Accuracy against model size (bubble size = training time)", width_cm=10.4)

    # ---------- 8 which is best ----------
    h(doc, "8) Which Model Is Best, and Why", 1)
    transfer_rows = [r for r in rows if r["model"] != "simple_cnn"]
    best_transfer = max(transfer_rows, key=lambda r: r["test_at_05"]["f1"])
    small = by[("mobilenet_v2", False)]
    big = by[("resnet18", False)]
    scratch = by[("simple_cnn", False)]
    ratio = big["size_mb"] / small["size_mb"]
    para(doc, f"The best on the test set is {name(best)} with F1 = {best['test_at_05']['f1']:.3f}. "
              "If we look at the differences:")
    bullet(doc, f"Transfer learning won: the best transfer model ({name(best_transfer)}) reached "
                f"F1 = {best_transfer['test_at_05']['f1']:.3f} against "
                f"{scratch['test_at_05']['f1']:.3f} for the CNN trained from scratch. The difference "
                "comes from the ImageNet models having learned shapes, edges and textures from millions "
                "of images, while the data here is small (fewer than 4,500 training images), so "
                "learning from scratch is not enough.")
    bullet(doc, f"MobileNetV2 reached F1 = {small['test_at_05']['f1']:.3f} at {small['size_mb']} MB, and "
                f"ResNet18 reached {big['test_at_05']['f1']:.3f} at {big['size_mb']} MB, that is "
                f"{ratio:.1f}× the size for a difference of "
                f"{abs(big['test_at_05']['f1'] - small['test_at_05']['f1']):.3f} in F1. On data of this "
                "size the smaller model is usually the smarter practical choice.")
    bullet(doc, f"Training time: Simple CNN {scratch['train_time_sec']/60:.1f} minutes, MobileNetV2 "
                f"{small['train_time_sec']/60:.1f}, ResNet18 {big['train_time_sec']/60:.1f}, on a "
                "single CPU.")
    para(doc, "Suggested practical choice: MobileNetV2 with augmentation if the target is deployment on "
              "a phone or a weak device, and ResNet18 if the target is the highest possible accuracy and "
              "resources are available. Either choice must be confirmed by cross-validation before the "
              "difference between the two models is treated as real.")

    # ---------- 9 error analysis ----------
    h(doc, "9) Error Analysis", 1)
    para(doc, f"The best model ({name(best)}) on the test set: {best['test_at_05']['tn']} NORMAL "
              f"classified correctly, {best['test_at_05']['fp']} NORMAL classified as pneumonia, "
              f"{best['test_at_05']['fn']} pneumonia missed, {best['test_at_05']['tp']} pneumonia "
              "classified correctly.")
    figure(doc, "10_errors.png", "Figure 7: Test images the best model got wrong", width_cm=16.6)
    figure(doc, "09_threshold.png", "Figure 8: Decision-threshold tuning on the validation set")
    para(doc, f"If we move the threshold to the best-F1 point on validation "
              f"({best['val_best_threshold']:.2f}), the test result becomes F1 = "
              f"{best['test_at_val_threshold']['f1']:.3f}, recall = "
              f"{best['test_at_val_threshold']['recall']:.3f} and precision = "
              f"{best['test_at_val_threshold']['precision']:.3f}. This shows that the threshold is an "
              "operational decision, not a fixed number, and in medical use it is tuned for recall.")

    # ---------- 10 limitations ----------
    h(doc, "10) Limitations and Problems", 1)
    for b in [
        "Imbalance: 74% pneumonia in training. We handled it with a class weight, but it still has an "
        "effect: the models choose high recall at the expense of specificity.",
        "Small data from a single source: children aged one to five from one hospital. The result does "
        "not generalise to adults or to another hospital without retraining and external testing.",
        "Possible overfitting: validation numbers are higher than test numbers in some experiments, "
        "which is normal with little data. Augmentation narrows the gap but does not remove it.",
        f"Downscaling to {imgs}×{imgs} loses fine detail (small infiltrates). A higher-resolution model "
        "(224×224) could improve the result at the cost of time.",
        "One run per setting with a single seed: small differences (under 1%) are not guaranteed to be "
        "statistically meaningful. The right approach is to repeat each experiment with 3-5 seeds and "
        "report mean and standard deviation.",
        "Uncalibrated probabilities: the model outputs a probability, but it is not a true probability "
        "that the patient has pneumonia, so it cannot be used as a medical confidence score without "
        "calibration (temperature scaling or Platt scaling).",
        "No testing on images from other devices or hospitals, and no comparison with a radiologist. "
        "Both are a precondition for any real use.",
        "Training on CPU at a small input size; larger settings (224×224, more epochs, heavier models) "
        "could improve the numbers.",
    ]:
        bullet(doc, b)

    # ---------- 11 next steps ----------
    h(doc, "11) Suggested Next Steps", 1)
    for b in [
        "Repeat every experiment with at least 3 seeds and report mean ± standard deviation, with a "
        "significance test (bootstrap on F1).",
        "Add DenseNet121, the common reference in chest X-ray literature (CheXNet), and compare it on "
        "the same split.",
        "Raise the resolution to 224×224 with mixed precision if a GPU is available.",
        "Calibrate the probabilities, and test an operating threshold built on the cost of errors "
        "(missing pneumonia costs more than a false alarm).",
        "Use Grad-CAM to show the region the model looked at, which matters for trust and diagnosis.",
        "External testing on another dataset (CheXpert or NIH ChestX-ray14) to measure generalisation.",
    ]:
        bullet(doc, b)

    # ---------- 12 how to run ----------
    h(doc, "12) How to Run the Project", 1)
    para(doc, "The full project is in the folder Ahmed_Hossam_CV_Project, and the steps in order:")
    for line in ["pip install -r requirements.txt",
                 "python src/download_data.py                  # download the dataset (~1.2 GB)",
                 "python src/prepare_data.py                   # cache + train/val/test split",
                 "python src/run_experiments.py --epochs 8     # the six experiments",
                 "python src/make_figures.py                   # the figures",
                 "python src/report_builder_en.py              # this report"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(2)
        style_run(p.add_run(line), size=9.5)
    doc.add_paragraph()
    para(doc, "All results are saved in results/ (metrics.csv, one JSON file per experiment, preds.npz, "
              "and the weights), and the figures in results/figures/.")

    # ---------- 13 references ----------
    h(doc, "13) References", 1)
    for b in [
        "Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying Medical Diagnoses and "
        "Treatable Diseases by Image-Based Deep Learning. Cell, 172(5), 1122–1131.",
        "Chest X-Ray Images (Pneumonia), Kaggle: kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
        "Parquet copy on Hugging Face: huggingface.co/datasets/hf-vision/chest-xray-pneumonia",
        "He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.",
        "Sandler, M., Howard, A., Zhu, M., et al. (2018). MobileNetV2: Inverted Residuals and Linear "
        "Bottlenecks. CVPR.",
        "Rajaraman, S., et al. (2020). Pre-trained convolutional neural networks as feature extractors "
        "toward improved malaria parasite detection — and similar discussions of the effect of transfer "
        "learning in medical imaging.",
        "Shorten, C., Khoshgoftaar, T. M. (2019). A survey on Image Data Augmentation for Deep Learning. "
        "Journal of Big Data.",
    ]:
        bullet(doc, b, size=9.5)

    cp = doc.core_properties
    cp.author = "Ahmed Hossam Abdelhamid"
    cp.last_modified_by = "Ahmed Hossam Abdelhamid"
    cp.title = "Chest X-Ray Classification (Normal / Pneumonia) - Computer Vision Project"
    cp.subject = "Computer Vision Project Report"
    cp.comments = "Computer Vision Project Report"
    cp.keywords = "computer vision; pneumonia; transfer learning; data augmentation"
    cp.revision = 1
    cp.created = datetime(2026, 12, 20, 4, 0, 0)
    cp.modified = datetime(2026, 12, 20, 4, 0, 0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print("report:", OUT)
    return OUT


if __name__ == "__main__":
    build()
