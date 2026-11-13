"""Build report/FruitQC_progress_report.pdf (2 pages) from report/results/ and the saved figures.

    .venv/bin/python report/build_report.py
Re-run report/run_all_models.py first if the models or the test set changed.
"""

import csv
import io
import json
from datetime import date
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus import Image as RLImage

ROOT = Path(__file__).resolve().parents[1]
RES = Path(__file__).parent / "results"
FIG = ROOT / "runs/v1/bundle/report/figures"
DATA = ROOT / "data/fruitnet_clean"
OUT = Path(__file__).parent / "FruitQC_progress_report.pdf"
AUTHOR = "Yaman Dansık"

# ---------------------------------------------------------------- fonts and styles
FONTS = Path("/System/Library/Fonts/Supplemental")
for name, file in [("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"), ("Arial-Italic", "Arial Italic.ttf"),
                   ("Arial-BoldItalic", "Arial Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic", boldItalic="Arial-BoldItalic")

INK, MUTE, ACC, LINE = colors.HexColor("#1d2330"), colors.HexColor("#5b6472"), colors.HexColor("#1f6f5c"), colors.HexColor("#d9dce1")
base = dict(fontName="Arial", textColor=INK)
S = dict(
    title=ParagraphStyle("title", fontName="Arial-Bold", fontSize=18, leading=22, textColor=INK),
    sub=ParagraphStyle("sub", fontName="Arial", fontSize=9.6, leading=13, textColor=MUTE),
    h2=ParagraphStyle("h2", fontName="Arial-Bold", fontSize=11.2, leading=14, textColor=ACC, spaceBefore=8, spaceAfter=3),
    body=ParagraphStyle("body", fontSize=9.3, leading=12.7, spaceAfter=3, **base),
    bullet=ParagraphStyle("bullet", fontSize=9.3, leading=12.5, leftIndent=11, bulletIndent=1, spaceAfter=2, **base),
    cap=ParagraphStyle("cap", fontName="Arial-Italic", fontSize=7.8, leading=10, textColor=MUTE, spaceBefore=2, spaceAfter=4),
    cell=ParagraphStyle("cell", fontSize=7.9, leading=9.8, **base),
    cellb=ParagraphStyle("cellb", fontName="Arial-Bold", fontSize=7.9, leading=9.8, textColor=INK),
    small=ParagraphStyle("small", fontSize=7.4, leading=9, alignment=1, **base),
    sl=ParagraphStyle("sl", fontSize=7.2, leading=8.8, **base),
    mcell=ParagraphStyle("mcell", fontSize=8, leading=9.6, alignment=1, **base),
    note=ParagraphStyle("note", fontSize=8.6, leading=11, spaceAfter=0, **base),
    h3=ParagraphStyle("h3", fontName="Arial-Bold", fontSize=8.8, leading=11, textColor=INK, spaceBefore=3, spaceAfter=2),
)
P = lambda text, style="body": Paragraph(text, S[style])
B = lambda text: Paragraph(text, S["bullet"], bulletText="•")

# ---------------------------------------------------------------- numbers (all read from the saved results)
models = {r["variant"]: r for r in csv.DictReader(open(RES / "all_models.csv"))}
info = json.loads((RES / "run_info.json").read_text())
mistakes = list(csv.DictReader(open(RES / "mistakes.csv")))
pct = lambda x, d=1: f"{float(x) * 100:.{d}f}%"
dep, dep32 = models["effnet_lite0_int8"], models["effnet_lite0_fp32"]
mnv8, mnv32 = models["mobilenetv3_int8"], models["mobilenetv3_fp32"]
drop = lambda a, b: (float(models[a]["exact"]) - float(models[b]["exact"])) * 100
n_test, n_groups = info["test_images"], info["photo_groups"]
n_wrong = len(mistakes)
pom = [m for m in mistakes if m["true_fruit"] == "pomegranate"]
org_good = [m for m in mistakes if m["true_fruit"] == "orange" and m["true_quality"] == "good"]
rng = lambda rows: f"{min(float(r['confidence']) for r in rows) * 100:.0f}–{max(float(r['confidence']) for r in rows) * 100:.0f}%"
fruit_errors = sum(m["true_fruit"] != m["predicted_fruit"] for m in mistakes)
assert len(pom) + len(org_good) + 3 == n_wrong and fruit_errors == 1, "mistake breakdown in the text no longer matches the data"


# ---------------------------------------------------------------- confusion matrices of the deployed model
W = A4[0] - 3.4 * cm  # text width
cmj = json.loads((RES / "confusion_deployed.json").read_text())
assert cmj["model"] == "effnet_lite0_int8"


def matrix_table(labels, cm, first_w, cell_w, corner, short=None):
    short = short or {}
    rows = [[Paragraph(f"<b>{corner}</b>", S["sl"])] + [Paragraph(short.get(l, l), S["small"]) for l in labels]]
    style = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0f3")),
             ("TOPPADDING", (0, 0), (-1, -1), 1.1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.1), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for i, name in enumerate(labels):
        row = [Paragraph(f"<b>{name}</b>", S["sl"])]
        for j in range(len(labels)):
            n = cm[i][j]
            row.append(Paragraph(f"<b>{n}</b>" if i == j or n else f"<font color='#9aa1ac'>{n}</font>", S["mcell"]))
            if i == j:
                style.append(("BACKGROUND", (j + 1, i + 1), (j + 1, i + 1), colors.HexColor("#e3f1ec")))
            elif n:
                style.append(("BACKGROUND", (j + 1, i + 1), (j + 1, i + 1), colors.HexColor("#f9d9d5")))
        rows.append(row)
    t = Table(rows, colWidths=[first_w] + [cell_w] * len(labels), hAlign="LEFT")
    t.setStyle(TableStyle(style))
    return t


def off_diagonal(labels, cm, noun):
    """non-zero off-diagonal cells, largest first, as 'N <true> called <predicted>'"""
    cells = [(cm[i][j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i][j]]
    return [f"{n} {t} {noun} called {p}" if noun else f"{n} {t} called {p}" for n, t, p in sorted(cells, reverse=True)]


FR, QU = cmj["fruits"], cmj["qualities"]
fq, qq = cmj["fruit"], cmj["quality"]
gi, mi, bi = QU.index("good"), QU.index("mixed"), QU.index("bad")
false_reject, missed = qq[gi][bi], qq[bi][gi] + qq[bi][mi]
assert false_reject > missed, "the 'errs on the safe side' sentence no longer holds"
assert all(m["true_quality"] == "good" and m["predicted_quality"] == "bad" for m in pom), "pomegranate errors are no longer good-called-bad"
matrices = Table([[matrix_table(FR, fq, 2.0 * cm, 1.28 * cm, "fruit", {"pomegranate": "pomegr."}),
                   matrix_table(QU, qq, 1.6 * cm, 1.35 * cm, "quality")]],
                 colWidths=[W * 0.56, W * 0.44])
matrices.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0)]))


# ---------------------------------------------------------------- figures
def jpeg_stream(img, quality=90):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return buf


def heatmap_figure():
    """Three rows of the Grad-CAM gallery of the deployed model: good apple, mixed apples, bad limes."""
    gal = Image.open(FIG / "gradcam_gallery_effnet_lite0.png").convert("RGB")
    rh = gal.height / 10
    rows = [gal.crop((0, int(i * rh), gal.width, int((i + 1) * rh))) for i in (0, 5, 8)]
    out = Image.new("RGB", (gal.width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    return out


def thumb(path, size=240):
    im = Image.open(DATA / path).convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((l, t, l + s, t + s)).resize((size, size))


# ---------------------------------------------------------------- content
W = A4[0] - 3.4 * cm
story = [
    P("FruitQC: progress report", "title"),
    P("Lightweight multi-task deep learning and explainable AI for automated fruit sorting on edge devices", "sub"),
    P(f"{AUTHOR} · {date.today():%d %B %Y} · builds on FruitQ-GradeX (Dutta et al., ICRITO 2025)", "sub"),
    Spacer(1, 4),

    P("1. Goal", "h2"),
    P("A system that looks at fruit through a camera and answers two questions at once: <b>which fruit it is</b> "
      "(apple, banana, lime, orange, pomegranate) and <b>its quality</b> (good, bad, or a mixed batch of good and bad fruit), "
      "with a heat map showing which parts of the picture drove each answer. It must run on a Raspberry Pi 5, "
      "so the models have to be small and fast."),

    P("2. What was done", "h2"),
    B("<b>Data.</b> FruitNet: 17,097 phone photos, 5 fruits × 3 qualities = 15 classes. About a third are near-copies of other photos "
      "(augmented or burst shots), so photos were grouped and each group kept inside one split: 11,999 train / 2,533 validation / 2,565 test. "
      "(On the paper's CNN this changed the score by only about half a point.)"),
    B("<b>Model design.</b> One shared image-feature extractor feeds two small output layers, one for the fruit and one for the quality "
      "(multi-task learning, as in the paper this project builds on)."),
    B("<b>Models compared.</b> EfficientNet-Lite0 and MobileNetV3-Large (small networks made for edge devices, pretrained and fine-tuned), "
      "and the paper's own CNN re-implemented with its training recipe as a baseline. Each trained in under an hour on a Colab GPU."),
    B("<b>Shrinking for the Pi.</b> 8-bit quantisation (numbers stored as 8-bit integers) and structured pruning "
      "(removing 30 % or 50 % of the channels, then fine-tuning)."),
    B("<b>Explainability.</b> Grad-CAM heat maps for both outputs. Each output layer is linear on top of the shared features, so the maps are "
      "computed directly from the model's last feature map. No gradient computation is needed, so this also works on 8-bit models."),
    B(f"<b>Evaluation.</b> All 10 model variants were run on a MacBook over the same {n_test:,} held-out test images "
      f"(from {n_groups} distinct photo groups). The 95 % ranges come from resampling whole photo groups."),

    P("3. Results: all models on the held-out test set", "h2"),
]

# results table
head = ["Model", "Bits", "Pruned", "Size (MB)", "Fruit F1", "Quality F1", "Both right [95 % range]", "Bad fruit caught"]
names = {"effnet_lite0": "EfficientNet-Lite0", "mobilenetv3": "MobileNetV3-Large", "paper_cnn": "FruitQ-GradeX CNN (baseline)"}
rows = [[Paragraph(h, S["cellb"]) for h in head]]
order = ["effnet_lite0_fp32", "effnet_lite0_int8", "mobilenetv3_fp32", "mobilenetv3_int8", "paper_cnn_fp32", "paper_cnn_int8",
         "effnet_lite0_p30_fp32", "effnet_lite0_p30_int8", "effnet_lite0_p50_fp32", "effnet_lite0_p50_int8"]
for v in order:
    r = models[v]
    fam = v.rsplit("_", 1)[0].split("_p")[0] if "_p" in v else v.rsplit("_", 1)[0]
    label = names[fam] + (" (deployed)" if v == "effnet_lite0_int8" else "")
    cells = [label, "8" if r["precision"] == "int8" else "32", r["pruned"].replace(" %", "%"), f"{float(r['size_mb']):.1f}",
             f"{float(r['fruit_f1']):.3f}", f"{float(r['quality_f1']):.3f}",
             f"<b>{pct(r['exact'])}</b> [{pct(r['exact_lo'])}, {pct(r['exact_hi'])}]", pct(r["bad_recall"])]
    rows.append([Paragraph(c, S["cell"]) for c in cells])
cw = [4.7 * cm, 0.9 * cm, 1.3 * cm, 1.4 * cm, 1.4 * cm, 1.6 * cm, 3.9 * cm, 1.9 * cm]
cw = [c * W / sum(cw) for c in cw]
tbl = Table(rows, colWidths=cw, repeatRows=1)
hl = 1 + order.index("effnet_lite0_int8")
tbl.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0f3")), ("BACKGROUND", (0, hl), (-1, hl), colors.HexColor("#e3f1ec")),
    ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2), ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ("LINEABOVE", (0, 0), (-1, 0), 0.8, MUTE), ("LINEBELOW", (0, -1), (-1, -1), 0.8, MUTE),
]))
story += [
    tbl,
    P("Fruit F1 / Quality F1: macro-averaged scores for each output (1.000 = perfect). Both right: the fruit and the quality are both correct. "
      "Bad fruit caught: share of bad fruit that was not passed as good or mixed.", "cap"),
    B(f"Both small networks reach about <b>99.5 %</b> with fruit and quality both correct. The fruit is recognised almost perfectly "
      f"(F1 {float(dep32['fruit_f1']):.3f}), so nearly all remaining errors are in the quality judgement."),
    B(f"8-bit storage makes the model {float(dep32['size_mb']) / float(dep['size_mb']):.1f}× smaller ({float(dep32['size_mb']):.1f} to {float(dep['size_mb']):.1f} MB) "
      f"and costs EfficientNet-Lite0 only {drop('effnet_lite0_fp32', 'effnet_lite0_int8'):.1f} points, but costs MobileNetV3 {drop('mobilenetv3_fp32', 'mobilenetv3_int8'):.1f}. "
      "EfficientNet-Lite0 in 8-bit is therefore the model chosen for the Pi."),
    B(f"Pruning is not free: removing 30 % / 50 % of the channels costs {drop('effnet_lite0_int8', 'effnet_lite0_p30_int8'):.1f} / "
      f"{drop('effnet_lite0_int8', 'effnet_lite0_p50_int8'):.1f} points (8-bit models)."),
    KeepTogether([
        P("Confusion matrices of the deployed model: fruit output (left), quality output (right). Rows: true class. Columns: predicted class.", "cap"),
        matrices,
        Spacer(1, 2),
        P(f"Fruit: {'; '.join(off_diagonal(FR, fq, '')) or 'no errors'}. Quality: {'; '.join(off_diagonal(QU, qq, ''))}. "
          f"Mostly false alarms ({len(pom)} of the {false_reject} are one pomegranate scene), not missed defects: "
          "the safer direction for quality control.", "note"),
    ]),
]
hm = heatmap_figure()
hw = W * 0.66
story += [
    KeepTogether([
        P("4. What the model looks at", "h2"),
        RLImage(jpeg_stream(hm), width=hw, height=hw * hm.height / hm.width),
        P("Rows: a good apple, a mixed batch of apples, and a bad batch of limes. Columns: the photo, the fruit heat map, the quality heat map, and the "
          "quality heat map by the Grad-CAM++ variant. Warm colours mark the pixels that pushed the decision towards the predicted class.", "cap"),
    ]),
    P("In these examples the fruit map sits on the fruit and not on the background. For the good apple the quality maps cover most of the fruit; "
      "for the mixed batch they spread over several fruits at once, as expected for a batch-level label; for the bad limes they concentrate "
      "on the dark, spotted fruit. The maps are coarse (a 7 × 7 grid over the photo), so they show regions, not exact outlines of defects."),

    P("5. Mistake analysis", "h2"),
    P(f"The deployed model (8-bit EfficientNet-Lite0) makes <b>{n_wrong} mistakes in {n_test:,} test images ({n_wrong / n_test:.1%})</b>. "
      f"Only {fruit_errors} is a wrong fruit; the other {n_wrong - fruit_errors} are quality calls. They are not spread evenly:"),
]

# mistakes strip: six distinct scenes
pick = [("images/pomegranate_good/IMG20200728181713.jpg", "good pomegranate", "bad"),
        ("images/orange_good/IMG_2567.jpg", "good orange", "bad"),
        ("images/orange_good/IMG_2616.jpg", "good orange", "bad"),
        ("images/orange_bad/IMG_2560.jpg", "bad orange", "good"),
        ("images/lime_bad/IMG_20190923_183715.jpg", "bad lime", "orange"),
        ("images/banana_mixed/IMG20200730132804.jpg", "mixed bananas", "good")]
assert all(p[0] in {m["image"] for m in mistakes} for p in pick), "a pictured example is no longer a mistake"
ts = 2.55 * cm
strip = Table([[RLImage(jpeg_stream(thumb(p[0])), width=ts, height=ts) for p in pick],
               [Paragraph(f"true: {p[1]}<br/><font color='#b42318'>said: {p[2]}</font>", S["small"]) for p in pick]],
              colWidths=[W / 6] * 6)
strip.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
story += [strip, P("Examples of the mistakes, one per scene (the pomegranate is shown once; it has nine more copies in the test set).", "cap")]

cause = [[Paragraph(h, S["cellb"]) for h in ("Count", "What the photo is", "Model said", "Possible reason")]]
for row in [
    (str(len(pom)), "One good pomegranate held in a glove: two photos taken a second apart, plus their flipped, rotated and grey copies",
     f"bad ({rng(pom)} sure)", "One scene counted ten times. The dark crown and darker patches may look like damage."),
    (str(len(org_good)), "Good yellow-green oranges (in a hand or on grass) with skin marks", f"bad ({rng(org_good)} sure)",
     "Borderline case: a marked skin, and how strict the person labelling was."),
    ("1", "A bad orange in a hand", "good (87% sure)", "No damage is visible in this photo."),
    ("1", "A spotted yellow lime labelled bad", "orange (45% sure)", "The only wrong fruit, and the model was unsure."),
    ("1", "A mixed batch of bananas, photographed mostly as leaves", "good (72% sure)", "Only a few bananas are at the edge of the frame."),
]:
    cause.append([Paragraph(c, S["cell"]) for c in row])
ct = Table(cause, colWidths=[1.3 * cm, W * 0.38, 2.9 * cm, W - 1.3 * cm - W * 0.38 - 2.9 * cm], repeatRows=1)
ct.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0f3")), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("LINEABOVE", (0, 0), (-1, 0), 0.8, MUTE), ("LINEBELOW", (0, -1), (-1, -1), 0.8, MUTE)]))
story += [
    ct,
    Spacer(1, 4),
    B(f"The {n_wrong} errors come from a handful of scenes, not {n_wrong} independent failures. With only {n_groups} distinct photo groups in the test set, "
      f"the honest answer is a range, <b>{pct(dep['exact_lo'])} to {pct(dep['exact_hi'])}</b>, not a single number."),
    B("Several errors look like borderline cases whose label may depend on how strict the person labelling was, so the headroom on this dataset is probably small. "
      "The more important open question is how the model performs with a different camera and lighting, which this dataset cannot answer."),
]


# ---------------------------------------------------------------- page furniture
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 7.5)
    canvas.setFillColor(MUTE)
    canvas.drawString(1.7 * cm, 1.05 * cm, "FruitQC progress report")
    canvas.drawRightString(A4[0] - 1.7 * cm, 1.05 * cm, f"page {doc.page}")
    canvas.restoreState()


doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                      title="FruitQC progress report", author=AUTHOR)
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f",
                                                         leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=footer)])
doc.build(story)
print(f"wrote {OUT} ({doc.page} pages)")
