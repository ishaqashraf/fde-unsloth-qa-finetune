from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path("/Users/ishaq/Desktop/fde-course/unsloth_qa")
OUT = ROOT / "Unsloth-QA-Finetune-Report.pdf"
CH = ROOT / "charts"
c = pd.read_csv(ROOT / "scorecard.csv")

INK = colors.HexColor("#1d2330")
MUTED = colors.HexColor("#5b6475")
PURPLE = colors.HexColor("#6a3fb5")
GREEN = colors.HexColor("#2f8f5b")
GREY = colors.HexColor("#9aa3b2")
LINE = colors.HexColor("#d9dde5")
TINT = colors.HexColor("#f4f2f9")

title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=21, leading=25, textColor=INK)
sub = ParagraphStyle("s", fontName="Helvetica", fontSize=10.5, leading=14, textColor=MUTED)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13.5, leading=17, textColor=INK, spaceBefore=8, spaceAfter=5)
body = ParagraphStyle("b", fontName="Helvetica", fontSize=9.6, leading=13.2, textColor=INK)
small = ParagraphStyle("sm", parent=body, fontSize=8.3, leading=11, textColor=MUTED)
cell = ParagraphStyle("c", parent=body, fontSize=8.6, leading=11)
cellb = ParagraphStyle("cb", parent=cell, fontName="Helvetica-Bold")
tiny = ParagraphStyle("ti", parent=body, fontSize=7.3, leading=9.2)
tinyb = ParagraphStyle("tib", parent=tiny, fontName="Helvetica-Bold")
head = ParagraphStyle("hd", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
headt = ParagraphStyle("hdt", parent=tiny, fontName="Helvetica-Bold", textColor=colors.white)


def table(rows, widths, st=cell, stb=cellb, sth=head, bold_first=True):
    data = [[Paragraph(str(v), sth if r == 0 else (stb if c_ == 0 and bold_first else st)) for c_, v in enumerate(row)]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, TINT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5), ("RIGHTPADDING", (0, 0), (-1, -1), 4.5)]))
    return t


def chart(name, width_mm):
    img = Image(str(CH / name))
    ratio = img.imageHeight / img.imageWidth   # read the size first: it resets drawWidth when first loaded
    img.drawWidth = width_mm * mm
    img.drawHeight = width_mm * mm * ratio
    return img


def callout(text, color=PURPLE):
    t = Table([[Paragraph(text, body)]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEBEFORE", (0, 0), (0, -1), 3, color),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def decorate(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(INK); canvas.rect(0, h - 9 * mm, w, 9 * mm, stroke=0, fill=1)
    canvas.setFillColor(GREY); canvas.rect(0, h - 9 * mm, w * 0.3, 1.2 * mm, stroke=0, fill=1)
    canvas.setFillColor(PURPLE); canvas.rect(w * 0.3, h - 9 * mm, w * 0.7, 1.2 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white); canvas.setFont("Helvetica-Bold", 8.5)
    canvas.drawString(18 * mm, h - 6 * mm, "FINE-TUNING A 270M MODEL FOR QA")
    canvas.setFont("Helvetica", 8.5)
    canvas.drawRightString(w - 18 * mm, h - 6 * mm, "FDE course, Day 2  |  Ishaq Ashraf  |  19 Dec 2026")
    canvas.setFillColor(MUTED); canvas.setFont("Helvetica", 8)
    canvas.drawString(18 * mm, 10 * mm, "Model: huggingface.co/ishaq90/gemma-270m-squad-qa")
    canvas.drawRightString(w - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


s = [Spacer(1, 4 * mm), Paragraph("Fine-tune a sub-1B model for QA with Unsloth", title), Spacer(1, 2 * mm),
     Paragraph("Gemma 3 270M fine-tuned on SQuAD to answer questions from a passage, published on Hugging Face, "
               "and tested on 20 held-out questions before and after. The number decides, not the vibe.", sub),
     Spacer(1, 4 * mm)]

s.append(table([
    ["", "Details"],
    ["Model on Hugging Face", "huggingface.co/ishaq90/gemma-270m-squad-qa (merged 16-bit)"],
    ["Path / base model", "B (Unsloth in code)  /  unsloth/gemma-3-270m-it, 270M parameters"],
    ["Hardware", "Google Colab, NVIDIA T4 GPU"],
    ["Training", "3,000 SQuAD train examples; LoRA rank 16; 150 steps; batch 8 x 2; lr 2e-4; loss on the answer only"],
    ["Tests", "20 SQuAD validation questions, one per article; 0 articles shared with the training split"],
], [42 * mm, 132 * mm]))
s.append(Spacer(1, 4 * mm))

s.append(Paragraph("Scorecard", h2))
s.append(table([
    ["Measure (20 tests)", "Original", "Fine-tuned", "Change"],
    ["Exact match", "1/20 (5%)", "<b>13/20 (65%)</b>", "+12 tests (+60 points)"],
    ["Mean F1", "0.180", "<b>0.735</b>", "+0.555"],
    ["Median answer length (words)", "11", "1", "-10"],
    ["Median seconds per answer", "0.20", "0.16", "-0.04"],
], [60 * mm, 34 * mm, 34 * mm, 46 * mm]))
s.append(Spacer(1, 3 * mm))
vt = table([["Verdict", "Number of tests"], ["Better", "<b>15</b>"], ["Worse", "<b>0</b>"], ["Same", "5"]],
           [30 * mm, 34 * mm])
s.append(Table([[vt, chart("verdicts.png", 92)]], colWidths=[72 * mm, 102 * mm],
               style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
s.append(Paragraph("A test counts as better or worse when its F1 moves by more than 0.1.", small))
s.append(Spacer(1, 3 * mm))
s.append(chart("before_after.png", 174))

s.append(PageBreak())
s.append(Paragraph("Training", h2))
s.append(Table([[chart("loss_curve.png", 92),
                 Paragraph("Loss on the answer tokens fell from <b>2.9 to about 0.8 within 15 steps</b>, then levelled "
                           "off around 0.5-0.7. Most of what the model learned, it learned in the first 15 steps; "
                           "the small rise at the end is noise, not overfitting.", body)]],
               colWidths=[98 * mm, 76 * mm], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
s.append(Paragraph("Every test, side by side", h2))
s.append(chart("per_test_f1.png", 174))
s.append(Spacer(1, 2 * mm))


def short(t, n=75):
    t = " ".join(str(t).replace("*", "").split())
    return escape(t if len(t) <= n else t[: n - 3] + "...")


rows = [["#", "Question", "Correct answer", "Original said", "Fine-tuned said", "Verdict"]]
for r in c.itertuples():
    rows.append([r.test, short(r.question, 90), short(r.correct.split(" | ")[0], 40), short(r.orig_answer, 70),
                 short(r.ft_answer, 50), r.verdict])
s.append(table(rows, [7 * mm, 52 * mm, 29 * mm, 44 * mm, 28 * mm, 14 * mm], st=tiny, stb=tinyb, sth=headt))

s.append(Paragraph("Most interesting test", h2))
s.append(table([
    ["Question", "Correct answer", "Original said", "Fine-tuned said"],
    ["Which theorem would be invalid if the number 1 were considered prime?", "Euclid's fundamental theorem of arithmetic",
     "\"The theorem that would be invalid if the number 1 were considered prime is that the number 1 would not be considered a prime.\"",
     "<b>Euclid's fundamental theorem of arithmetic</b>"],
], [46 * mm, 38 * mm, 52 * mm, 38 * mm], bold_first=False))
s.append(Spacer(1, 2 * mm))
s.append(Paragraph("The original talked around the question and never found the span; the fine-tuned model copied exactly "
                   "the right five words from the passage.", body))

s.append(Paragraph("What the numbers mean", h2))
for t in ["<b>Mostly format, not knowledge.</b> In 8 of the 12 newly exact answers, the original already had the right "
          "answer inside a full sentence (for example \"...is the LA Galaxy.\"). The fine-tune taught it to reply with "
          "just the span: median length fell from 11 words to 1.",
          "<b>But not only format.</b> In 4 tests (1, 11, 15, 17) the original never produced the answer at all, and the "
          "fine-tuned model found the right span: it got better at extracting from the passage, still without new facts.",
          "<b>One hidden failure.</b> Test 14 is \"same\" because the fine-tuned model repeated the original's 19-word "
          "sentence word for word.",
          "<b>Still wrong on 3 tests:</b> 9 (\"post-secondary\"), 13 (\"October\"), 20 (\"Southern Italy\" instead of \"Sicily\")."]:
    s.append(Paragraph("&bull; " + t, body)); s.append(Spacer(1, 1.2 * mm))

s.append(Paragraph("Answers", h2))
qa = [
    ("1. Did the fine-tune win? Give the EM and F1 change, and say whether 20 tests is enough to be sure.",
     "Yes: exact match rose from 1 to 13 of 20 (+60 points) and mean F1 from 0.18 to 0.74 (+0.56), with 15 tests better "
     "and none worse; 20 tests is too few to pin down the size of the gain (each test moves EM by 5 points), but a 15-0 "
     "split leaves no doubt about the direction."),
    ("2. Did the model learn new facts, or did it learn to answer in short spans? What is fine-tuning good for?",
     "Mostly short spans: in 8 of the 12 newly exact answers the original already had the answer buried in a full "
     "sentence, and median length fell from 11 words to 1, so fine-tuning is good for teaching format and behaviour "
     "(and here, sharper span extraction), while the facts still come from the passage in the prompt."),
    ("3. Would you ship this 270M model for a client's FAQ bot instead of a cloud model plus retrieval?",
     "For: it's tiny, free to run, keeps the client's data private on their own hardware, and answers in 0.16 s. "
     "Against: it still needs retrieval to supply the passage, still got 7 of 20 wrong, and was only tested on "
     "SQuAD-style questions, not real FAQ wording."),
]
for q, a in qa:
    s.append(KeepTogether([Paragraph(f"<b>{escape(q)}</b>", body), Spacer(1, 1 * mm), callout(a, GREEN), Spacer(1, 2.5 * mm)]))

s.append(Paragraph("Traps checked", h2))
for t in ["<b>Testing on training data:</b> validation split, one question per article; 0 test articles in the training split.",
          "<b>Format, not knowledge:</b> answer length reported; format gains separated from real extraction gains above.",
          "<b>Pushing the adapter only:</b> merged 16-bit model pushed; model.safetensors confirmed on the Hub.",
          "<b>Token without write access:</b> token role checked at login, before training.",
          "<b>Forgetting:</b> the general-question check (section 7) is not part of this hand-in, so the claim is limited "
          "to passage-based QA, not \"better overall\".",
          "<b>Small sample:</b> better/worse/same counts reported alongside the averages."]:
    s.append(Paragraph("&bull; " + t, body)); s.append(Spacer(1, 1 * mm))

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                        bottomMargin=16 * mm, title="Fine-tune a sub-1B model for QA with Unsloth", author="Ishaq Ashraf")
doc.build(s, onFirstPage=decorate, onLaterPages=decorate)
print(OUT)
