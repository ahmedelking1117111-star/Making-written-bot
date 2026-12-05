"""
essay_pdf_bot.py
Lecture PDF (with your highlights / notes / doctor's remarks)
  -> English-only "Essay Questions" PDF (black question, red answer)
  -> last page = one mnemonics slide for fast revision.

Install:  pip install google-genai reportlab python-telegram-bot
Env vars: GEMINI_API_KEY, TELEGRAM_TOKEN (only for bot mode)

CLI:  python essay_pdf_bot.py lecture.pdf            -> lecture_essay.pdf
Bot:  python essay_pdf_bot.py --bot                  -> send a PDF to the bot
"""
import json, os, re, sys
from xml.sax.saxutils import escape

from google import genai
from google.genai import types
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Frame, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle, KeepTogether)

MODELS = ["gemini-2.5-pro", "gemini-2.5-flash"]  # fallback order

RED = colors.HexColor("#E00000")
NAVY = colors.HexColor("#1F3864")

PROMPT = """You are a medical-school exam writer. Read the attached lecture PDF.
It may contain the student's highlights, handwritten/typed notes, and remarks
from the doctor about what will come in the exam. TREAT THOSE AS TOP PRIORITY.

Task: produce the MOST LIKELY ESSAY (written) exam questions for THIS lecture
with short, exam-ready model answers.

Rules:
- English only, even if the lecture contains Arabic (translate the idea).
- Use ONLY information in the lecture. No outside facts. Fix spelling only.
- Prioritise: highlighted text > doctor's remarks > bold/headings > rest.
- Question style: "What's ...?", "Compare between ...", "Enumerate ...",
  "Explain ...", "Write short notes on ...". Keep each question one line.
- Answers: telegraphic, 1-4 lines, use " & " or " - " between points,
  bold nothing, no bullets. Comparisons: one line per side, e.g. "Emetic: ...".
- Group questions under section headings that follow the lecture order.
- Mnemonics: 4-10 memorable mnemonics/acronyms/rules of thumb that cover the
  lecture's key lists. Each: a short topic, the mnemonic, what it stands for.
- Also give 5-8 "key_points": one-line must-know facts.

Return ONLY JSON:
{"title": str,
 "sections": [{"heading": str, "items": [{"q": str, "a": str}]}],
 "mnemonics": [{"topic": str, "mnemonic": str, "meaning": str}],
 "key_points": [str]}"""


# ----------------------------------------------------------------- Gemini
def extract(pdf_path: str) -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    with open(pdf_path, "rb") as f:
        part = types.Part.from_bytes(data=f.read(), mime_type="application/pdf")
    last = None
    for model in MODELS:
        try:
            r = client.models.generate_content(
                model=model, contents=[part, PROMPT],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", temperature=0.2))
            txt = re.sub(r"^```(?:json)?|```$", "", r.text.strip()).strip()
            return json.loads(txt)
        except Exception as e:  # try next model
            last = e
    raise RuntimeError(f"All models failed: {last}")


# -------------------------------------------------------------------- PDF
def _styles():
    base = dict(fontName="Helvetica-Bold", leading=17)
    return {
        "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=20,
                                textColor=NAVY, spaceAfter=10),
        "sec": ParagraphStyle("s", fontName="Helvetica-Bold", fontSize=16,
                              textColor=NAVY, spaceBefore=10, spaceAfter=6),
        "q": ParagraphStyle("q", fontSize=12, leftIndent=22, spaceBefore=9,
                            spaceAfter=3, **base),
        "a": ParagraphStyle("a", fontSize=12, textColor=RED, spaceAfter=2, **base),
        "slide_t": ParagraphStyle("st", fontName="Helvetica-Bold", fontSize=22,
                                  textColor=colors.white, alignment=TA_CENTER),
        "cell_h": ParagraphStyle("ch", fontName="Helvetica-Bold", fontSize=11,
                                 textColor=NAVY, leading=13),
        "cell_m": ParagraphStyle("cm", fontName="Helvetica-Bold", fontSize=13,
                                 textColor=RED, leading=15),
        "cell_t": ParagraphStyle("ct", fontName="Helvetica", fontSize=9.5,
                                 leading=11.5),
    }


def build_pdf(data: dict, out_path: str):
    S = _styles()
    pw, ph = A4
    lw, lh = landscape(A4)
    m = 1.6 * cm
    doc = BaseDocTemplate(out_path, pagesize=A4, title=data.get("title", "Essay"),
                          leftMargin=m, rightMargin=m, topMargin=m, bottomMargin=m)

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
        c.drawCentredString(c._pagesize[0] / 2, 0.8 * cm, f"- {d.page} -")
        c.restoreState()

    doc.addPageTemplates([
        PageTemplate("main", [Frame(m, m, pw - 2 * m, ph - 2 * m, id="f1")],
                     pagesize=A4, onPage=footer),
        PageTemplate("slide", [Frame(m, m, lw - 2 * m, lh - 2 * m, id="f2")],
                     pagesize=landscape(A4), onPage=footer),
    ])

    e = lambda s: escape(str(s)).replace("\n", "<br/>")
    story = [Paragraph(e(data.get("title", "Essay Questions")), S["title"])]

    n = 0
    for sec in data.get("sections", []):
        story.append(Paragraph(e(sec["heading"]), S["sec"]))
        for it in sec["items"]:
            n += 1
            story.append(KeepTogether([
                Paragraph(f"{n}- {e(it['q'])}", S["q"]),
                Paragraph(e(it["a"]), S["a"])]))

    # ---- mnemonic slide (landscape, last page)
    story += [NextPageTemplate("slide"), PageBreak()]
    banner = Table([[Paragraph("Quick Revision: Mnemonics &amp; Key Points",
                               S["slide_t"])]], colWidths=[lw - 2 * m])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY),
                                ("TOPPADDING", (0, 0), (-1, -1), 8),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [banner, Spacer(1, 8)]

    cells = []
    for mn in data.get("mnemonics", [])[:10]:
        cells.append([Paragraph(e(mn["topic"]), S["cell_h"]),
                      Paragraph(e(mn["mnemonic"]), S["cell_m"]),
                      Paragraph(e(mn["meaning"]), S["cell_t"])])
    cols = 3
    rows = [cells[i:i + cols] for i in range(0, len(cells), cols)]
    for r in rows:
        r += [""] * (cols - len(r))
    if rows:
        w = (lw - 2 * m) / cols
        t = Table(rows, colWidths=[w] * cols)
        t.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF8DC")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story += [t, Spacer(1, 8)]

    kp = data.get("key_points", [])
    if kp:
        story.append(Paragraph("Key points", S["cell_h"]))
        for k in kp:
            story.append(Paragraph("• " + e(k), S["cell_t"]))

    doc.build(story)


def process(pdf_path: str, out_path: str | None = None) -> str:
    out_path = out_path or re.sub(r"\.pdf$", "", pdf_path, flags=re.I) + "_essay.pdf"
    build_pdf(extract(pdf_path), out_path)
    return out_path


# --------------------------------------------------------------- Telegram
def run_bot():
    from telegram import Update
    from telegram.ext import (Application, CommandHandler, ContextTypes,
                              MessageHandler, filters)

    async def start(u: Update, c: ContextTypes.DEFAULT_TYPE):
        await u.message.reply_text("Send me a lecture PDF (with your notes) "
                                   "and I'll send back the essay-questions PDF.")

    async def on_pdf(u: Update, c: ContextTypes.DEFAULT_TYPE):
        doc = u.message.document
        if not doc.file_name.lower().endswith(".pdf"):
            return await u.message.reply_text("Please send a PDF.")
        msg = await u.message.reply_text("Working on it...")
        src = f"/tmp/{doc.file_unique_id}.pdf"
        await (await doc.get_file()).download_to_drive(src)
        try:
            out = process(src, f"/tmp/{doc.file_unique_id}_essay.pdf")
            with open(out, "rb") as f:
                await u.message.reply_document(
                    f, filename=re.sub(r"\.pdf$", "", doc.file_name, flags=re.I)
                    + "_essay.pdf")
            await msg.delete()
        except Exception as ex:
            await msg.edit_text(f"Failed: {ex}")

    app = Application.builder().token(os.environ["TELEGRAM_TOKEN"]).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.Document.PDF, on_pdf))
    app.run_polling()


if __name__ == "__main__":
    if "--bot" in sys.argv:
        run_bot()
    elif len(sys.argv) > 1:
        print(process(sys.argv[1]))
    else:
        print(__doc__)
