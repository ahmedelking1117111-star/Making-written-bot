"""
Essay PDF Bot (main.py)
Lecture PDF (with your highlights / notes / doctor's remarks)
  -> English-only "Essay Questions" PDF (black question, red answer)
  -> last page = one mnemonics slide for fast revision.

Env vars (required): GEMINI_API_KEY, TELEGRAM_TOKEN
Env vars (optional):
  ALLOWED_USERS  comma separated Telegram usernames (or numeric IDs) with
                 UNLIMITED use, e.g.  ahmed_k,@friend_name
                 Everyone else gets DAILY_LIMIT tries per day.
  DAILY_LIMIT    tries per day for users not in ALLOWED_USERS (default 3)
  GEMINI_MODELS  comma separated model list (overrides the default list)
  CACHE_DIR      where answers are cached (default: cache)
  PORT           starts a tiny health server for container hosts

Run:  python main.py              -> Telegram bot
      python main.py lecture.pdf  -> lecture_essay.pdf
"""
import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from xml.sax.saxutils import escape

from google import genai
from google.genai import types
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether,
                                NextPageTemplate, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------ settings
# Order = best quality first, cheapest last. Edit freely.
PREFERRED_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

# Seconds to wait before moving on to the NEXT model, so requests never
# overlap (saves tokens and avoids rate-limit storms).
DELAY_BETWEEN_MODELS = 5
# Retries on the SAME model for temporary errors (429 / 500 / 503 ...).
RETRIES_PER_MODEL = 2
RETRY_BACKOFF = 8  # seconds, multiplied by the attempt number

DEFAULT_DAILY_LIMIT = 3   # tries per day for users not in ALLOWED_USERS
MAX_FILE_MB = 20          # Telegram bots cannot download more than this
MAX_OUTPUT_TOKENS = 20000
MAX_MNEMONICS = 9
MAX_KEY_POINTS = 6
MAX_EXTRA_CHARS = 300     # length of the caption instructions

SKIP_WORDS = ("tts", "live", "image", "audio", "transcribe", "translate",
              "embedding", "robotics", "omni", "veo", "imagen")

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
- Cover every highlighted point and every remark of the doctor at least once.
- Question style: "What's ...?", "Compare between ...", "Enumerate ...",
  "Explain ...", "Write short notes on ...". Keep each question one line.
- Answers: telegraphic, 1-4 lines, use " & " or " - " between points,
  bold nothing, no bullets. Comparisons: one line per side, e.g. "Emetic: ...".
- Group questions under section headings that follow the lecture order.
  Headings are plain text (no letters or numbers in front).
- Do not repeat the same question twice.
- Use plain ASCII only: write beta, alpha, ->, >=, +/- (no Greek letters or
  special symbols).
- Mnemonics: 4-9 memorable mnemonics/acronyms/rules of thumb that cover the
  lecture's key lists. Each: a short topic, the mnemonic, what it stands for.
- Also give 5-6 "key_points": one-line must-know facts.

Return ONLY JSON:
{"title": str,
 "sections": [{"heading": str, "items": [{"q": str, "a": str}]}],
 "mnemonics": [{"topic": str, "mnemonic": str, "meaning": str}],
 "key_points": [str]}"""

# ------------------------------------------------------------ text clean
_REPLACE = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "Δ": "delta",
    "κ": "kappa", "λ": "lambda", "μ": "mu", "ω": "omega", "Ω": "omega",
    "→": "->", "←": "<-", "↑": "(up)", "↓": "(down)", "⇒": "=>",
    "≥": ">=", "≤": "<=", "×": "x", "≈": "~", "±": "+/-", "−": "-",
    "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "\u00a0": " ",
    "✓": "(ok)", "✗": "(x)",
}


def _clean(s) -> str:
    """Make text safe for the built-in PDF fonts (no black squares)."""
    s = str(s)
    for k, v in _REPLACE.items():
        s = s.replace(k, v)
    return s.encode("cp1252", "replace").decode("cp1252")


def _fmt(s) -> str:
    return escape(_clean(s)).replace("\n", "<br/>")


# --------------------------------------------------------- model helpers
def _model_candidates(client) -> list:
    """Models to try, in order. Uses what the API key can really access."""
    env = os.environ.get("GEMINI_MODELS", "").strip()
    if env:
        return [m.strip() for m in env.split(",") if m.strip()]

    available = None
    try:
        available = []
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            available.append(name)
    except Exception as e:
        logger.warning("Could not list models: %s", e)

    if not available:
        return list(PREFERRED_MODELS)

    order = [m for m in PREFERRED_MODELS if m in available]
    extras = [
        m for m in available
        if m.startswith("gemini-") and "flash" in m
        and m not in order
        and not any(w in m for w in SKIP_WORDS)
    ]
    extras.sort(reverse=True)
    return (order + extras) or list(PREFERRED_MODELS)


def _is_temporary(err: Exception) -> bool:
    s = str(err).lower()
    keys = ("429", "500", "502", "503", "504", "resource_exhausted",
            "unavailable", "overloaded", "deadline", "timed out", "timeout")
    return any(k in s for k in keys)


def _validate(data) -> dict:
    """Clean the model answer: drop empty items, duplicates, extras."""
    if not isinstance(data, dict):
        raise ValueError("Model did not return a JSON object")
    seen, sections, total = set(), [], 0
    for sec in data.get("sections") or []:
        items = []
        for it in (sec or {}).get("items") or []:
            q = str((it or {}).get("q", "")).strip()
            a = str((it or {}).get("a", "")).strip()
            key = re.sub(r"\W+", " ", q.lower()).strip()
            if not q or not a or key in seen:
                continue
            seen.add(key)
            items.append({"q": q, "a": a})
        if items:
            total += len(items)
            heading = str(sec.get("heading", "")).strip()
            heading = re.sub(r"^[A-Za-z0-9]{1,2}\s*[-.)]\s+", "", heading)
            sections.append({"heading": heading, "items": items})
    if total == 0:
        raise ValueError("Model returned no usable questions")
    mnem = [m for m in (data.get("mnemonics") or [])
            if isinstance(m, dict) and m.get("mnemonic")]
    kp = [str(k) for k in (data.get("key_points") or []) if str(k).strip()]
    return {
        "title": str(data.get("title") or "Essay Questions"),
        "sections": sections,
        "mnemonics": mnem[:MAX_MNEMONICS],
        "key_points": kp[:MAX_KEY_POINTS],
    }


def _parse_json(text: str) -> dict:
    txt = (text or "").strip()
    txt = re.sub(r"^```(?:json)?", "", txt).strip()
    txt = re.sub(r"```$", "", txt).strip()
    return _validate(json.loads(txt))


# ----------------------------------------------------------------- cache
def _cache_path(key: str) -> str:
    d = os.environ.get("CACHE_DIR", "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, key + ".json")


def _cache_get(key: str):
    try:
        with open(_cache_path(key), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _cache_put(key: str, data: dict):
    try:
        with open(_cache_path(key), "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception as e:
        logger.warning("Cache write failed: %s", e)


# ----------------------------------------------------------------- Gemini
def extract(pdf_path, extra="", status=None) -> dict:
    """Return the questions JSON. `status(text)` reports progress."""
    def say(text):
        if status:
            try:
                status(text)
            except Exception:
                pass

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    with open(pdf_path, "rb") as f:
        raw = f.read()
    extra = (extra or "").strip()[:MAX_EXTRA_CHARS]

    key = hashlib.sha256(
        raw + extra.encode() + PROMPT.encode()).hexdigest()[:40]
    cached = _cache_get(key)
    if cached:
        logger.info("Cache hit - no tokens used")
        say("Found this file in cache, building the PDF...")
        return cached

    prompt = PROMPT
    if extra:
        prompt += ("\n\nExtra instructions from the student (follow them, "
                   "but keep all rules above):\n" + extra)

    client = genai.Client(api_key=api_key)
    part = types.Part.from_bytes(data=raw, mime_type="application/pdf")
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        max_output_tokens=MAX_OUTPUT_TOKENS)

    models = _model_candidates(client)
    logger.info("Models to try: %s", models)
    last = None

    for i, model in enumerate(models):
        if i > 0:
            logger.info("Waiting %ss before next model...",
                        DELAY_BETWEEN_MODELS)
            time.sleep(DELAY_BETWEEN_MODELS)

        for attempt in range(1, RETRIES_PER_MODEL + 1):
            try:
                logger.info("Trying %s (attempt %s)", model, attempt)
                say(f"Reading the lecture with {model}...")
                r = client.models.generate_content(
                    model=model, contents=[part, prompt], config=config)
                data = _parse_json(r.text)
                usage = getattr(r, "usage_metadata", None)
                logger.info("Success with %s | usage: %s", model, usage)
                _cache_put(key, data)
                return data
            except Exception as e:
                last = e
                logger.warning("%s failed: %s", model, str(e)[:300])
                if _is_temporary(e) and attempt < RETRIES_PER_MODEL:
                    say("Server is busy, retrying shortly...")
                    time.sleep(RETRY_BACKOFF * attempt)
                    continue
                break  # permanent error -> next model

    raise RuntimeError(f"All models failed. Last error: {str(last)[:300]}")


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
        "a": ParagraphStyle("a", fontSize=12, textColor=RED, spaceAfter=2,
                            **base),
        "slide_t": ParagraphStyle("st", fontName="Helvetica-Bold",
                                  fontSize=20, leading=26,
                                  textColor=colors.white,
                                  alignment=TA_CENTER),
        "cell_h": ParagraphStyle("ch", fontName="Helvetica-Bold", fontSize=11,
                                 textColor=NAVY, leading=13),
        "cell_t": ParagraphStyle("ct", fontName="Helvetica", fontSize=10.5,
                                 leading=13),
        "kp": ParagraphStyle("kp", fontName="Helvetica", fontSize=10.5,
                             leading=13),
    }


def build_pdf(data: dict, out_path: str):
    S = _styles()
    pw, ph = A4
    lw, lh = landscape(A4)
    m = 1.6 * cm
    title = _clean(data.get("title", "Essay Questions"))
    doc = BaseDocTemplate(
        out_path, pagesize=A4, title=title,
        leftMargin=m, rightMargin=m, topMargin=m, bottomMargin=m)

    def decorate(c, d):
        w, h = c._pagesize
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.grey)
        c.drawString(m, h - 0.9 * cm, title[:90])
        c.drawCentredString(w / 2, 0.8 * cm, f"- {d.page} -")
        c.restoreState()

    doc.addPageTemplates([
        PageTemplate("main", [Frame(m, m, pw - 2 * m, ph - 2 * m, id="f1")],
                     pagesize=A4, onPage=decorate),
        PageTemplate("slide", [Frame(m, m, lw - 2 * m, lh - 2 * m, id="f2")],
                     pagesize=landscape(A4), onPage=decorate),
    ])

    story = [Paragraph(_fmt(title), S["title"])]

    for si, sec in enumerate(data.get("sections", [])):
        letter = chr(65 + si) if si < 26 else str(si + 1)
        story.append(Paragraph(
            f"{letter}- {_fmt(sec.get('heading', ''))}", S["sec"]))
        for n, it in enumerate(sec.get("items", []), start=1):
            story.append(KeepTogether([
                Paragraph(f"{n}- {_fmt(it.get('q', ''))}", S["q"]),
                Paragraph(_fmt(it.get("a", "")), S["a"]),
            ]))

    # ---- mnemonic slide (landscape, last page)
    story += [NextPageTemplate("slide"), PageBreak()]
    banner = Table(
        [[Paragraph("Quick Revision: Mnemonics &amp; Key Points",
                    S["slide_t"])]],
        colWidths=[lw - 2 * m])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [banner, Spacer(1, 6)]

    cards = []
    for mn in data.get("mnemonics", [])[:MAX_MNEMONICS]:
        combined = (
            f"<b>{_fmt(mn.get('topic', ''))}</b><br/>"
            f"<font color='#E00000'><b>{_fmt(mn.get('mnemonic', ''))}"
            f"</b></font><br/>"
            f"{_fmt(mn.get('meaning', ''))}"
        )
        cards.append(Paragraph(combined, S["cell_t"]))

    cols = 3
    rows = [cards[i:i + cols] for i in range(0, len(cards), cols)]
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
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story += [t, Spacer(1, 6)]

    kp = data.get("key_points", [])[:MAX_KEY_POINTS]
    if kp:
        story.append(Paragraph("Key points", S["cell_h"]))
        for k in kp:
            story.append(Paragraph("&bull; " + _fmt(k), S["kp"]))

    doc.build(story)


def process(pdf_path, out_path=None, extra="", status=None):
    if out_path is None:
        base = re.sub(r"\.pdf$", "", pdf_path, flags=re.I)
        out_path = base + "_essay.pdf"
    data = extract(pdf_path, extra, status)
    build_pdf(data, out_path)
    return out_path


# ------------------------------------------------------------- quota
def _daily_limit() -> int:
    try:
        return max(0, int(os.environ.get("DAILY_LIMIT", DEFAULT_DAILY_LIMIT)))
    except ValueError:
        return DEFAULT_DAILY_LIMIT


def _today() -> str:
    """Today's date in Egypt time (falls back to UTC)."""
    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Africa/Cairo"))
    except Exception:
        now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d")


def _usage_path() -> str:
    d = os.environ.get("CACHE_DIR", "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "usage.json")


def _usage_load() -> dict:
    today = _today()
    try:
        with open(_usage_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("date") == today:
            return data
    except Exception:
        pass
    return {"date": today, "users": {}}


def _usage_save(data: dict):
    try:
        with open(_usage_path(), "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception as e:
        logger.warning("Usage write failed: %s", e)


def quota_take(user_id: int):
    """Use one try. Returns (allowed, tries_left_after)."""
    limit = _daily_limit()
    data = _usage_load()
    used = int(data["users"].get(str(user_id), 0))
    if used >= limit:
        return False, 0
    data["users"][str(user_id)] = used + 1
    _usage_save(data)
    return True, limit - used - 1


def quota_refund(user_id: int):
    """Give the try back (used when the job failed)."""
    data = _usage_load()
    used = int(data["users"].get(str(user_id), 0))
    if used > 0:
        data["users"][str(user_id)] = used - 1
        _usage_save(data)


def quota_left(user_id: int) -> int:
    used = int(_usage_load()["users"].get(str(user_id), 0))
    return max(0, _daily_limit() - used)


def _start_optional_health_server():
    port_str = os.environ.get("PORT", "").strip()
    if not port_str:
        return
    port = int(port_str)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"OK")

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info("Health server listening on port %s", port)


def _allowed_users():
    """Return (ids, usernames) from ALLOWED_USERS. Names are lowercase."""
    raw = os.environ.get("ALLOWED_USERS", "")
    ids, names = set(), set()
    for tok in re.split(r"[,\s;]+", raw):
        tok = tok.strip().lstrip("@").replace("https://t.me/", "")
        if not tok:
            continue
        if tok.isdigit():
            ids.add(int(tok))
        else:
            names.add(tok.lower())
    return ids, names


# --------------------------------------------------------------- Telegram
HELP = (
    "Send me a lecture PDF (with your highlights and notes) and I will "
    "send back an English essay-questions PDF with a mnemonics slide.\n\n"
    "Tip: write a caption under the PDF to give extra instructions, e.g.\n"
    "  only microbiology\n"
    "  focus on comparisons\n\n"
    "Commands: /start /help /id /models"
)


def run_bot():
    from telegram import Update
    from telegram.constants import ChatAction
    from telegram.ext import (Application, CommandHandler, ContextTypes,
                              MessageHandler, filters)

    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_TOKEN is missing or empty!")

    allowed_ids, allowed_names = _allowed_users()
    if not (allowed_ids or allowed_names):
        logger.warning("ALLOWED_USERS is empty: EVERYONE (including you) is "
                       "limited to %s tries per day.", _daily_limit())
    _start_optional_health_server()
    job_lock = asyncio.Semaphore(1)  # one lecture at a time

    def is_vip(u: Update) -> bool:
        """True for users listed in ALLOWED_USERS (unlimited use)."""
        user = u.effective_user
        if not user:
            return False
        name = (user.username or "").lower()
        return user.id in allowed_ids or (name and name in allowed_names)

    async def start(u: Update, c: ContextTypes.DEFAULT_TYPE):
        text = HELP
        if not is_vip(u):
            text += (f"\n\nYou have {quota_left(u.effective_user.id)} of "
                     f"{_daily_limit()} tries left today.")
        await u.message.reply_text(text)

    async def my_id(u: Update, c: ContextTypes.DEFAULT_TYPE):
        user = u.effective_user
        uname = f"@{user.username}" if user.username else "(no username)"
        extra = ("\nAccess: unlimited" if is_vip(u) else
                 f"\nTries left today: {quota_left(user.id)}"
                 f" of {_daily_limit()}")
        await u.message.reply_text(
            f"Your username: {uname}\nYour ID: {user.id}{extra}")

    async def models(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not is_vip(u):
            return await u.message.reply_text(
                "This command is only for the bot owner.")
        try:
            client = genai.Client(
                api_key=os.environ.get("GEMINI_API_KEY", "").strip())
            names = await asyncio.to_thread(_model_candidates, client)
            await u.message.reply_text("Models in order:\n" + "\n".join(names))
        except Exception as ex:
            await u.message.reply_text(f"Failed: {str(ex)[:300]}")

    async def on_pdf(u: Update, c: ContextTypes.DEFAULT_TYPE):
        doc = u.message.document
        name = (doc.file_name or "") if doc else ""
        if not doc or not name.lower().endswith(".pdf"):
            return await u.message.reply_text("Please send a PDF file.")
        if (doc.file_size or 0) > MAX_FILE_MB * 1024 * 1024:
            return await u.message.reply_text(
                f"File is larger than {MAX_FILE_MB} MB. Please compress it "
                "or split it into parts.")

        # daily limit for users who are not in ALLOWED_USERS
        uid = u.effective_user.id
        vip = is_vip(u)
        left_note = ""
        if not vip:
            ok, left = quota_take(uid)
            if not ok:
                return await u.message.reply_text(
                    f"You have used your {_daily_limit()} free tries for "
                    "today. They reset at midnight (Cairo time). "
                    "Please try again tomorrow.")
            left_note = f"\n(Tries left today: {left})"

        queued = job_lock.locked()
        msg = await u.message.reply_text(
            ("Another file is being processed, you are in the queue..."
             if queued else "Working on it...") + left_note)
        loop = asyncio.get_running_loop()

        async def _edit(text):
            try:
                await msg.edit_text(text)
            except Exception:
                pass

        def status(text):  # called from the worker thread
            asyncio.run_coroutine_threadsafe(_edit(text), loop)

        src = f"/tmp/{doc.file_unique_id}.pdf"
        out = f"/tmp/{doc.file_unique_id}_essay.pdf"
        extra = u.message.caption or ""
        failed = False
        try:
            async with job_lock:
                await _edit("Downloading the file...")
                tg_file = await doc.get_file()
                await tg_file.download_to_drive(src)
                await u.message.chat.send_action(ChatAction.TYPING)
                await asyncio.to_thread(process, src, out, extra, status)
            out_name = re.sub(r"\.pdf$", "", name, flags=re.I) + "_essay.pdf"
            with open(out, "rb") as f:
                await u.message.reply_document(f, filename=out_name)
            await msg.delete()
        except Exception as ex:
            failed = True
            logger.exception("Error processing PDF")
            note = "" if vip else "\nThis try was not counted."
            await _edit(f"Failed: {str(ex)[:400]}{note}")
        finally:
            if failed and not vip:
                quota_refund(uid)
            for p in (src, out):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    async def on_text(u: Update, c: ContextTypes.DEFAULT_TYPE):
        await u.message.reply_text("Please send a PDF file.\n\n" + HELP)

    async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
        logger.error("Unhandled error: %s", context.error)

    logger.info("Starting Telegram bot polling...")
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", start))
    app.add_handler(CommandHandler("id", my_id))
    app.add_handler(CommandHandler("models", models))
    app.add_handler(MessageHandler(filters.Document.ALL, on_pdf))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and "--bot" not in sys.argv:
        print(process(sys.argv[1]))
    else:
        run_bot()
