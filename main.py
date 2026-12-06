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
import random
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
- For every question set "star" to true ONLY if its content is highlighted by
  the student, noted by the student, or stressed by the doctor; else false.
- For every question set "page" to the PDF page number (1 = first page of
  the file) where the answer is found.
- Use plain ASCII only: write beta, alpha, ->, >=, +/- (no Greek letters or
  special symbols).
- Mnemonics: 4-9 memorable mnemonics/acronyms/rules of thumb that cover the
  lecture's key lists. Each: a short topic, the mnemonic, what it stands for.
- Also give 5-6 "key_points": one-line must-know facts.

Return ONLY JSON:
{"title": str,
 "sections": [{"heading": str, "items": [{"q": str, "a": str,
                                           "star": bool, "page": int}]}],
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
            page = (it or {}).get("page")
            page = int(page) if str(page).isdigit() and 0 < int(page) < 3000 \
                else None
            items.append({"q": q, "a": a,
                          "star": bool((it or {}).get("star")),
                          "page": page})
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
def extract(pdf_path, extra="", status=None, refresh=False) -> dict:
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
    cached = None if refresh else _cache_get(key)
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
STAR = '<font color="#F5A800">[!]</font> '
LEGEND = ("<font color='#F5A800'>[!]</font> = highlighted or stressed by "
          "the doctor &nbsp;&nbsp; [p.N] = page in the lecture file")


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
        "legend": ParagraphStyle("lg", fontName="Helvetica", fontSize=8.5,
                                 textColor=colors.grey, spaceAfter=6),
        "toc": ParagraphStyle("toc", fontName="Helvetica-Bold", fontSize=12,
                              leading=19, leftIndent=10),
    }


def _q_para(n, it, S):
    star = STAR if it.get("star") else ""
    return Paragraph(f"{n}- {star}{_fmt(it.get('q', ''))}", S["q"])


def _a_para(it, S):
    page = it.get("page")
    ref = ""
    if page:
        ref = (' <font name="Helvetica" size="8" color="#888888">'
               f"[p.{int(page)}]</font>")
    return Paragraph(_fmt(it.get("a", "")) + ref, S["a"])


def _slide_flowables(data, S, width, merged):
    mn_list = data.get("mnemonics", [])[:MAX_MNEMONICS]
    kp = data.get("key_points", [])[:MAX_KEY_POINTS]
    if not mn_list and not kp:
        return []
    head = "Quick Revision: Mnemonics &amp; Key Points"
    if merged:
        short = _fmt(str(data.get("title", ""))[:35])
        head = f"Mnemonics &amp; Key Points - {short}"
    banner = Table([[Paragraph(head, S["slide_t"])]], colWidths=[width])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    out = [banner, Spacer(1, 6)]

    cards = []
    for mn in mn_list:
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
        t = Table(rows, colWidths=[width / cols] * cols)
        t.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF8DC")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        out += [t, Spacer(1, 6)]
    if kp:
        out.append(Paragraph("Key points", S["cell_h"]))
        for k in kp:
            out.append(Paragraph("&bull; " + _fmt(k), S["kp"]))
    return out


def build_pdf_multi(datasets, out_path, doc_title=None):
    """One PDF from one or many lectures. Nothing is removed or merged:
    every question of every lecture is printed, in order."""
    S = _styles()
    pw, ph = A4
    lw, lh = landscape(A4)
    m = 1.6 * cm
    merged = len(datasets) > 1
    if doc_title:
        title = _clean(doc_title)
    elif merged:
        title = "All Lectures - Essay Questions"
    else:
        title = _clean(datasets[0].get("title", "Essay Questions"))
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

    marks = any(it.get("star") or it.get("page")
                for d in datasets for sec in d.get("sections", [])
                for it in sec.get("items", []))
    story = []
    if merged:
        story.append(Paragraph(_fmt(title), S["title"]))
        story.append(Paragraph("Contents", S["sec"]))
        for i, d in enumerate(datasets, start=1):
            story.append(Paragraph(f"{i}- {_fmt(d.get('title', ''))}",
                                   S["toc"]))
        if marks:
            story += [Spacer(1, 10), Paragraph(LEGEND, S["legend"])]
        story.append(PageBreak())

    for li, d in enumerate(datasets):
        story.append(Paragraph(_fmt(d.get("title", "Essay Questions")),
                               S["title"]))
        if marks and not merged:
            story.append(Paragraph(LEGEND, S["legend"]))
        for si, sec in enumerate(d.get("sections", [])):
            letter = chr(65 + si) if si < 26 else str(si + 1)
            story.append(Paragraph(
                f"{letter}- {_fmt(sec.get('heading', ''))}", S["sec"]))
            for n, it in enumerate(sec.get("items", []), start=1):
                story.append(KeepTogether(
                    [_q_para(n, it, S), _a_para(it, S)]))
        slide = _slide_flowables(d, S, lw - 2 * m, merged)
        if slide:
            story += [NextPageTemplate("slide"), PageBreak()] + slide
        if li < len(datasets) - 1:
            story += [NextPageTemplate("main"), PageBreak()]

    doc.build(story)


def build_pdf(data: dict, out_path: str):
    build_pdf_multi([data], out_path)


def build_anki_csv(sessions, path):
    """Front, Back, Tags - ready to import into Anki."""
    import csv
    count = 0
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        for lec in sessions:
            d = lec.get("data", {})
            name = d.get("title") or lec.get("name") or "lecture"
            tag = re.sub(r"\W+", "_", str(name)).strip("_")[:40]
            for sec in d.get("sections", []):
                for it in sec.get("items", []):
                    tags = tag + (" important" if it.get("star") else "")
                    w.writerow([it["q"], it["a"], tags])
                    count += 1
    return count


def process_full(pdf_path, out_path=None, extra="", status=None,
                 refresh=False):
    if out_path is None:
        base = re.sub(r"\.pdf$", "", pdf_path, flags=re.I)
        out_path = base + "_essay.pdf"
    data = extract(pdf_path, extra, status, refresh)
    build_pdf(data, out_path)
    return out_path, data


def process(pdf_path, out_path=None, extra="", status=None):
    return process_full(pdf_path, out_path, extra, status)[0]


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


# ------------------------------------------------- collection / stats / acl
MAX_LECTURES = 40


def _store_dir() -> str:
    d = os.environ.get("CACHE_DIR", "cache")
    os.makedirs(d, exist_ok=True)
    return d


def _json_load(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _json_save(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception as e:
        logger.warning("Write failed (%s): %s", path, e)


def _sess_path(uid) -> str:
    return os.path.join(_store_dir(), f"session_{int(uid)}.json")


def sess_load(uid) -> list:
    data = _json_load(_sess_path(uid), [])
    return data if isinstance(data, list) else []


def sess_add(uid, name, data) -> int:
    """Add a lecture to the user's collection. Returns the new size,
    or -1 if the collection is full."""
    items = sess_load(uid)
    for it in items:
        if it.get("name") == name:  # same file sent again -> replace
            it["data"] = data
            _json_save(_sess_path(uid), items)
            return len(items)
    if len(items) >= MAX_LECTURES:
        return -1
    items.append({"name": name, "data": data})
    _json_save(_sess_path(uid), items)
    return len(items)


def sess_remove(uid, index) -> str:
    """Remove lecture number `index` (1-based). Returns its name or ''."""
    items = sess_load(uid)
    if not 1 <= index <= len(items):
        return ""
    name = items.pop(index - 1).get("name", "")
    _json_save(_sess_path(uid), items)
    return name


def sess_clear(uid):
    _json_save(_sess_path(uid), [])


def count_questions(sessions) -> int:
    return sum(len(sec.get("items", []))
               for lec in sessions
               for sec in lec.get("data", {}).get("sections", []))


# ---- quiz helpers
def quiz_pool(sessions, flag="a"):
    """All (lecture, section, item) indexes. flag 's' = starred only."""
    pool = []
    for li, lec in enumerate(sessions):
        for si, sec in enumerate(lec.get("data", {}).get("sections", [])):
            for ii, it in enumerate(sec.get("items", [])):
                if flag == "s" and not it.get("star"):
                    continue
                pool.append((li, si, ii))
    return pool


def quiz_item(sessions, li, si, ii):
    """Return (lecture title, item) or None if the collection changed."""
    try:
        lec = sessions[li]["data"]
        return lec.get("title", ""), lec["sections"][si]["items"][ii]
    except (IndexError, KeyError, TypeError):
        return None


# ---- statistics (owner only)
def stats_record(uid, ok: bool):
    path = os.path.join(_store_dir(), "stats.json")
    st = _json_load(path, {"total_ok": 0, "total_failed": 0, "days": {}})
    day = st["days"].setdefault(_today(), {"ok": 0, "failed": 0, "users": []})
    key = "ok" if ok else "failed"
    day[key] += 1
    st["total_" + key] = st.get("total_" + key, 0) + 1
    if uid not in day["users"]:
        day["users"].append(uid)
    for old in sorted(st["days"])[:-30]:  # keep the last 30 days only
        st["days"].pop(old, None)
    _json_save(path, st)


def stats_text() -> str:
    st = _json_load(os.path.join(_store_dir(), "stats.json"), {})
    today = st.get("days", {}).get(_today(), {"ok": 0, "failed": 0,
                                                "users": []})
    return (f"Today: {today['ok']} done, {today['failed']} failed, "
            f"{len(today['users'])} users\n"
            f"All time: {st.get('total_ok', 0)} done, "
            f"{st.get('total_failed', 0)} failed")


# ---- users added by the owner while the bot is running (/allow)
def _rt_path() -> str:
    return os.path.join(_store_dir(), "allowed.json")


def rt_load():
    d = _json_load(_rt_path(), {})
    return set(d.get("ids", [])), {str(n).lower() for n in d.get("names", [])}


def parse_user_token(tok):
    """'@name' / 'name' -> ('name', 'name'); '12345' -> ('id', 12345)."""
    tok = (tok or "").strip().lstrip("@").replace("https://t.me/", "")
    if not tok:
        return None, None
    return ("id", int(tok)) if tok.isdigit() else ("name", tok.lower())


def rt_change(tok, add: bool) -> str:
    kind, val = parse_user_token(tok)
    if not kind:
        return ""
    ids, names = rt_load()
    target = ids if kind == "id" else names
    (target.add if add else target.discard)(val)
    _json_save(_rt_path(), {"ids": sorted(ids), "names": sorted(names)})
    return str(val)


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
    "Send me lecture PDFs (with your highlights and notes). For each one I "
    "send an English essay-questions PDF with a mnemonics slide, and save "
    "it in your collection.\n\n"
    "Collection:\n"
    "/merge - ONE PDF with all your lectures (nothing removed)\n"
    "/list - show your lectures\n"
    "/remove N - remove lecture number N\n"
    "/clear - empty the collection\n\n"
    "Revision:\n"
    "/quiz - random question, tap to see the answer\n"
    "/quiz_star - only the highlighted / doctor questions\n"
    "/anki - flashcards file for Anki\n\n"
    "Tips: write a caption under the PDF to give instructions, e.g. "
    "'only microbiology'. Start the caption with 'redo' to generate the "
    "lecture again.\n\n"
    "Other: /id /help"
)


def run_bot():
    from telegram import (InlineKeyboardButton, InlineKeyboardMarkup,
                          Update)
    from telegram.constants import ChatAction
    from telegram.ext import (Application, CallbackQueryHandler,
                              CommandHandler, ContextTypes, MessageHandler,
                              filters)

    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_TOKEN is missing or empty!")

    env_ids, env_names = _allowed_users()
    if not (env_ids or env_names):
        logger.warning("ALLOWED_USERS is empty: EVERYONE (including you) is "
                       "limited to %s tries per day.", _daily_limit())
    _start_optional_health_server()
    job_lock = asyncio.Semaphore(1)  # one lecture at a time

    def _match(user, ids, names) -> bool:
        name = (user.username or "").lower()
        return user.id in ids or bool(name and name in names)

    def is_owner(u: Update) -> bool:
        """Listed in the ALLOWED_USERS environment variable."""
        user = u.effective_user
        return bool(user) and _match(user, env_ids, env_names)

    def is_vip(u: Update) -> bool:
        """Owner, or added by the owner with /allow: unlimited use."""
        if is_owner(u):
            return True
        user = u.effective_user
        if not user:
            return False
        rt_ids, rt_names = rt_load()
        return _match(user, rt_ids, rt_names)

    async def owner_only(u: Update) -> bool:
        if is_owner(u):
            return True
        await u.message.reply_text("This command is only for the bot owner.")
        return False

    # ------------------------------------------------------ basic commands
    async def start(u: Update, c: ContextTypes.DEFAULT_TYPE):
        text = HELP
        if not is_vip(u):
            text += (f"\n\nYou have {quota_left(u.effective_user.id)} of "
                     f"{_daily_limit()} tries left today.")
        await u.message.reply_text(text)

    async def my_id(u: Update, c: ContextTypes.DEFAULT_TYPE):
        user = u.effective_user
        uname = f"@{user.username}" if user.username else "(no username)"
        access = ("\nAccess: unlimited" if is_vip(u) else
                  f"\nTries left today: {quota_left(user.id)}"
                  f" of {_daily_limit()}")
        await u.message.reply_text(
            f"Your username: {uname}\nYour ID: {user.id}{access}")

    async def models(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not await owner_only(u):
            return
        try:
            client = genai.Client(
                api_key=os.environ.get("GEMINI_API_KEY", "").strip())
            names = await asyncio.to_thread(_model_candidates, client)
            await u.message.reply_text("Models in order:\n" + "\n".join(names))
        except Exception as ex:
            await u.message.reply_text(f"Failed: {str(ex)[:300]}")

    async def stats(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if await owner_only(u):
            await u.message.reply_text(stats_text())

    async def allow(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not await owner_only(u):
            return
        if not c.args:
            return await u.message.reply_text(
                "Usage: /allow @username  (or a numeric ID)")
        who = rt_change(c.args[0], add=True)
        await u.message.reply_text(
            f"{who} now has unlimited access." if who else "Invalid user.")

    async def disallow(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not await owner_only(u):
            return
        if not c.args:
            return await u.message.reply_text("Usage: /disallow @username")
        who = rt_change(c.args[0], add=False)
        await u.message.reply_text(
            f"{who} was removed from the list." if who else "Invalid user.")

    async def allowed(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not await owner_only(u):
            return
        rt_ids, rt_names = rt_load()
        lines = ["From the environment variable:"]
        lines += [f"  @{n}" for n in sorted(env_names)]
        lines += [f"  {i}" for i in sorted(env_ids)]
        lines.append("Added with /allow:")
        lines += [f"  @{n}" for n in sorted(rt_names)]
        lines += [f"  {i}" for i in sorted(rt_ids)]
        await u.message.reply_text("\n".join(lines))

    # ----------------------------------------------------------- collection
    async def list_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        sessions = sess_load(u.effective_user.id)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        lines = []
        for i, lec in enumerate(sessions, start=1):
            n = count_questions([lec])
            title = lec.get("data", {}).get("title") or lec.get("name")
            lines.append(f"{i}- {title} ({n} questions)")
        lines.append(f"\nTotal: {count_questions(sessions)} questions.")
        lines.append("/merge to get one PDF.")
        await u.message.reply_text("\n".join(lines))

    async def remove(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not c.args or not c.args[0].isdigit():
            return await u.message.reply_text("Usage: /remove 2")
        name = sess_remove(u.effective_user.id, int(c.args[0]))
        await u.message.reply_text(
            f"Removed: {name}" if name else "No lecture with that number.")

    async def clear(u: Update, c: ContextTypes.DEFAULT_TYPE):
        sess_clear(u.effective_user.id)
        await u.message.reply_text("Your collection is now empty.")

    async def merge(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        msg = await u.message.reply_text(
            f"Merging {len(sessions)} lectures...")
        out = f"/tmp/merged_{uid}.pdf"
        try:
            datasets = [lec["data"] for lec in sessions]
            await asyncio.to_thread(build_pdf_multi, datasets, out)
            caption = (f"{len(sessions)} lectures, "
                       f"{count_questions(sessions)} questions")
            with open(out, "rb") as f:
                await u.message.reply_document(
                    f, filename="All_Lectures_Essay.pdf", caption=caption)
            await msg.delete()
        except Exception as ex:
            logger.exception("Merge failed")
            await msg.edit_text(f"Failed: {str(ex)[:300]}")
        finally:
            if os.path.exists(out):
                os.remove(out)

    async def anki(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        path = f"/tmp/anki_{uid}.csv"
        try:
            n = build_anki_csv(sessions, path)
            with open(path, "rb") as f:
                await u.message.reply_document(
                    f, filename="anki_cards.csv",
                    caption=f"{n} cards. In Anki: File > Import, then map "
                            "columns to Front / Back / Tags.")
        finally:
            if os.path.exists(path):
                os.remove(path)

    # ----------------------------------------------------------------- quiz
    def _question_view(sessions, flag):
        pool = quiz_pool(sessions, flag)
        if not pool:
            return None, None
        li, si, ii = random.choice(pool)
        title, it = quiz_item(sessions, li, si, ii)
        mark = "[!] " if it.get("star") else ""
        text = f"{title}\n\nQuestion:\n{mark}{it['q']}"
        kb = InlineKeyboardMarkup([[InlineKeyboardButton(
            "Show answer", callback_data=f"qa|{li}|{si}|{ii}|{flag}")]])
        return text, kb

    async def quiz(u: Update, c: ContextTypes.DEFAULT_TYPE):
        await _send_quiz(u, "a")

    async def quiz_star(u: Update, c: ContextTypes.DEFAULT_TYPE):
        await _send_quiz(u, "s")

    async def _send_quiz(u: Update, flag):
        sessions = sess_load(u.effective_user.id)
        text, kb = _question_view(sessions, flag)
        if not text:
            note = ("No highlighted questions yet." if flag == "s" and
                    sessions else "Your collection is empty. "
                    "Send lecture PDFs first.")
            return await u.message.reply_text(note)
        await u.message.reply_text(text, reply_markup=kb)

    async def on_quiz(u: Update, c: ContextTypes.DEFAULT_TYPE):
        q = u.callback_query
        await q.answer()
        sessions = sess_load(q.from_user.id)
        parts = (q.data or "").split("|")
        try:
            if parts[0] == "qa":
                li, si, ii, flag = int(parts[1]), int(parts[2]), \
                    int(parts[3]), parts[4]
                found = quiz_item(sessions, li, si, ii)
                if not found:
                    return await q.edit_message_text(
                        "Your collection changed. Send /quiz again.")
                title, it = found
                text = (f"{title}\n\nQuestion:\n{it['q']}\n\n"
                        f"Answer:\n{it['a']}")
                if it.get("page"):
                    text += f"\n\n(page {it['page']})"
                kb = InlineKeyboardMarkup([[InlineKeyboardButton(
                    "Next question", callback_data=f"qn|{flag}")]])
                await q.edit_message_text(text, reply_markup=kb)
            else:
                text, kb = _question_view(sessions, parts[1])
                if not text:
                    return await q.edit_message_text(
                        "No questions available. Send /quiz again.")
                await q.edit_message_text(text, reply_markup=kb)
        except Exception:
            logger.exception("Quiz callback failed")

    # ----------------------------------------------------------- main job
    async def on_pdf(u: Update, c: ContextTypes.DEFAULT_TYPE):
        doc = u.message.document
        name = (doc.file_name or "") if doc else ""
        if not doc or not name.lower().endswith(".pdf"):
            return await u.message.reply_text("Please send a PDF file.")
        if (doc.file_size or 0) > MAX_FILE_MB * 1024 * 1024:
            return await u.message.reply_text(
                f"File is larger than {MAX_FILE_MB} MB. Please compress it "
                "or split it into parts.")

        # daily limit for users who are not unlimited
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
        redo = re.match(r"^\s*redo\b[\s:,-]*", extra, flags=re.I)
        if redo:
            extra = extra[redo.end():]
        failed = False
        try:
            async with job_lock:
                await _edit("Downloading the file...")
                tg_file = await doc.get_file()
                await tg_file.download_to_drive(src)
                await u.message.chat.send_action(ChatAction.TYPING)
                _, data = await asyncio.to_thread(
                    process_full, src, out, extra, status, bool(redo))
            base = re.sub(r"\.pdf$", "", name, flags=re.I)
            with open(out, "rb") as f:
                await u.message.reply_document(
                    f, filename=base + "_essay.pdf")
            await msg.delete()
            size = sess_add(uid, base, data)
            stats_record(uid, True)
            if size < 0:
                await u.message.reply_text(
                    f"Your collection is full ({MAX_LECTURES}). "
                    "Use /clear or /remove N to add more.")
            else:
                await u.message.reply_text(
                    f"Saved. Your collection has {size} lecture(s). "
                    "/merge gives you everything in one PDF.")
        except Exception as ex:
            failed = True
            stats_record(uid, False)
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
    for cmd, fn in (("start", start), ("help", start), ("id", my_id),
                    ("models", models), ("stats", stats),
                    ("allow", allow), ("disallow", disallow),
                    ("allowed", allowed), ("list", list_cmd),
                    ("remove", remove), ("clear", clear),
                    ("merge", merge), ("anki", anki), ("quiz", quiz),
                    ("quiz_star", quiz_star)):
        app.add_handler(CommandHandler(cmd, fn))
    app.add_handler(CallbackQueryHandler(on_quiz, pattern=r"^q[an]\|"))
    app.add_handler(MessageHandler(filters.Document.ALL, on_pdf))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and "--bot" not in sys.argv:
        print(process(sys.argv[1]))
    else:
        run_bot()
