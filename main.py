"""
Essay PDF Bot (main.py)
Lecture PDF (with your highlights / notes / doctor's remarks)
  -> English-only "Essay Questions" PDF (black question, red answer)
  -> last page = one mnemonics slide for fast revision.

Env vars - only these are needed:
  GEMINI_API_KEY    (required)
  TELEGRAM_TOKEN    (required)
  ALLOWED_USERS     (recommended) comma separated Telegram usernames or numeric
                    IDs of the owners, with UNLIMITED use, e.g. ahmed_k,@friend
  BACKUP_CHAT_ID    (recommended) id of a PRIVATE Telegram group (the bot must
                    be admin): keeps a pinned backup zip of the bot's data and
                    restores it when the host wipes the files.
  PORT              (only if the host needs a health port)

  VIDEO_TTS         gemini (default) | edge = FREE Microsoft Edge voices for
                    /video (pip install edge-tts): no Gemini speech requests at
                    all, Gemini speech is only the fallback. EDGE_VOICE
                    (ar-EG-SalmaNeural / ar-EG-ShakirNeural), EDGE_RATE (+0%).

  /video (both optional, each one a PRIVATE group where the bot is admin,
  and each used ONLY for /video):
  VIDEO_CHAT_ID     parks every finished STAGE while a video is being made
                    (each voice, each picture and each rendered scene, one by
                    one, the moment it is ready): the server keeps almost
                    nothing, and after a restart or a drop the video continues
                    from the last stage that finished. Missing = no resume.
  VIDEO_STORAGE_ID  the STORAGE of finished videos: every video that is made
                    is sent here once, and the same lecture is later sent
                    again from here at once (no new generation, no try used)
                    until the student asks /redo. Missing = nothing is kept.

  BIG COLLECTIONS (100-300 lectures): /merge, /merge all, /comparebytables,
  /cheatsheet, /glossary and /get <subject> run in STAGES. A part that is
  ready is sent at once; when the answer must be ONE file the finished stages
  are parked in a group and joined from there at the end.
  BULK_STORAGE_ID   (optional) PRIVATE group where the bot is admin: parks the
                    finished stages (falls back to VIDEO_CHAT_ID, then to the
                    disk of the host). /stopbulk stops a running request.
  needs: pip install pypdf (to join parts into one PDF; without it the
  parts are sent as separate files). Optional: BULK_CHUNK_LECTURES (30),
  BULK_AI_CHARS (45000), BULK_MAX_FILE_MB (40), BULK_SEND_GAP (1.5 s),
  BULK_TABLE_VOL (3), BULK_GET_DIRECT (10), BULK_KEEP_HOURS (6).

Everything else has a good default and can be left unset. Advanced, all
optional: MAX_LECTURES (300 saved lectures per user), LITE_DAILY_LIMIT (3), REGISTERED_DAILY_LIMIT, AI_DAILY_LIMIT,
GEMINI_MODELS, TTS_MODELS, TTS_VOICE (Kore), CACHE_DIR (cache), JOB_CONCURRENCY
(3), GEMINI_TIMEOUT (180), GEMINI_THINKING (low), NOTEBOOK_PDF (1),
EXPLAIN_LANG (ar), LISTEN_LANG (ar), LISTEN_MINUTES (5).

/video engine is INSIDE this file (bottom), nothing else to upload; it
needs the Pillow package (pip install pillow). It works from a lecture PDF
sent right after the command (or with the caption "video"/"فيديو"), or from
your saved lectures (/video 3, /video Pathology). /redo (or "redo" at the end
of the command) makes a NEW video instead of the stored one. Videos are built
one at a time (the heaviest job); its pictures cache lives in /tmp.
(Extra /video settings are at the top of the embedded engine, all optional.)
Drawn scenes now also have 3D solids, medical icons, charts, ECG waves,
particles and animated backdrops (VIDEO_3D=0 turns the 3D solids off).
Study aids: each part has 1-2 QUIZ scenes (a spoken question, a 4-second
think pause with a countdown, then the answer) and ends with a voiced RECAP.
Every video caption carries a tappable
chapter index (0:00 Title, a star marks what the doctor stressed), and
/video checks the free disk first (VIDEO_MIN_FREE_MB, default 70).
/video is now LANDSCAPE 16:9 like a YouTube video (VIDEO_ORIENT=landscape,
the default). A SMALL host (256 MB RAM / quarter CPU) uses a light profile
by default (960x540). A strong host can set VIDEO_PROFILE=high (1280x720).
VIDEO_ORIENT=portrait brings the old vertical video (540x960 / 720x1280).

Run:  python main.py              -> Telegram bot
      (owner alerts: STUCK_ALERT_MINUTES=10 is the 'stuck job' limit)
      python main.py lecture.pdf  -> lecture_essay.pdf
"""
import asyncio
import hashlib
import io
import json
import logging
import os
import random
import re
import secrets
import shutil
import sys
import threading
import time
import unicodedata
import zipfile
import functools
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from xml.sax.saxutils import escape

from google import genai
from google.genai import types
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus.flowables import Flowable
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether,
                                NextPageTemplate, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

LV = None        # the /video engine, loaded from the copy embedded at the
                 # bottom of this file (needs Pillow: pip install pillow)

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

def _env_int(name, default):
    try:
        return max(1, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


# Failover is IMMEDIATE. Calls can never overlap anyway (the next model is
# only started after the previous one failed), so a fixed wait between
# models adds latency and saves nothing. The tiny pause is used ONLY after
# an overload error (429/503), to avoid hammering Google.
DELAY_BETWEEN_MODELS = 0.5
# Same-model retries are only for 500/502/504-style glitches. Overload
# (429/503), timeouts and bad answers go straight to the next model.
RETRIES_PER_MODEL = 2
RETRY_BACKOFF = 2  # seconds, multiplied by the attempt number
# If EVERY model is overloaded, wait and run the whole list again.
ROUNDS = 3         # how many full passes over the model list
ROUND_WAIT = 20    # seconds, multiplied by the round number (20s, 40s)
COOLDOWN_SECONDS = 60   # a model that just said 503 is skipped for this long
COOLDOWN_MAX = 300      # upper limit when Google tells us how long to wait
GEMINI_TIMEOUT = _env_int("GEMINI_TIMEOUT", 180)   # one call, in seconds
LITE_TIMEOUT = 60
THINKING = os.environ.get("GEMINI_THINKING", "low").strip().lower()
JOB_CONCURRENCY = _env_int("JOB_CONCURRENCY", 3)
PDF_BUILD_CONCURRENCY = _env_int("PDF_BUILD_CONCURRENCY", 1)

DEFAULT_LITE_LIMIT = 3    # PDF tries per day for lite (unregistered) users
DEFAULT_AI_LIMIT = 5      # exam / ask tries per day for those users
MAX_FILE_MB = 20          # Telegram bots cannot download more than this
MAX_OUTPUT_TOKENS = 20000
MAX_MNEMONICS = 9
MAX_KEY_POINTS = 6
MAX_FOCUS_POINTS = 60     # "what the doctor stressed" list (recordings)
# Recording PDFs: False = transcript first, then the doctor's focus points
# and the essay questions under them. True = transcript at the very end.
TRANSCRIPT_AT_END = False
MAX_EXTRA_CHARS = 300     # length of the caption instructions

# Lite mode: users who are not in ALLOWED_USERS and not added with /allow.
# They only get "send a PDF -> short Q&A PDF", nothing else.
LITE_MAX_MB = 5           # biggest PDF a lite user can send
LITE_MAX_TOKENS = 3500    # short answers = very few tokens
LITE_HINT = "Send a file to convert it into questions."

# Bottom keyboard for registered users (owner + /allow list). Each row is a
# list of (button label, command name). Edit labels/rows freely: the label is
# exactly what the button sends, the command name must exist in `commands`.
KEYBOARD_ROWS = (
    (("\U0001F4DA المحاضرات", "list"), ("\U0001F4C4 ملخص PDF", "merge")),
    (("\U0001F5C2 Anki", "anki"), ("\U0001F9E0 اختبار", "quiz")),
    (("\U0001F4DD امتحان", "exam"), ("\u2B50 امتحان المهم", "exam_star")),
    (("\u26A0\uFE0F نقاط الضعف", "weak"), ("\U0001F4CA التقدم", "progress")),
    (("\U0001F19A مقارنات", "compare"),
     ("\U0001F4CB جداول", "comparebytables")),
    (("\u23F1 آخر ساعة", "last_hour"), ("\U0001F4C5 النهاردة", "today")),
    (("\U0001F3AF MCQ", "mcq"), ("\U0001F3A7 استماع", "listen")),
    (("\u2699\uFE0F الإعدادات", "settings"), ("\u2795 المزيد", "more")),
)
OWNER_ROWS = (
    (("\u2139\uFE0F الحالة", "status"),
     ("\U0001F50B التوكنز", "tokens")),
)
# Second page of the bottom keyboard: shown when the user taps "المزيد".
# The last row brings the main page back. Same rules as above: the label is
# what the button sends, the command name must exist in `commands`.
MORE_ROWS = (
    (("\u21A9\uFE0F تراجع", "undo"), ("\U0001F4D1 ترتيب المحاضرات", "order")),
    (("\u2B50 أسئلة المهم", "quiz_star"), ("\u23ED تخطي سؤال", "skip")),
    (("\u23F9 إيقاف الامتحان", "exam_stop"), ("\u2705 صحّح", "grade")),
    (("\U0001F514 تذكير المراجعة", "review"),
     ("\u274C إلغاء الخطة", "plan_off")),
    (("\U0001F4C6 خطة مذاكرة", "plan"), ("\U0001F50D بحث", "search")),
    (("\U0001F4AC اسأل", "ask"), ("\U0001F4DD سؤال جالي", "missed")),
    (("\u270F\uFE0F تسمية محاضرة", "rename"),
     ("\U0001F5D1 حذف محاضرة", "remove")),
    (("\U0001F3F7 المادة", "subject"), ("\U0001F4E5 جلب محاضرة", "get")),
    (("\U0001F517 مشاركة", "share"), ("\U0001F91D انضمام", "join")),
    (("\U0001F4BE نسخة احتياطية", "backup"),
     ("\u267B\uFE0F استرجاع", "restore")),
    (("\U0001F9F9 مسح الكل", "clear"), ("\U0001F194 رقمي", "id")),
    (("\U0001F9F9 تنضيف المكرر", "dedupe"),
     ("\U0001F4D3 نوتبوك", "notebook")),
    (("\U0001F4DD ورقة المراجعة", "cheatsheet"),
     ("\U0001F4D6 قاموس المصطلحات", "glossary")),
    (("\u2696\uFE0F قارن موضوعين", "vs"), ("\u2753 مساعدة", "help")),
    (("\U0001F399 سلايدات + تسجيل", "slides"),
     ("\U0001F3AC فيديو شرح", "video")),
)
# Owner-only commands that had no button (shown on the same page, only to
# the owner), then the button that goes back.
OWNER_MORE_ROWS = (
    (("\U0001F916 الموديلات", "models"), ("\U0001F4C8 إحصائيات", "stats")),
    (("\u2705 سماح", "allow"), ("\u26D4 منع", "disallow")),
    (("\U0001F465 المسموحين", "allowed"),
     ("\U0001F4E6 نسخة للجروب", "backup_all")),
)
BACK_ROW = ((("\u2B05\uFE0F رجوع", "back"),),)
# Buttons whose command needs text after it: the button only shows how to
# type it (running it with nothing would do nothing useful, or - for
# /clear - delete everything without asking).
ARG_HINTS = {
    "cheatsheet": "اكتب: /cheatsheet اسم المادة\nمثال: /cheatsheet Pathology\n"
                  "(من غير اسم = ورقة لكل مادة)",
    "glossary": "اكتب: /glossary اسم المادة\nمثال: /glossary Microbiology\n"
                "(من غير اسم = قاموس لكل مادة)",
    "vs": "اكتب: /vs موضوع | موضوع\nمثال: /vs apoptosis | necrosis\n"
          "أو: /vs salmonella vs shigella   (من 2 لـ 4 مواضيع)",
    "listen": "اكتب: /listen اسم المادة\nمثال: /listen Pathology\n"
              "أو محاضرة واحدة: /listen 3   (وعدد الدقايق: /listen 3 8)\n"
              "اختبار المفتاح: /listen check",
    "search": "اكتب: /search كلمة\nمثال: /search insulin",
    "ask": "اكتب: /ask سؤالك\nمثال: /ask what is the cause of edema",
    "missed": "اكتب: /missed نص السؤال اللي جالك في الامتحان",
    "rename": "اكتب: /rename رقم العنوان الجديد\nمثال: /rename 3 Cell injury",
    "remove": "اكتب: /remove رقم   (أو كذا رقم: /remove 2 5)\n"
              "الأرقام من /list",
    "subject": "اكتب: /subject أرقام المادة\nمثال: /subject 1 2 Pathology",
    "get": "اكتب: /get رقم   أو   /get اسم المادة\nمثال: /get Pathology",
    "join": "اكتب: /join الكود\n(الكود من /share عند صاحبك)",
    "plan": "اكتب: /plan تاريخ الامتحان\nمثال: /plan 20/12",
    "allow": "اكتب: /allow @username   (أو رقم ID)",
    "disallow": "اكتب: /disallow @username",
    "clear": "مسح كل المحاضرات بيتم بالأمر ده بس: /clear\n"
             "ولو ندمت: /undo بترجّعها.",
}
LITE_PROMPT = """Read the attached lecture PDF and write a SHORT Q&A revision
sheet for it.

Rules:
- English only. Use ONLY information in the lecture. Plain ASCII only.
- 8 to 12 questions in total (never fewer than 8, never more than 12),
  covering the main headings of the lecture.
- Each question is one line. Each answer is 1 or 2 short lines.
- Group the questions under 2 to 5 plain section headings.

Return ONLY JSON:
{"title": str,
 "sections": [{"heading": str, "items": [{"q": str, "a": str}]}]}"""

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
- FIRST scan every page for questions that are ALREADY written in the
  lecture: essay questions, "Discuss ...", "Write short notes", case or
  sample/past exam questions, and questions the doctor or the student wrote
  in the margins or on slides. EVERY one of them MUST appear as an item
  (keep their wording, shorten only if very long) with star=true and a
  complete model answer built from the lecture (up to 8 lines for these).
  Put each one in the section that matches where it appears in the lecture.
- COVERAGE: after the priority questions, make sure EVERY heading,
  subheading, table, classification, list, definition, mechanism and
  comparison in the lecture is covered by at least one question, even where
  nothing is highlighted. Exams often ask about unmarked parts too. These
  extra questions get star=false.
- ESSAY: for every MAIN heading of the lecture add one broad essay
  question ("Discuss ...", "Write an essay on ...") whose answer pulls
  the whole topic together in up to 8 lines. star=true only if that topic
  is highlighted or stressed.
- Question style: "What's ...?", "Compare between ...", "Enumerate ...",
  "Explain ...", "Write short notes on ...". Keep each question one line.
- Answers: telegraphic, 1-4 lines, use " & " or " - " between points,
  bold nothing, no bullets. Comparisons: one line per side, e.g. "Emetic: ...".
- Group questions under section headings that follow the lecture order.
  Headings are plain text (no letters or numbers in front).
- Do not repeat the same question twice (a different angle on the same
  fact is NOT a repeat, see VARIANTS).
- VARIANTS: for every item with star=true give "alts": 2-3 OTHER ways an
  examiner could ask for the SAME content (change the verb or angle:
  Discuss, Compare, Explain why, Classify, case scenario, Write short
  notes on ...). One short line each, no answers. For star=false items
  use an empty list.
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
                                           "star": bool, "page": int,
                                           "alts": [str]}]}],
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
    if _MODELS_CACHE["v"] and time.time() - _MODELS_CACHE["t"] < 3600:
        return list(_MODELS_CACHE["v"])
    try:
        result = _call_with_deadline(lambda: _list_models(client), 20)
    except Exception as e:
        logger.warning("Model listing timed out/failed: %s", e)
        result = list(PREFERRED_MODELS)
    _MODELS_CACHE.update(t=time.time(), v=result)
    return list(result)


_MODELS_CACHE = {"t": 0.0, "v": None}
_DEAD_MODELS = {}  # models that answered 404: skipped for 6 hours


def _list_models(client) -> list:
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


def _classify(err: Exception) -> str:
    """overload (429/503) | slow (timeout) | glitch (500/502/504, network)
    | dead (404) | other (bad answer, 400, ...)."""
    if isinstance(err, (ValueError, KeyError, TypeError, AttributeError)):
        return "other"          # our own parsing, not an API error
    s = str(err).lower()
    if "not_found" in s or "no longer available" in s or " 404" in s \
            or s.startswith("404"):
        return "dead"
    if any(k in s for k in ("429", "503", "resource_exhausted",
                            "unavailable", "overloaded")):
        return "overload"
    if any(k in s for k in ("timed out", "timeout", "deadline")):
        return "slow"
    if any(k in s for k in ("500", "502", "504", "internal", "connection",
                            "reset by peer", "remote")):
        return "glitch"
    return "other"


def _cooldown_for(err: Exception) -> float:
    """How long to skip a model after 429/503. Uses Google's own hint
    ('retryDelay: 34s') when present; a per-DAY quota skips it for longer."""
    s = str(err)
    if "PerDay" in s:
        return 1800
    m = re.search(r"retry[^0-9]{0,20}(\d+(?:\.\d+)?)\s*s", s, re.I)
    if m:
        return min(max(float(m.group(1)) + 1, 5), COOLDOWN_MAX)
    return COOLDOWN_SECONDS


def _clean_transcript(raw) -> list:
    """[{"heading","time","text"}] - empty sections are dropped."""
    out = []
    for sec in raw or []:
        if not isinstance(sec, dict):
            continue
        text = str(sec.get("text", "")).strip()
        if not text:
            continue
        out.append({"heading": str(sec.get("heading", "")).strip()[:120],
                    "time": str(sec.get("time", "")).strip()[:20],
                    "text": text})
    return out


def _clean_emphasized(raw) -> list:
    """[{"point","why"}] - what the doctor stressed in a recording."""
    out = []
    for e in raw or []:
        if isinstance(e, str):
            e = {"point": e}
        if not isinstance(e, dict):
            continue
        point = str(e.get("point", "")).strip()
        if point:
            out.append({"point": point,
                        "why": str(e.get("why", "")).strip()[:120]})
    return out[:MAX_FOCUS_POINTS]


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
            star = bool((it or {}).get("star"))
            alts = [str(x).strip() for x in
                    ((it or {}).get("alts") or []) if str(x).strip()]
            items.append({"q": q, "a": a, "star": star, "page": page,
                          "alts": alts[:3] if star else []})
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
    out = {
        "title": str(data.get("title") or "Essay Questions"),
        "sections": sections,
        "mnemonics": mnem[:MAX_MNEMONICS],
        "key_points": kp[:MAX_KEY_POINTS],
    }
    # recordings only: kept so /share, /restore and /get do not lose them
    tr = _clean_transcript(data.get("transcript"))
    if tr:
        out["transcript"] = tr
    em = _clean_emphasized(data.get("emphasized"))
    if em:
        out["emphasized"] = em
    return out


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


_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def _path_lock(path):
    with _LOCKS_GUARD:
        lk = _LOCKS.get(path)
        if lk is None:
            lk = _LOCKS[path] = threading.RLock()
        return lk


@contextmanager
def _locked(*paths):
    """Hold the lock of every file in `paths` (always in the same order, so
    two threads can never deadlock). Re-entrant."""
    locks = [_path_lock(p) for p in sorted(set(paths))]
    for lk in locks:
        lk.acquire()
    try:
        yield
    finally:
        for lk in reversed(locks):
            lk.release()


def _guarded(paths_fn):
    """Decorator: make a read-modify-write function safe against other
    threads. `paths_fn(*args)` returns the file path (or a tuple of paths)
    the function reads and writes."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            p = paths_fn(*a, **k)
            with _locked(*(p if isinstance(p, (tuple, list)) else (p,))):
                return fn(*a, **k)
        return wrapper
    return deco


def _atomic_dump(path: str, data):
    """Write JSON safely: a crash in the middle never leaves a half file.
    The temp name is unique per thread, so two writers never clobber each
    other's temp file. Compact separators = smaller, faster files."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


_CACHE_NAME = re.compile(r"^[0-9a-f]{40}v?\.json$")
_PRUNED = [False]


def _prune_cache_once():
    """The cache only grows: once per run, delete answer files (40-hex
    names, never the user / session files) not used for CACHE_PRUNE_DAYS
    (default 60, 0 = never). A cache hit refreshes the file's date."""
    if _PRUNED[0]:
        return
    _PRUNED[0] = True
    try:
        days = int(os.environ.get("CACHE_PRUNE_DAYS", "60") or 60)
    except ValueError:
        days = 60
    if days <= 0:
        return
    try:
        d = os.environ.get("CACHE_DIR", "cache")
        cutoff = time.time() - days * 86400
        gone = 0
        for name in os.listdir(d):
            if _CACHE_NAME.match(name):
                p = os.path.join(d, name)
                if os.path.getmtime(p) < cutoff:
                    os.remove(p)
                    gone += 1
        if gone:
            logger.info("Cache: removed %s old answer files", gone)
    except Exception as e:
        logger.warning("Cache prune failed: %s", e)


def _cache_get(key: str):
    p = _cache_path(key)
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    try:
        os.utime(p, None)              # used = fresh (see _prune_cache_once)
    except OSError:
        pass
    return data


def _cache_put(key: str, data: dict):
    _prune_cache_once()
    try:
        _atomic_dump(_cache_path(key), data)
    except Exception as e:
        logger.warning("Cache write failed: %s", e)


# ----------------------------------------------------------------- Gemini
_CLIENTS = {}


def _get_client(timeout=None, api_version=None):
    """One shared client per (key, timeout, api_version): connections are
    re-used (no new TLS handshake per call) and every call has a hard
    timeout, so a hung request can never block a job slot forever.
    api_version="v1beta" is needed for speech (TTS): the stable "v1" API
    rejects generation_config.speechConfig with 400 INVALID_ARGUMENT."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    timeout = int(timeout or GEMINI_TIMEOUT)
    key = (api_key, timeout, api_version)
    client = _CLIENTS.get(key)
    if client is None:
        try:
            opts = dict(timeout=timeout * 1000)
            if api_version:
                opts["api_version"] = api_version
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(**opts))
        except Exception:      # old SDK without HttpOptions(timeout=)
            client = genai.Client(api_key=api_key)
        _CLIENTS[key] = client
    return client


_COOLDOWN = {}  # model -> time until which it is skipped (just said 503/429)
_NO_THINK = set()  # models that rejected the thinking setting


def _with_thinking(config, model):
    """Copy of `config` with a low thinking level. Thinking tokens are paid
    for, slow the answer down, and count against max_output_tokens (a long
    'thought' can cut the JSON answer in half). If the SDK or the model does
    not accept the setting we silently go back to the default."""
    if THINKING in ("", "default") or model in _NO_THINK:
        return config
    if getattr(config, "thinking_config", None):
        return config           # the caller already chose
    try:
        return config.model_copy(update={
            "thinking_config": types.ThinkingConfig(thinking_level=THINKING)})
    except Exception:
        return config


HARD_EXTRA = 20          # seconds added on top of the SDK timeout
JOB_TIMEOUT = _env_int("JOB_TIMEOUT", 900)   # whole PDF job, in seconds


def _call_with_deadline(fn, seconds):
    """Run fn() in a daemon thread and give up after `seconds` of REAL time.
    The SDK/httpx timeout is per network phase (connect/write/read), so a
    slow upload that keeps trickling can block forever. This cannot."""
    box = {}

    def runner():
        try:
            box["v"] = fn()
        except BaseException as e:          # noqa
            box["e"] = e

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"Gemini call timed out after {int(seconds)}s")
    if "e" in box:
        raise box["e"]
    return box["v"]


def _run_models(client, contents, config, parse, say=None, lite=False,
                think=False, timeout=None):
    """Try the models one after the other until one gives an answer that
    `parse` accepts. Returns parse(text).

    Failover is immediate (see DELAY_BETWEEN_MODELS). Only when EVERY model
    is overloaded do we wait and run the whole list again."""
    last_tell = [0.0]

    def tell(text, force=False):
        now = time.time()
        if say and (force or now - last_tell[0] >= 3):   # no edit spam
            last_tell[0] = now
            try:
                say(text)
            except Exception:
                pass

    candidates = _model_candidates(client)
    last = None

    for rnd in range(1, ROUNDS + 1):
        now = time.time()
        models = [m for m in candidates if _DEAD_MODELS.get(m, 0) < now] \
            or list(candidates)
        # skip models that were overloaded a moment ago (if others exist)
        models = [m for m in models if _COOLDOWN.get(m, 0) < now] or models
        if lite:   # cheapest models first, the others stay as a fallback
            models = sorted(models, key=lambda m: "lite" not in m)
        logger.info("Round %s | models to try: %s", rnd, models)
        overloaded = False

        for model in models:
            attempt = 0
            while attempt < RETRIES_PER_MODEL:
                attempt += 1
                cfg = _with_thinking(config, model) if think else config
                try:
                    logger.info("Trying %s (attempt %s)", model, attempt)
                    tell(f"Working with {model}...")
                    _deadline = (timeout or (
                        LITE_TIMEOUT if lite else GEMINI_TIMEOUT)) \
                        + HARD_EXTRA
                    r = _call_with_deadline(
                        lambda: client.models.generate_content(
                            model=model, contents=contents, config=cfg),
                        _deadline)
                    result = parse(r.text)
                    usage = getattr(r, "usage_metadata", None)
                    logger.info("Success with %s | usage: %s", model, usage)
                    try:
                        tokens_add(_usage_total(usage))
                    except Exception:
                        logger.warning("Token count failed", exc_info=True)
                    return result
                except Exception as e:
                    last = e
                    low = str(e).lower()
                    logger.warning("%s failed: %s", model, str(e)[:300])
                    if (think and model not in _NO_THINK and "thinking" in low
                            and not isinstance(e, ValueError)):
                        _NO_THINK.add(model)     # same model, no thinking
                        attempt -= 1
                        continue
                    kind = _classify(e)
                    if kind == "dead":
                        _DEAD_MODELS[model] = time.time() + 6 * 3600
                    elif kind == "overload":
                        overloaded = True
                        _COOLDOWN[model] = time.time() + _cooldown_for(e)
                        time.sleep(DELAY_BETWEEN_MODELS
                                   + random.uniform(0, 0.5))
                    elif kind == "slow":
                        overloaded = True
                        _COOLDOWN[model] = time.time() + 30
                    elif kind == "glitch":
                        overloaded = True
                        if attempt < RETRIES_PER_MODEL:
                            tell("Server hiccup, retrying...")
                            time.sleep(RETRY_BACKOFF * attempt
                                       + random.uniform(0, 1))
                            continue
                        _COOLDOWN[model] = time.time() + 30
                    break  # next model, no waiting

        if not overloaded or rnd == ROUNDS:
            break
        wait = ROUND_WAIT * rnd
        tell(f"Google servers are overloaded. Waiting {wait}s then trying "
             f"again (round {rnd + 1}/{ROUNDS})...", force=True)
        time.sleep(wait)

    raise RuntimeError(f"All models failed. Last error: {str(last)[:300]}")


# Two requests for the SAME file at the same moment must cost ONE Gemini call:
# the second one waits and then finds the answer in the cache.
_FLIGHTS = {}
_FLIGHTS_GUARD = threading.Lock()


@contextmanager
def _single_flight(key):
    with _FLIGHTS_GUARD:
        ent = _FLIGHTS.get(key)
        if ent is None:
            ent = _FLIGHTS[key] = [threading.Lock(), 0]
        ent[1] += 1
    try:
        with ent[0]:
            yield
    finally:
        with _FLIGHTS_GUARD:
            ent[1] -= 1
            if ent[1] == 0:
                _FLIGHTS.pop(key, None)


def _extract_key(raw: bytes, extra: str) -> str:
    return hashlib.sha256(
        raw + extra.encode() + PROMPT.encode()).hexdigest()[:40]


def _lite_key(raw: bytes) -> str:
    return hashlib.sha256(raw + LITE_PROMPT.encode()).hexdigest()[:40]


def cache_has(pdf_path, extra="", lite=False) -> bool:
    """True if this file is already answered in the cache (no Gemini call,
    so the job does not need to wait for a free slot)."""
    try:
        with open(pdf_path, "rb") as f:
            raw = f.read()
        key = _lite_key(raw) if lite else _extract_key(
            raw, (extra or "").strip()[:MAX_EXTRA_CHARS])
        return _cache_get(key) is not None
    except Exception:
        return False


def extract(pdf_path, extra="", status=None, refresh=False) -> dict:
    """Return the questions JSON. `status(text)` reports progress."""
    def say(text):
        if status:
            try:
                status(text)
            except Exception:
                pass

    with open(pdf_path, "rb") as f:
        raw = f.read()
    extra = (extra or "").strip()[:MAX_EXTRA_CHARS]

    key = _extract_key(raw, extra)
    cached = None if refresh else _cache_get(key)
    if cached:
        logger.info("Cache hit - no tokens used")
        say("Found this file in cache, building the PDF...")
        return cached

    with _single_flight(key):
        cached = None if refresh else _cache_get(key)   # a twin just finished
        if cached:
            logger.info("Cache hit (twin request) - no tokens used")
            return cached

        prompt = PROMPT
        if extra:
            prompt += ("\n\nExtra instructions from the student (follow "
                       "them, but keep all rules above):\n" + extra)

        client = _get_client()
        part = types.Part.from_bytes(data=raw, mime_type="application/pdf")
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=MAX_OUTPUT_TOKENS)
        data = _run_models(client, [part, prompt], config, _parse_json, say,
                           think=True)
        _cache_put(key, data)
        say("Gemini answered, building the PDF...")
        return data


def extract_lite(pdf_path, status=None) -> dict:
    """Very small and cheap version of extract() for lite users."""
    with open(pdf_path, "rb") as f:
        raw = f.read()
    key = _lite_key(raw)
    cached = _cache_get(key)
    if cached:
        return cached
    with _single_flight(key):
        cached = _cache_get(key)
        if cached:
            return cached
        client = _get_client(LITE_TIMEOUT)
        part = types.Part.from_bytes(data=raw, mime_type="application/pdf")
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=LITE_MAX_TOKENS)
        data = _run_models(client, [part, LITE_PROMPT], config, _parse_json,
                           status, lite=True, think=True)
        _cache_put(key, data)
        return data


def process_lite(pdf_path, out_path, status=None):
    data = extract_lite(pdf_path, status)
    build_pdf(data, out_path)
    return out_path, data


# -------------------------------------------------------------------- PDF
STAR = '<font color="#F5A800">[!]</font> '
LEGEND = ("<font color='#F5A800'>[!]</font> = highlighted or stressed by "
          "the doctor &nbsp;&nbsp; [p.N] = page in the lecture file")


def _styles():
    base = dict(fontName="Helvetica-Bold", leading=17)
    styles = {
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
        "part": ParagraphStyle("pt", fontName="Helvetica-Bold", fontSize=18,
                               leading=22, textColor=NAVY, spaceBefore=14,
                               spaceAfter=6),
        "fp": ParagraphStyle("fp", fontName="Helvetica", fontSize=11.5,
                             leading=15, leftIndent=22, firstLineIndent=-22,
                             spaceAfter=5),
        "trh": ParagraphStyle("trh", fontName="Helvetica-Bold", fontSize=12.5,
                              leading=16, textColor=NAVY, spaceBefore=10,
                              spaceAfter=3),
        "tr": ParagraphStyle("tr", fontName="Helvetica", fontSize=10.5,
                             leading=14.5, spaceAfter=5),
    }
    fonts = arabic_fonts()
    if fonts:
        reg, bold = fonts
        rtl = dict(alignment=TA_RIGHT)
        styles.update({
            "tr_ar": ParagraphStyle("tra", fontName=reg, fontSize=12,
                                    leading=21, spaceAfter=6, **rtl),
            "trh_ar": ParagraphStyle("trha", fontName=bold, fontSize=13,
                                     leading=20, textColor=NAVY,
                                     spaceBefore=10, spaceAfter=3, **rtl),
            "fp_ar": ParagraphStyle("fpa", fontName=reg, fontSize=12,
                                    leading=20, spaceAfter=6, **rtl),
        })
    return styles


def _q_para(n, it, S):
    star = STAR if it.get("star") else ""
    return Paragraph(f"{n}- {star}{_fmt(it.get('q', ''))}", S["q"])


def _a_para(it, S, extra=""):
    page = it.get("page")
    ref = ""
    if page:
        ref = (' <font name="Helvetica" size="8" color="#888888">'
               f"[p.{int(page)}]</font>")
    alts = it.get("alts") or []
    more = ""
    if alts:
        more = ('<br/><font name="Helvetica" size="8.5" '
                'color="#666666">Also asked as: '
                + " | ".join(_fmt(a) for a in alts) + "</font>")
    return Paragraph(_fmt(it.get("a", "")) + ref + more + extra, S["a"])


# ------------------------------------------------------------ Arabic text
# ReportLab cannot join Arabic letters or put right-to-left text in order, so
# both are done here (no extra package needed). The only thing needed is a
# TTF font that contains Arabic: put DejaVuSans.ttf (+ DejaVuSans-Bold.ttf)
# in a "fonts" folder next to this file, or set ARABIC_FONT=/path/font.ttf
# (and ARABIC_FONT_BOLD). Without a font the bot keeps using English.
_ARABIC_FONT = {"done": False, "v": None}
_FONT_NAMES = (("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
               ("NotoNaskhArabic-Regular.ttf", "NotoNaskhArabic-Bold.ttf"),
               ("NotoSansArabic-Regular.ttf", "NotoSansArabic-Bold.ttf"),
               ("Amiri-Regular.ttf", "Amiri-Bold.ttf"),
               ("arial.ttf", "arialbd.ttf"), ("tahoma.ttf", "tahomabd.ttf"))
_FONT_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu",
              "/usr/share/fonts/TTF", "/usr/share/fonts/truetype/noto",
              "/usr/share/fonts/truetype/freefont",
              "/Library/Fonts", "/System/Library/Fonts/Supplemental",
              "C:/Windows/Fonts")


def _font_has_arabic(path) -> bool:
    from reportlab.pdfbase.ttfonts import TTFont
    glyphs = TTFont("probe", path).face.charToGlyph
    return all(c in glyphs for c in (0x0627, 0xFE8D, 0xFEDF, 0xFEFB))


def arabic_fonts():
    """(regular, bold) ReportLab font names, or None if no Arabic font."""
    if _ARABIC_FONT["done"]:
        return _ARABIC_FONT["v"]
    _ARABIC_FONT["done"] = True
    here = os.path.dirname(os.path.abspath(__file__))
    dirs = [os.environ.get("FONT_DIR", "").strip(),
            os.path.join(here, "fonts"), "fonts", *_FONT_DIRS]
    cands = []
    env = os.environ.get("ARABIC_FONT", "").strip()
    if env:
        cands.append((env, os.environ.get("ARABIC_FONT_BOLD", "").strip()
                      or env))
    for d in dirs:
        for reg, bold in _FONT_NAMES:
            if d and os.path.isfile(os.path.join(d, reg)):
                b = os.path.join(d, bold)
                cands.append((os.path.join(d, reg),
                              b if os.path.isfile(b) else
                              os.path.join(d, reg)))
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    for reg, bold in cands:
        try:
            if not _font_has_arabic(reg):
                continue
            pdfmetrics.registerFont(TTFont("ArFont", reg))
            pdfmetrics.registerFont(TTFont("ArFont-Bold", bold))
            _ARABIC_FONT["v"] = ("ArFont", "ArFont-Bold")
            logger.info("Arabic font: %s", reg)
            return _ARABIC_FONT["v"]
        except Exception as e:
            logger.warning("Font %s not usable: %s", reg, e)
    logger.warning("No Arabic font found: Arabic text is OFF (see fonts/).")
    return None


def _is_ar(ch) -> bool:
    return ("\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f"
            or "\ufb50" <= ch <= "\ufdff" or "\ufe70" <= ch <= "\ufeff")


def has_arabic(text) -> bool:
    return any(_is_ar(c) for c in str(text))


_FORMS = {}    # letter -> {"isolated"/"initial"/"medial"/"final": glyph}
_LIGA = {}     # (lam, alef variant) -> {"isolated"/"final": glyph}
_NOMARK = re.compile("[\u064b-\u065f\u0670\u06d6-\u06ed\u200c-\u200f"
                     "\u202a-\u202e]")
_MIRROR = str.maketrans("()[]{}<>\u00ab\u00bb", ")(][}{><\u00bb\u00ab")


def _load_forms():
    for cp in range(0xFE70, 0xFEFD):
        dec = unicodedata.decomposition(chr(cp)).split()
        if len(dec) < 2 or not dec[0].startswith("<"):
            continue
        tag, base = dec[0].strip("<>"), [int(x, 16) for x in dec[1:]]
        if len(base) == 1:
            _FORMS.setdefault(chr(base[0]), {})[tag] = chr(cp)
        elif len(base) == 2:
            _LIGA.setdefault((chr(base[0]), chr(base[1])), {})[tag] = chr(cp)


def _shape(word) -> str:
    """Logical Arabic letters -> joined presentation forms (same order)."""
    if not _FORMS:
        _load_forms()
    word = _NOMARK.sub("", word)
    out, i, n = [], 0, len(word)

    def joins_next(c):          # can this letter connect to the NEXT one?
        return c == "\u0640" or "initial" in _FORMS.get(c, ())

    def joinable(c):            # can the PREVIOUS letter connect to this?
        return c == "\u0640" or "final" in _FORMS.get(c, ())

    prev = ""
    while i < n:
        c = word[i]
        forms = _FORMS.get(c)
        if forms is None:
            out.append(c)
            prev = ""
            i += 1
            continue
        pc = bool(prev) and joins_next(prev)
        if c == "\u0644" and i + 1 < n and (c, word[i + 1]) in _LIGA:
            lig = _LIGA[(c, word[i + 1])]
            out.append(lig.get("final" if pc else "isolated", lig["isolated"]))
            prev = ""
            i += 2
            continue
        nc = i + 1 < n and joinable(word[i + 1]) and joins_next(c)
        if pc and nc:
            form = "medial"
        elif pc:
            form = "final"
        elif nc:
            form = "initial"
        else:
            form = "isolated"
        out.append(forms.get(form) or forms.get("final" if pc else
                                                "isolated") or c)
        prev = c
        i += 1
    return "".join(out)


def _cls(ch) -> str:
    if ch.isdigit():
        return "L"
    if _is_ar(ch):
        return "R"
    return "L" if ch.isalnum() else "N"


def _visual(tok) -> str:
    """One word, left-to-right for the page: letters joined, Arabic runs
    reversed, English / numbers inside it kept as they are."""
    s = _shape(tok)
    cl = [_cls(c) for c in s]
    for i, k in enumerate(cl):          # neutrals: between equals, else RTL
        if k == "N":
            a = next((cl[j] for j in range(i - 1, -1, -1)
                      if cl[j] != "N"), None)
            b = next((cl[j] for j in range(i + 1, len(cl))
                      if cl[j] != "N"), None)
            cl[i] = a if a and a == b else "R"
    runs = []
    for ch, k in zip(s, cl):
        if runs and runs[-1][0] == k:
            runs[-1][1].append(ch)
        else:
            runs.append((k, [ch]))
    return "".join(("".join(r[::-1]).translate(_MIRROR) if k == "R"
                    else "".join(r)) for k, r in reversed(runs))


def _keep(w) -> str:
    """English part of a word: built-in fonts need cp1252, the Arabic font
    does not, so only non-Arabic characters are filtered."""
    for k, v in _REPLACE.items():
        w = w.replace(k, v)
    return "".join(c if _is_ar(c) else _clean(c) for c in w)


def rtl_tokens(text, font, size, wrap="{}"):
    """Logical text (with [[stressed]] parts) -> word tokens. Arabic words
    are already joined and reversed for the page; 'wrap' is the markup put
    around every word, e.g. '<font size="9">{}</font>'."""
    words, on = [], False
    for raw in str(text).split():
        opens, closes = "[[" in raw, "]]" in raw
        w = raw.replace("[[", "").replace("]]", "")
        # an English word that ends with an Arabic comma / semicolon /
        # question mark ("antigens،"): the mark becomes its own word, or
        # the whole word would count as Arabic and jump out of its
        # English phrase.
        m_p = re.fullmatch(r"(.+?)([\u060c\u061b\u061f]+)", w)
        if m_p and not any(_is_ar(c) for c in m_p.group(1)):
            if m_p.group(1):
                words.append([m_p.group(1), on or opens])
            words.append([m_p.group(2), on or closes])
        elif w:
            words.append([w, on or opens])
        if opens and not closes:
            on = True
        elif closes and not opens:
            on = False
    kinds = ["R" if any(_is_ar(c) and not c.isdigit() for c in w) else
             "L" if any(_cls(c) == "L" for c in w) else "N"
             for w, _ in words]
    for i, k in enumerate(kinds):          # neutral word: between equals
        if k == "N":
            a = next((kinds[j] for j in range(i - 1, -1, -1)
                      if kinds[j] != "N"), None)
            b = next((kinds[j] for j in range(i + 1, len(kinds))
                      if kinds[j] != "N"), None)
            kinds[i] = a if a and a == b else "R"
    return [{"kind": k, "txt": _visual(_keep(w)) if k == "R" else _keep(w),
             "hl": hl, "font": font, "size": size, "wrap": wrap}
            for (w, hl), k in zip(words, kinds)]


def _line_markup(line, hilite="#FFF2A8") -> str:
    """Words of ONE line (logical order) -> markup, left to right."""
    groups = []
    for t in line:
        if groups and groups[-1][0] == t["kind"]:
            groups[-1][1].append(t)
        else:
            groups.append((t["kind"], [t]))
    visual = []
    for kind, g in reversed(groups):       # right-to-left line
        visual += list(reversed(g)) if kind == "R" else g
    out, i = [], 0
    while i < len(visual):
        j = i
        while j < len(visual) and visual[j]["hl"] == visual[i]["hl"]:
            j += 1
        chunk = " ".join(t["wrap"].replace("{}", escape(t["txt"]))
                         for t in visual[i:j])
        out.append(f'<span backColor="{hilite}">{chunk}</span>'
                   if visual[i]["hl"] else chunk)
        i = j
    return " ".join(out)


def rtl_block(tokens, style, width=None):
    """Right-to-left paragraph as a list of Paragraphs, one per line. The
    lines are broken here (ReportLab's own RTL mode mixes up English words
    inside Arabic). 'style' must have alignment=TA_RIGHT."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    width = (width or A4[0] - 3.2 * cm) * 0.97
    lines, cur, used = [], [], 0.0
    for t in tokens:
        w = stringWidth(t["txt"], t["font"], t["size"])
        gap = stringWidth(" ", t["font"], t["size"]) if cur else 0.0
        if cur and used + gap + w > width:
            lines.append(cur)
            cur, used, gap = [], 0.0, 0.0
        cur.append(t)
        used += gap + w
    if cur:
        lines.append(cur)
    out = []
    for k, line in enumerate(lines):
        st = style if k == len(lines) - 1 else ParagraphStyle(
            "l", parent=style, spaceAfter=0, spaceBefore=0 if k else
            style.spaceBefore)
        if k and k == len(lines) - 1:
            st = ParagraphStyle("ll", parent=style, spaceBefore=0)
        out.append(Paragraph(_line_markup(line), st))
    return out


HILITE = re.compile(r"\[\[(.+?)\]\]", re.S)


def _fmt_tr(s) -> str:
    """Transcript text: [[stressed part]] becomes a yellow highlight."""
    t = HILITE.sub(r'<span backColor="#FFF2A8">\1</span>', _fmt(s))
    return t.replace("[[", "").replace("]]", "")


def _transcript_flowables(d, S, li=0):
    secs = d.get("transcript") or []
    if not secs:
        return []
    out = [_Mark(f"tr{li}", "Lecture transcript", 0),
           Paragraph("Lecture transcript", S["part"]),
           Paragraph('<span backColor="#FFF2A8">Yellow</span> = stressed by '
                     "the doctor. Times are approximate.", S["legend"])]
    for sec in secs:
        raw_head = str(sec.get("heading", ""))
        when = sec.get("time")
        if has_arabic(raw_head) and "trh_ar" in S:
            st = S["trh_ar"]
            toks = rtl_tokens(raw_head, st.fontName, st.fontSize)
            if when:
                toks.append({"kind": "L", "txt": f"[{when}]", "hl": False,
                             "font": st.fontName, "size": 8.5,
                             "wrap": '<font size="8.5" color="#888888">'
                                     '{}</font>'})
            out += rtl_block(toks, st)
        else:
            head = _fmt(raw_head)
            if head or when:
                tm = (' <font name="Helvetica" size="8" color="#888888">'
                      f"[{_fmt(when)}]</font>") if when else ""
                out.append(Paragraph(head + tm, S["trh"]))
        for para in re.split(r"\n\s*\n", str(sec.get("text", ""))):
            para = para.strip()
            if not para:
                continue
            if has_arabic(para) and "tr_ar" in S:
                st = S["tr_ar"]
                out += rtl_block(rtl_tokens(para, st.fontName, st.fontSize),
                                 st)
            else:
                out.append(Paragraph(_fmt_tr(para), S["tr"]))
    return out


def _focus_flowables(d, S, li=0):
    pts = d.get("emphasized") or []
    if not pts:
        return []
    out = [_Mark(f"fp{li}", "Doctor's focus points", 0),
           Paragraph("Doctor's focus points", S["part"]),
           Paragraph("What the doctor stressed, repeated or said will come "
                     "in the exam.", S["legend"])]
    for n, e in enumerate(pts, start=1):
        point, why_raw = str(e.get("point", "")), e.get("why") or ""
        if has_arabic(point + why_raw) and "fp_ar" in S:
            st = S["fp_ar"]
            plain = '{}'
            toks = [{"kind": "R", "txt": f"{n}-", "hl": False,
                     "font": st.fontName, "size": st.fontSize,
                     "wrap": plain},
                    {"kind": "L", "txt": "[!]", "hl": False,
                     "font": st.fontName, "size": st.fontSize,
                     "wrap": '<font color="#F5A800">{}</font>'}]
            toks += rtl_tokens(point, st.fontName, st.fontSize)
            if why_raw:
                toks += rtl_tokens(
                    "(" + why_raw + ")", st.fontName, 9.5,
                    '<font size="9.5" color="#888888">{}</font>')
            out += rtl_block(toks, st)
            continue
        why = (' <font name="Helvetica" size="8.5" color="#888888">('
               f"{_fmt(why_raw)})</font>") if why_raw else ""
        out.append(Paragraph(f"{n}- {STAR}{_fmt(point)}{why}", S["fp"]))
    return out


def _cards_flowables(head, mn_list, kp, S, width):
    """Banner + mnemonic cards (3 columns) + key points."""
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


def _slide_flowables(data, S, width, merged):
    mn_list = data.get("mnemonics", [])[:MAX_MNEMONICS]
    kp = data.get("key_points", [])[:MAX_KEY_POINTS]
    if not mn_list and not kp:
        return []
    head = "Quick Revision: Mnemonics &amp; Key Points"
    if merged:
        short = _fmt(str(data.get("title", ""))[:35])
        head = f"Mnemonics &amp; Key Points - {short}"
    return _cards_flowables(head, mn_list, kp, S, width)


_BUILD_SEM = threading.BoundedSemaphore(PDF_BUILD_CONCURRENCY)


def _build(doc, story):
    """doc.build() is pure-Python CPU work (the GIL means threads do not
    speed it up) and it holds the whole story in RAM: run only a few at a
    time so a big /merge cannot starve everything else."""
    with _BUILD_SEM:
        doc.build(story)


def _make_doc(out_path, title):
    """A4 portrait pages for questions + one landscape template for slides."""
    pw, ph = A4
    lw, lh = landscape(A4)
    m = 1.6 * cm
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
    return doc


def build_pdf_multi(datasets, out_path, doc_title=None):
    """One PDF from one or many lectures. Nothing is removed or merged:
    every question of every lecture is printed, in order."""
    S = _styles()
    lw = landscape(A4)[0]
    m = 1.6 * cm
    merged = len(datasets) > 1
    if doc_title:
        title = _clean(doc_title)
    elif merged:
        title = "All Lectures - Essay Questions"
    else:
        title = _clean(datasets[0].get("title", "Essay Questions"))
    doc = _make_doc(out_path, title)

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
        tr_fl = _transcript_flowables(d, S, li)
        fp_fl = _focus_flowables(d, S, li)
        if tr_fl and not TRANSCRIPT_AT_END:
            story += tr_fl + [PageBreak()]
        story += fp_fl
        if tr_fl or fp_fl:
            story += [_Mark(f"eq{li}", "Essay questions", 0),
                      Paragraph("Essay questions", S["part"])]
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
        if tr_fl and TRANSCRIPT_AT_END:
            story += [NextPageTemplate("main"), PageBreak()] + tr_fl
        if li < len(datasets) - 1:
            story += [NextPageTemplate("main"), PageBreak()]

    _build(doc, story)


# ------------------------------------------------ study summary (/merge)
REVIEW_BOXES = (' <font name="Courier" size="9" color="#8A94A8">'
                "[&nbsp;]&nbsp;&nbsp;[&nbsp;]&nbsp;&nbsp;[&nbsp;]</font>")
WEAK_TAG = ('<span backColor="#E00000" color="#FFFFFF"> WEAK </span> ')
MIN_PER_QUESTION = 0.75       # first-pass reading + recall, rough estimate


class _Mark(Flowable):
    """Invisible: PDF bookmark (sidebar outline) + link target."""

    def __init__(self, key, title, level=0):
        super().__init__()
        self.key, self.title, self.level = key, _clean(title)[:80], level
        self.width = self.height = 0

    def wrap(self, aw, ah):
        return (0, 0)

    def draw(self):
        self.canv.bookmarkPage(self.key)
        self.canv.addOutlineEntry(self.title, self.key, self.level, closed=0)


def _mins(n_questions):
    m = max(1, int(round(n_questions * MIN_PER_QUESTION)))
    return f"{m} min" if m < 60 else f"{m // 60}h {m % 60:02d}m"


def _lec_items(d):
    for sec in d.get("sections", []):
        for it in sec.get("items", []):
            yield it


def build_study_summary_pdf(lectures, out_path, progress=None, title=None):
    """Study-oriented summary. Every question is still printed (nothing is
    removed) but the file is organised around how memory works:
    weak spots and high-yield first, a big-picture box before each lecture,
    active-recall boxes, a spaced-review tracker and a rapid-recall list."""
    progress = progress or {}
    S = _styles()
    title = _clean(title or "Study Summary")
    doc = _make_doc(out_path, title)
    pw = A4[0] - 2 * 1.6 * cm
    lw = landscape(A4)[0] - 2 * 1.6 * cm

    def is_weak(it):
        rec = progress.get(qid_of(it))
        return bool(rec and rec.get("seen", 0) > 0 and rec.get("box", 1) <= 2)

    datas = [lec.get("data", {}) for lec in lectures]
    names = [str(d.get("title") or lec.get("name") or f"Lecture {i + 1}")
             for i, (d, lec) in enumerate(zip(datas, lectures))]
    nq = [sum(1 for _ in _lec_items(d)) for d in datas]
    nstar = [sum(1 for it in _lec_items(d) if it.get("star")) for d in datas]
    nweak = [sum(1 for it in _lec_items(d) if is_weak(it)) for d in datas]
    total_q, total_star, total_weak = sum(nq), sum(nstar), sum(nweak)

    P = ParagraphStyle
    big = P("big", parent=S["title"], leading=26, spaceAfter=4)
    h2 = P("h2", fontName="Helvetica-Bold", fontSize=13, leading=16,
           textColor=NAVY, spaceBefore=12, spaceAfter=5)
    step = P("step", fontName="Helvetica", fontSize=10.5, leading=14.5,
             leftIndent=16, firstLineIndent=-16, spaceAfter=4)
    meta = P("meta", fontName="Helvetica", fontSize=9, leading=12,
             textColor=colors.HexColor("#5A6478"), spaceAfter=4)
    th = P("th", fontName="Helvetica-Bold", fontSize=9.5, leading=11,
           textColor=colors.white, alignment=TA_CENTER)
    tcen = P("tcen", fontName="Helvetica", fontSize=10, leading=12,
             alignment=TA_CENTER)
    tl = P("tl", fontName="Helvetica", fontSize=10, leading=12)
    box = P("box", fontName="Courier", fontSize=10, leading=13,
            alignment=TA_CENTER, textColor=colors.HexColor("#8A94A8"))
    rq = P("rq", fontName="Helvetica", fontSize=10.5, leading=14.5,
           leftIndent=14, firstLineIndent=-14, spaceAfter=3)
    banner_s = P("bn", fontName="Helvetica-Bold", fontSize=15, leading=19,
                 textColor=colors.white)

    def lecture_banner(i):
        meta_line = (f"{nq[i]} questions &nbsp;|&nbsp; "
                     f"{nstar[i]} high-yield &nbsp;|&nbsp; "
                     f"about {_mins(nq[i])}")
        if nweak[i]:
            meta_line += f" &nbsp;|&nbsp; {nweak[i]} weak"
        t = Table([[Paragraph(
            f"{i + 1}- {_fmt(names[i])}", banner_s)],
            [Paragraph(f'<font color="#DDE6F5" size="9">{meta_line}'
                       '</font>', P("bm", fontName="Helvetica", fontSize=9,
                                    leading=12))]], colWidths=[pw])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), NAVY),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ]))
        return t

    story = [_Mark("cover", "Cover and how to use", 0)]

    # ------------------------------------------------------------ cover
    story += [Paragraph(_fmt(title), big),
              Paragraph(f"Made on {_today()}", meta), Spacer(1, 6)]
    stats = Table(
        [[Paragraph(x, th) for x in ("Lectures", "Questions", "High-yield",
                                     "Weak spots", "First pass")],
         [Paragraph(str(x), tcen) for x in (
             len(lectures), total_q, total_star, total_weak,
             _mins(total_q))]], colWidths=[pw / 5] * 5)
    stats.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C2D6")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F3F6FC")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [stats, Paragraph("How to study with this file", h2)]
    steps = [
        "<b>1. Recall before you read.</b> Cover the red answer, say it out "
        "loud or write it, then check. Trying to remember is what builds "
        "memory; re-reading does not.",
        "<b>2. Be honest with the boxes.</b> Tick a box (three passes per "
        "question) only when you answered without looking. A miss stays "
        "unticked and goes to the top of your next session.",
        "<b>3. Space your reviews.</b> Day 1, Day 3, Day 7, Day 21. Tick "
        "the day boxes in the contents table. Short and repeated beats one "
        "long night.",
        "<b>4. Work in blocks.</b> 25 minutes of full focus, phone away, "
        "then a 5 minute break. After 4 blocks take a longer rest.",
        "<b>5. Priority order.</b> Part 1 (weak spots and [!] high-yield) "
        "first, when your mind is fresh. Part 2 for the full detail. Part 3 "
        "is the last-night rapid recall.",
        "<b>6. Teach it back.</b> End each session by explaining one topic "
        "in your own words to an empty room, then sleep: sleep is when the "
        "memory is stored.",
        "<b>7. Link and compare.</b> Use the mnemonic cards and the "
        "/comparebytables sheets for similar diseases or structures; "
        "confusing look-alikes is the most common exam mistake.",
    ]
    story += [Paragraph(x, step) for x in steps]
    story.append(Paragraph(
        "<font color='#F5A800'>[!]</font> = stressed by the doctor &nbsp; "
        + WEAK_TAG + "= you missed it in /quiz or /exam &nbsp; [p.N] = page "
        'in the lecture file &nbsp; [&nbsp;] [&nbsp;] [&nbsp;] = '
        "your three review passes", meta))

    # --------------------------------------------------------- contents
    story += [PageBreak(), _Mark("contents", "Contents and review tracker", 0),
              Paragraph("Contents and review tracker", S["sec"])]
    cw = [22, 196, 34, 36, 46] + [34] * 4
    scale = pw / sum(cw)
    cw = [c * scale for c in cw]
    rows = [[Paragraph(x, th) for x in
             ("#", "Lecture", "Q", "[!]", "Time", "Day 1", "Day 3",
              "Day 7", "Day 21")]]
    for i in range(len(lectures)):
        rows.append([
            Paragraph(str(i + 1), tcen),
            Paragraph(f'<a href="#lec{i + 1}" color="#0B5394">'
                      f"{_fmt(names[i])}</a>", tl),
            Paragraph(str(nq[i]), tcen), Paragraph(str(nstar[i]), tcen),
            Paragraph(_mins(nq[i]), tcen)] + [Paragraph("[&nbsp;]", box)] * 4)
    ct = Table(rows, colWidths=cw, repeatRows=1)
    ct.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C2D6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F3F6FC")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(ct)

    # ------------------------------------------------- part 1: priorities
    def priority_block(label, pick, skip=None):
        out = []
        for i, d in enumerate(datas):
            items = [it for it in _lec_items(d) if pick(it)
                     and not (skip and skip(it))]
            if not items:
                continue
            out.append(Paragraph(
                f'<a href="#lec{i + 1}" color="#0B5394">{i + 1}- '
                f"{_fmt(names[i])}</a>", h2))
            for n, it in enumerate(items, start=1):
                out.append(KeepTogether([
                    _q_para(n, it, S),
                    _a_para(it, S, REVIEW_BOXES)]))
        if out:
            out.insert(0, Paragraph(label, S["sec"]))
        return out

    weak_block = priority_block("1A - Your weak spots (do these first)",
                                is_weak) if total_weak else []
    star_block = priority_block(
        "1B - High-yield: stressed by the doctor", lambda it: it.get("star"),
        skip=is_weak)
    if weak_block or star_block:
        story += [PageBreak(), _Mark("part1", "Part 1 - Weak spots and "
                                     "high-yield", 0),
                  Paragraph("Part 1 - Start here", big),
                  Paragraph("The questions most worth your time. Finish "
                            "this part before Part 2.", meta)]
        story += weak_block + star_block

    # ------------------------------------------------- part 2: full text
    story += [NextPageTemplate("main"), PageBreak(),
              _Mark("part2", "Part 2 - Full summary", 0),
              Paragraph("Part 2 - Full summary by lecture", big),
              Paragraph("Everything in your collection, in lecture order.",
                        meta)]
    for i, d in enumerate(datas):
        story += [_Mark(f"lec{i + 1}", f"{i + 1}- {names[i]}", 1),
                  lecture_banner(i), Spacer(1, 6)]
        kp = d.get("key_points", [])[:MAX_KEY_POINTS]
        if kp:
            kbox = Table(
                [[Paragraph("<b>Big picture first</b> (read this, then "
                            "recall the details below)", S["kp"])]] +
                [[Paragraph("&bull; " + _fmt(k), S["kp"])] for k in kp],
                colWidths=[pw])
            kbox.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EAF1FB")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#9DB4D8")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]))
            story += [kbox, Spacer(1, 4)]
        for si, sec in enumerate(d.get("sections", [])):
            letter = chr(65 + si) if si < 26 else str(si + 1)
            story.append(Paragraph(
                f"{letter}- {_fmt(sec.get('heading', ''))}", S["sec"]))
            for n, it in enumerate(sec.get("items", []), start=1):
                q = _q_para(n, it, S)
                if is_weak(it):
                    q = Paragraph(f"{n}- {WEAK_TAG}"
                                  f"{STAR if it.get('star') else ''}"
                                  f"{_fmt(it.get('q', ''))}", S["q"])
                story.append(KeepTogether(
                    [q, _a_para(it, S, REVIEW_BOXES)]))
        mn = d.get("mnemonics", [])[:MAX_MNEMONICS]
        if mn:
            short = _fmt(names[i][:35])
            story += [NextPageTemplate("slide"), PageBreak()]
            story += _cards_flowables(f"Memory tricks - {short}", mn, [],
                                      S, lw)
        story += [NextPageTemplate("main"), PageBreak()]

    # ------------------------------------------- part 3: rapid recall
    pool = []
    for i, d in enumerate(datas):
        its = [it for it in _lec_items(d) if it.get("star") or is_weak(it)]
        if its:
            pool.append((i, its))
    if pool:
        story += [_Mark("part3", "Part 3 - Rapid recall", 0),
                  Paragraph("Part 3 - Rapid recall (questions only)",
                            big),
                  Paragraph("Last-night check. Answer each one out loud in "
                            "10 seconds. Anything you hesitate on, find it "
                            "in Part 2 by lecture number.", meta)]
        for i, its in pool:
            story.append(Paragraph(
                f'<a href="#lec{i + 1}" color="#0B5394">{i + 1}- '
                f"{_fmt(names[i])}</a>", h2))
            for it in its:
                tag = WEAK_TAG if is_weak(it) else (
                    STAR if it.get("star") else "")
                story.append(Paragraph(
                    f'&bull; {tag}{_fmt(it.get("q", ""))}', rq))
    elif story and isinstance(story[-1], PageBreak):
        story.pop()
    _build(doc, story)
    return {"lectures": len(lectures), "questions": total_q,
            "star": total_star, "weak": total_weak}


def build_pdf(data: dict, out_path: str):
    build_pdf_multi([data], out_path)


def build_sheet_pdf(title, groups, path, mnemonics=None, key_points=None):
    """Generic revision sheet. groups = [(heading, [items])]. Optional
    landscape page with mnemonic cards at the end."""
    S = _styles()
    title = _clean(title)
    doc = _make_doc(path, title)
    width = landscape(A4)[0] - 2 * 1.6 * cm
    story = [Paragraph(_fmt(title), S["title"]),
             Paragraph(LEGEND, S["legend"])]
    for heading, items in groups:
        story.append(Paragraph(_fmt(heading), S["sec"]))
        for n, it in enumerate(items, start=1):
            story.append(KeepTogether([_q_para(n, it, S), _a_para(it, S)]))
    if mnemonics or key_points:
        story += [NextPageTemplate("slide"), PageBreak()]
        story += _cards_flowables("Mnemonics &amp; Key Points",
                                  mnemonics or [], key_points or [],
                                  S, width)
    _build(doc, story)


COMPARE_RE = re.compile(
    r"^\s*(compare|differentiate|distinguish|contrast)\b|\bvs\.?\b|"
    r"difference between", re.I)


def parse_sides(answer):
    """'Emetic: x\nDiarrheal: y' -> [('Emetic','x'), ('Diarrheal','y')]."""
    sides = []
    for line in str(answer).split("\n"):
        m = re.match(r"^\s*([^:]{1,40}):\s*(.+)$", line)
        if m:
            sides.append((m.group(1).strip(), m.group(2).strip()))
    return sides


def collect_comparisons(sessions):
    out = []
    for lec in sessions:
        d = lec.get("data", {})
        for sec in d.get("sections", []):
            for it in sec.get("items", []):
                if COMPARE_RE.search(it.get("q", "")):
                    out.append((d.get("title", ""), it,
                                parse_sides(it.get("a", ""))))
    return out


def build_compare_pdf(comps, path):
    S = _styles()
    doc = _make_doc(path, "Comparison Sheet")
    width = A4[0] - 2 * 1.6 * cm
    story = [Paragraph("Comparison Sheet", S["title"]),
             Paragraph(f"{len(comps)} comparisons from all your lectures",
                       S["legend"])]
    last_title = None
    for title, it, sides in comps:
        if title != last_title:
            story.append(Paragraph(_fmt(title), S["sec"]))
            last_title = title
        block = [Paragraph(_fmt(it.get("q", "")), S["q"])]
        if len(sides) >= 2:
            rows = [[Paragraph(f"<b>{_fmt(a)}</b>", S["cell_h"]),
                     Paragraph(_fmt(b), S["cell_t"])] for a, b in sides]
            t = Table(rows, colWidths=[width * 0.28, width * 0.72])
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF8")),
                ("ROWBACKGROUNDS", (1, 0), (1, -1),
                 [colors.white, colors.HexColor("#FFF8DC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            block += [Spacer(1, 3), t]
        else:
            block.append(_a_para(it, S))
        block.append(Spacer(1, 6))
        story.append(KeepTogether(block))
    _build(doc, story)


# ------------------------------------- /comparebytables (tables per subject)
TABLE_CHUNK_CHARS = 20000     # notes sent to Gemini per call (per subject)
TABLE_MAX_TOKENS = MAX_OUTPUT_TOKENS

GROUP_PROMPT = """You classify medical-school lectures by SUBJECT (for example:
Pathology, Histology, Anatomy, Physiology, Biochemistry, Pharmacology,
Microbiology, Parasitology, Embryology, Community Medicine ...).
Below are numbered lectures with their title and a few sample questions.
Subject names already used by the student (reuse them when they fit):
{existing}

Rules:
- Exactly one subject per lecture. Every lecture number must appear once.
- Short English names. Lectures of the SAME subject must get the SAME exact
  name (same spelling).
- Judge by the CONTENT (headings and questions), not only by the title.
- Reuse a name from the list above ONLY when the lecture clearly belongs to
  that same academic subject. A different discipline MUST get a NEW subject
  name, even if the list above is short. Never merge different subjects.

LECTURES:
{lectures}

Return ONLY JSON:
{{"subjects": [{{"name": str, "lectures": [int]}}]}}"""

TABLES_PROMPT = """You are a medical-school summariser. Below are exam notes
made from the lectures of ONE subject: {subject}. Turn them into
COMPREHENSIVE revision tables so the student can study from the tables alone.

Rules:
- Use ONLY the notes. No outside facts. English only, plain ASCII (write
  beta, alpha, ->, >=, +/-).
- NOTHING important may be left out: every definition, classification, type,
  cause, feature, mechanism, investigation, treatment, complication,
  difference, list and number in the notes must appear in some cell. Do not
  replace facts by vague words. Merge repeated facts, never drop them.
- Follow the lecture order. Put the exact lecture title in "lecture".
- Comparisons ("Compare", "difference between", "vs"): first column
  "Feature", then one column per thing compared, one row per feature.
- Every other topic also becomes a table with columns that fit it, for
  example: "Item | Definition | Causes | Features | Notes", or
  "Type | Criteria | Examples | Clinical significance". Classifications,
  enumerations and mechanisms (step by step) go in tables too.
- Max 6 columns. Any number of rows. Split a big topic into several tables
  with clear titles.
- Cells are telegraphic; use " & " between points; "-" for an empty cell.
- Notes marked [!] are highlighted / stressed by the doctor: set "star": true
  on a row that contains such content, else false.

NOTES:
{notes}

Return ONLY JSON:
{{"tables": [{{"lecture": str, "title": str, "columns": [str],
              "rows": [{{"cells": [str], "star": bool}}]}}]}}"""


@_guarded(lambda uid, *a, **k: _sess_path(uid))
def sess_set_subjects(uid, mapping):
    """mapping = {lecture name: subject}. Reloads first, so a lecture added
    while the bot was busy is never lost."""
    items = sess_load(uid)
    for it in items:
        if it.get("name") in mapping:
            it["subject"] = mapping[it["name"]]
    _json_save(_sess_path(uid), items)


def _lec_title(lec):
    return (lec.get("data", {}).get("title") or lec.get("name") or "").strip()


def _subject_key(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def _group_lectures_ai(entries, existing, status=None):
    """entries = [(number, lec)]. Returns {number: subject}."""
    lines = []
    for n, lec in entries:
        secs = lec.get("data", {}).get("sections", [])
        heads = [str(sec.get("heading", "")) for sec in secs][:5]
        qs = [it.get("q", "") for sec in secs
              for it in sec.get("items", [])][:6]
        lines.append(f"{n}. {_lec_title(lec)} | headings: "
                     + " ; ".join(heads) + " | questions: " + " ; ".join(qs))
    prompt = GROUP_PROMPT.format(
        existing=", ".join(existing) if existing else "(none yet)",
        lectures="\n".join(lines))
    wanted = {n for n, _ in entries}

    def parse(text):
        txt = (text or "").strip()
        txt = re.sub(r"^```(?:json)?", "", txt).strip()
        txt = re.sub(r"```$", "", txt).strip()
        data = json.loads(txt)
        # the model sometimes returns a bare list, a {"Pathology": [1,2]}
        # map, or [name, [numbers]] pairs: accept every shape
        if isinstance(data, dict):
            subs = data.get("subjects")
            if subs is None:
                subs = [{"name": k, "lectures": v} for k, v in data.items()
                        if isinstance(v, list)]
        else:
            subs = data
        got = {}
        for s in subs or []:
            if isinstance(s, dict):
                raw_name, nums = s.get("name", ""), s.get("lectures")
            elif isinstance(s, (list, tuple)) and len(s) == 2:
                raw_name, nums = s
            else:
                continue
            name = re.sub(r"\s+", " ", str(raw_name)).strip()[:40]
            if not isinstance(nums, (list, tuple)):
                nums = [nums]
            for n in nums:
                try:
                    n = int(n)
                except (TypeError, ValueError):
                    continue
                if n in wanted and name:
                    got.setdefault(n, name)
        if not got:
            raise ValueError("No subjects returned")
        return got

    config = types.GenerateContentConfig(
        response_mime_type="application/json", max_output_tokens=4000)
    got = _run_models(_get_client(), [prompt], config, parse, status,
                      think=True)
    for n in wanted:           # anything the model forgot
        got.setdefault(n, "Other")
    return got


def group_by_subject(uid, status=None):
    """Return an ordered {subject: [lecture indexes (0-based)]}. Lectures
    without a subject get one from Gemini; it is saved on the lecture
    (change it any time with /subject)."""
    sessions = sess_load(uid)
    use = [i for i, l in enumerate(sessions)
           if l.get("name") != MISSED_NAME]
    existing, canon = [], {}
    for i in use:
        s = str(sessions[i].get("subject") or "").strip()
        if s and _subject_key(s) not in canon:
            canon[_subject_key(s)] = s
            existing.append(s)
    todo = [(i + 1, sessions[i]) for i in use
            if not str(sessions[i].get("subject") or "").strip()]
    if todo:
        if status:
            status("Detecting the subject of each lecture...")
        step = max(5, BULK_SUBJECT_CHUNK)        # 200 lectures = 5 small calls
        batches = [todo[i:i + step] for i in range(0, len(todo), step)]
        for bi, batch in enumerate(batches, 1):
            if status and len(batches) > 1:
                status(f"Detecting subjects ({bi}/{len(batches)})...")
            got = _group_lectures_ai(batch, existing, status)
            saved = {}
            for n, name in got.items():
                name = canon.setdefault(_subject_key(name), name)
                if name not in existing:
                    existing.append(name)    # the next batch reuses it
                sessions[n - 1]["subject"] = name
                saved[sessions[n - 1].get("name")] = name
            sess_set_subjects(uid, saved)    # saved batch by batch
    groups = {}
    for i in use:
        s = str(sessions[i].get("subject") or "Other").strip()
        s = canon.get(_subject_key(s), s)
        groups.setdefault(s, []).append(i)
    for k in groups:
        groups[k] = order_sort(sessions, groups[k])
    return groups


def _notes_for_tables(lec, number):
    d = lec.get("data", {})
    lines = [f"=== Lecture {number}: {_lec_title(lec)} ==="]
    for sec in d.get("sections", []):
        lines.append(f"-- {sec.get('heading', '')}")
        for it in sec.get("items", []):
            mark = "[!] " if it.get("star") else ""
            a = str(it.get("a", "")).replace("\n", " ; ")
            lines.append(f"{mark}Q: {it.get('q', '')} A: {a}")
    for mn in d.get("mnemonics", []):
        lines.append(f"Mnemonic ({mn.get('topic', '')}): "
                     f"{mn.get('mnemonic', '')} = {mn.get('meaning', '')}")
    for k in d.get("key_points", []):
        lines.append(f"Key point: {k}")
    return "\n".join(lines)


def _validate_tables(data):
    if not isinstance(data, dict):
        raise ValueError("Model did not return a JSON object")
    out = []
    for t in data.get("tables") or []:
        cols = [str(c).strip() or "-" for c in (t or {}).get("columns") or []]
        cols = cols[:6]
        if len(cols) < 2:
            continue
        rows = []
        for r in (t or {}).get("rows") or []:
            cells = r.get("cells") if isinstance(r, dict) else r
            if not isinstance(cells, list):
                continue
            cells = [str(x).strip() or "-" for x in cells][:len(cols)]
            cells += ["-"] * (len(cols) - len(cells))
            if all(c == "-" for c in cells):
                continue
            star = bool(r.get("star")) if isinstance(r, dict) else False
            rows.append({"cells": cells, "star": star})
        if rows:
            out.append({"lecture": str(t.get("lecture", "")).strip(),
                        "title": str(t.get("title", "")).strip() or "Summary",
                        "columns": cols, "rows": rows})
    if not out:
        raise ValueError("Model returned no usable tables")
    return {"tables": out}


def _parse_tables(text):
    txt = (text or "").strip()
    txt = re.sub(r"^```(?:json)?", "", txt).strip()
    txt = re.sub(r"```$", "", txt).strip()
    return _validate_tables(json.loads(txt))


def tables_chunks(lectures):
    """[(number, lec)] of ONE subject -> list of chunks; a chunk = a list of
    lecture texts that go to Gemini in one call (TABLE_CHUNK_CHARS)."""
    chunks, cur, size = [], [], 0
    for n, lec in lectures:
        txt = _notes_for_tables(lec, n)
        if cur and size + len(txt) > TABLE_CHUNK_CHARS:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(txt)
        size += len(txt)
    if cur:
        chunks.append(cur)
    return chunks


def tables_for_chunk(subject, parts, k=1, total=1, status=None):
    """The tables of ONE chunk (cached). If the call fails it is retried
    lecture by lecture: smaller requests are more reliable."""
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        max_output_tokens=TABLE_MAX_TOKENS)
    prompt = TABLES_PROMPT.format(subject=subject,
                                  notes="\n\n".join(parts))
    key = hashlib.sha256(prompt.encode()).hexdigest()[:40]
    cached = _cache_get(key)
    if cached and cached.get("tables"):
        return cached["tables"]
    if status:
        status(f"{subject}: building tables (part {k}/{total})...")
    try:
        res = _run_models(_get_client(), [prompt], config, _parse_tables,
                          status)
        _cache_put(key, res)
        return res["tables"]
    except Exception:
        if len(parts) < 2:
            raise
        logger.warning("Tables part failed, retrying lecture by lecture",
                       exc_info=True)
        tables = []
        for one in parts:       # smaller requests are more reliable
            p1 = TABLES_PROMPT.format(subject=subject, notes=one)
            k1 = hashlib.sha256(p1.encode()).hexdigest()[:40]
            c1 = _cache_get(k1)
            if not (c1 and c1.get("tables")):
                c1 = _run_models(_get_client(), [p1], config,
                                 _parse_tables, status)
                _cache_put(k1, c1)
            tables += c1["tables"]
        return tables


def tables_for_subject(subject, lectures, status=None):
    """lectures = [(number, lec)] of ONE subject. Returns a list of tables.
    Big subjects are sent in several parts so the answer is never cut."""
    chunks = tables_chunks(lectures)
    tables = []
    for k, parts in enumerate(chunks, start=1):
        tables += tables_for_chunk(subject, parts, k, len(chunks), status)
    return tables


TABLE_THEMES = (   # (header, first column, alternate row), one per lecture
    ("#1F3864", "#E8EEF8", "#F3F6FC"),   # navy
    ("#0F766E", "#E0F2F1", "#F0FAF9"),   # teal
    ("#6B2FA0", "#EFE5F8", "#F8F3FC"),   # purple
    ("#2E7D32", "#E3F2E4", "#F2F9F2"),   # green
    ("#C2410C", "#FDE9DC", "#FEF5EE"),   # orange
    ("#9F1239", "#FBE4EA", "#FDF1F4"),   # crimson
    ("#0369A1", "#DDF0FA", "#EFF8FD"),   # sky blue
    ("#854D0E", "#F6ECD2", "#FBF6E8"),   # brown
)

def build_tables_pdf(subject, tables, path):
    """Landscape A4 PDF: one subject, tables grouped by lecture."""
    title = _clean(f"{subject} - Summary Tables")
    lw, lh = landscape(A4)
    m = 1.4 * cm
    doc = BaseDocTemplate(path, pagesize=landscape(A4), title=title,
                          leftMargin=m, rightMargin=m,
                          topMargin=m, bottomMargin=m)

    def decorate(c, d):
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.grey)
        c.drawString(m, lh - 0.8 * cm, title[:110])
        c.drawCentredString(lw / 2, 0.7 * cm, f"- {d.page} -")
        c.restoreState()

    doc.addPageTemplates([PageTemplate(
        "t", [Frame(m, m, lw - 2 * m, lh - 2 * m, id="f")],
        pagesize=landscape(A4), onPage=decorate)])

    S = _styles()
    width = lw - 2 * m
    th = ParagraphStyle("tbh", fontName="Helvetica-Bold", fontSize=10,
                        leading=12, textColor=colors.white)
    tc = ParagraphStyle("tbc", fontName="Helvetica", fontSize=9.5,
                        leading=11.5)
    tf = ParagraphStyle("tbf", parent=tc, fontName="Helvetica-Bold",
                        textColor=NAVY)
    tt = ParagraphStyle("tbt", fontName="Helvetica-Bold", fontSize=12.5,
                        leading=15, textColor=colors.black, spaceBefore=10,
                        spaceAfter=4)
    total = sum(len(t["rows"]) for t in tables)
    story = [Paragraph(_fmt(title), S["title"]), Spacer(1, 8),
             Paragraph(f"{len(tables)} tables, {total} rows. "
                       "<font color='#F5A800'>[!]</font> = highlighted or "
                       "stressed by the doctor.", S["legend"])]
    last, theme_i = None, -1
    for t in tables:
        if theme_i < 0 or (t["lecture"] and t["lecture"] != last):
            theme_i += 1
        hdr, colbg, altbg = TABLE_THEMES[theme_i % len(TABLE_THEMES)]
        hdr_c = colors.HexColor(hdr)
        if t["lecture"] and t["lecture"] != last:
            story.append(Paragraph(_fmt(t["lecture"]), ParagraphStyle(
                "lec", parent=S["sec"], textColor=hdr_c)))
            last = t["lecture"]
        story.append(Paragraph(_fmt(t["title"]), tt))
        cols = t["columns"]
        n = len(cols)
        first = 0.22 if n > 2 else 0.35
        widths = [width * first] + [width * (1 - first) / (n - 1)] * (n - 1)
        data = [[Paragraph(_fmt(c), th) for c in cols]]
        for r in t["rows"]:
            cells = list(r["cells"])
            mark = STAR if r.get("star") else ""
            row = [Paragraph(mark + _fmt(cells[0]), ParagraphStyle(
                "tfc", parent=tf, textColor=hdr_c))]
            row += [Paragraph(_fmt(x), tc) for x in cells[1:]]
            data.append(row)
        tb = Table(data, colWidths=widths, repeatRows=1)
        tb.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), hdr_c),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C2D6")),
            ("BACKGROUND", (0, 1), (0, -1), colors.HexColor(colbg)),
            ("ROWBACKGROUNDS", (1, 1), (-1, -1),
             [colors.white, colors.HexColor(altbg)]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story += [tb, Spacer(1, 6)]
    _build(doc, story)
    return total


# ----------------------------- /cheatsheet, /glossary, /vs (study tools)
# All three read the notes the bot already keeps for every lecture (the
# questions and answers, mnemonics, key points, and for a recording the
# doctor's emphasized points and the saved study notebook) and make ONE
# small Gemini call on that text: no audio, no PDF upload.
STUDY_MAX_CHARS = _env_int("STUDY_MAX_CHARS", 90000)         # per call
GLOSSARY_CHUNK_CHARS = _env_int("GLOSSARY_CHUNK_CHARS", 25000)
VS_MAX_CHARS = _env_int("VS_MAX_CHARS", 40000)


def _fmt_b(s) -> str:
    """_fmt() plus **bold** (the model sometimes marks key words)."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _fmt(s))


def _study_lines(lec, number, brief=False) -> list:
    """Notes of ONE lecture as lines. [!] = stressed by the doctor. With
    brief=True only the stressed items and the summary facts are kept."""
    d = lec.get("data") or {}
    lines = [f"=== Lecture {number}: {_lec_title(lec)} ==="]
    for sec in d.get("sections", []):
        body = []
        for it in sec.get("items", []):
            if brief and not it.get("star"):
                continue
            a = str(it.get("a", "")).replace("\n", " ; ")
            body.append(("[!] " if it.get("star") else "")
                        + f"Q: {it.get('q', '')} A: {a}")
        if body:
            lines.append(f"-- {sec.get('heading', '')}")
            lines += body
    for mn in d.get("mnemonics", []):
        lines.append(f"Mnemonic ({mn.get('topic', '')}): "
                     f"{mn.get('mnemonic', '')} = {mn.get('meaning', '')}")
    for k in d.get("key_points", []):
        lines.append(f"Key point: {k}")
    for e in d.get("emphasized") or []:           # recordings
        if isinstance(e, dict) and e.get("point"):
            lines.append(f"[!] Stressed: {e.get('point')} "
                         f"({e.get('why', '')})")
    nb = lec.get("notebook")                      # saved study notebook
    if isinstance(nb, dict):
        for t in nb.get("top") or []:
            if isinstance(t, dict) and t.get("text"):
                lines.append("Summary point: "
                             + str(t["text"]).replace("**", ""))
        for sec in nb.get("sections") or []:
            for b in (sec or {}).get("blocks") or []:
                if isinstance(b, dict) and b.get("tag") in (
                        "stress", "exam", "repeat") and b.get("text"):
                    lines.append(f"[!] {sec.get('heading', '')}: "
                                 + str(b["text"]).replace("**", ""))
    return lines


def _study_notes(lecs, brief=False) -> str:
    """lecs = [(number, lecture)] -> one text."""
    return "\n\n".join("\n".join(_study_lines(lec, n, brief))
                       for n, lec in lecs)


def _json_text(text):
    txt = (text or "").strip()
    txt = re.sub(r"^```(?:json)?", "", txt).strip()
    txt = re.sub(r"```$", "", txt).strip()
    return json.loads(txt)


def _study_call(prompt, parse, status=None):
    """One cached text-only Gemini call (answers are cached like the rest:
    the same notes give the same sheet without spending tokens)."""
    key = hashlib.sha256(prompt.encode()).hexdigest()[:40]
    cached = _cache_get(key)
    if cached:
        return cached
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        max_output_tokens=TABLE_MAX_TOKENS)
    res = _run_models(_get_client(), [prompt], config, parse, status,
                      think=True)
    _cache_put(key, res)
    return res


# ---------------------------------------------------------- /cheatsheet
CHEAT_PROMPT = """You are a medical-school tutor. Below are exam notes made
from the lectures of ONE subject: {subject}. Write the student's
NIGHT-BEFORE-THE-EXAM CHEAT SHEET: everything that matters, as short as
possible, to be printed on about TWO pages.

Rules:
- Use ONLY the notes. No outside facts. English only, plain ASCII (write
  beta, alpha, ->, >=, +/-).
- Notes marked [!] were stressed by the doctor: put them FIRST under their
  topic and set "star": true. Then the other high-yield facts: definitions,
  classifications, causes, hallmark features, diagnostic tests, drug of
  choice, numbers and cut-offs, complications, mnemonics.
- Group by TOPIC (not by lecture): 8 to 20 topics with short headings, 3 to
  8 points per topic, at most 90 points in total. One point = ONE telegraphic
  line (max 22 words); use " & " between linked facts.
- Add at most 4 small tables, ONLY for real comparisons (first column
  "Feature", max 4 columns, max 8 rows). Do not repeat a table's facts in
  the points.
- Never invent a fact. If two lectures disagree, keep both.

NOTES:
{notes}

Return ONLY JSON:
{{"blocks": [{{"heading": str, "points": [{{"text": str, "star": bool}}]}}],
  "tables": [{{"title": str, "columns": [str],
              "rows": [{{"cells": [str], "star": bool}}]}}]}}"""


def _validate_cheat(data):
    if not isinstance(data, dict):
        raise ValueError("Model did not return a JSON object")
    blocks, total = [], 0
    for b in data.get("blocks") or []:
        if not isinstance(b, dict):
            continue
        head = str(b.get("heading", "")).strip()
        pts = []
        for p in b.get("points") or []:
            if isinstance(p, dict):
                text, star = str(p.get("text", "")).strip(), bool(p.get("star"))
            else:
                text, star = str(p).strip(), False
            if text:
                pts.append({"text": text[:300], "star": star})
        if head and pts and total < 120:
            blocks.append({"heading": head[:80], "points": pts})
            total += len(pts)
    if not blocks:
        raise ValueError("Model returned no usable points")
    tables = []
    try:
        raw = [dict(t, lecture="") for t in (data.get("tables") or [])[:4]
               if isinstance(t, dict)]
        tables = _validate_tables({"tables": raw})["tables"]
        for t in tables:
            t["columns"] = t["columns"][:4]
            for r in t["rows"]:
                r["cells"] = r["cells"][:4]
    except Exception:
        tables = []                     # the points are what matters
    return {"blocks": blocks, "tables": tables}


def _parse_cheat(text):
    return _validate_cheat(_json_text(text))


def _cheat_notes(res) -> str:
    """A finished cheat sheet as notes (for joining several of them)."""
    lines = []
    for b in res.get("blocks") or []:
        lines.append(f"-- {b['heading']}")
        for p in b["points"]:
            lines.append(("[!] " if p.get("star") else "") + p["text"])
    for t in res.get("tables") or []:
        lines.append(f"Table: {t['title']} | " + " | ".join(t["columns"]))
        for r in t["rows"]:
            lines.append(("[!] " if r.get("star") else "")
                         + " | ".join(r["cells"]))
    return "\n".join(lines)


def _cheat_mapreduce(ctx, subject, lecs, status=None):
    """A big subject: one cheat sheet per chunk of notes (each parked), then
    the sheets are joined by Gemini, round after round, into ONE sheet."""
    sk = _safe(subject)
    texts = [(n, "\n".join(_study_lines(lec, n))) for n, lec in lecs]
    chunks = plan_by_chars(texts, BULK_AI_CHARS, lambda t: len(t[1]))
    partials = []
    for k, ch in enumerate(chunks, 1):
        label = subject if len(chunks) == 1 else \
            f"{subject} (part {k}/{len(chunks)})"
        prompt = CHEAT_PROMPT.format(
            subject=label,
            notes="\n\n".join(t for _, t in ch)[:STUDY_MAX_CHARS])
        key = f"cheat:{sk}:m:{hashlib.sha1(prompt.encode()).hexdigest()[:12]}"
        if status:
            status(f"{subject}: notes {k}/{len(chunks)}...")
        partials.append(ctx.stage_json(
            key, lambda p=prompt: _study_call(p, _parse_cheat, status)))
    level = 0
    while len(partials) > 1:
        level += 1
        sized = [(r, _cheat_notes(r)) for r in partials]
        batches = plan_by_chars(sized, STUDY_MAX_CHARS, lambda t: len(t[1]))
        if len(batches) >= len(partials):        # cannot shrink: cut it
            batches = [sized]
        nxt = []
        for j, b in enumerate(batches, 1):
            if len(b) == 1:
                nxt.append(b[0][0])
                continue
            prompt = CHEAT_PROMPT.format(
                subject=subject,
                notes="\n\n".join(t for _, t in b)[:STUDY_MAX_CHARS])
            key = (f"cheat:{sk}:j{level}:"
                   f"{hashlib.sha1(prompt.encode()).hexdigest()[:12]}")
            if status:
                status(f"{subject}: joining the sheets "
                       f"(round {level}, {j}/{len(batches)})...")
            nxt.append(ctx.stage_json(
                key, lambda p=prompt: _study_call(p, _parse_cheat, status)))
        partials = nxt
    return partials[0]


def cheat_for_subject(subject, lecs, status=None, ctx=None):
    if ctx is not None:
        return _cheat_mapreduce(ctx, subject, lecs, status)
    notes = _study_notes(lecs)
    if len(notes) > STUDY_MAX_CHARS:          # big subject: stressed only
        notes = _study_notes(lecs, brief=True)
    prompt = CHEAT_PROMPT.format(subject=subject,
                                 notes=notes[:STUDY_MAX_CHARS])
    if status:
        status(f"{subject}: writing the cheat sheet...")
    return _study_call(prompt, _parse_cheat, status)


def build_cheat_pdf(subject, data, path):
    """A4, two columns, small type: about two pages. Returns the number of
    points."""
    title = _clean(f"{subject} - Cheat Sheet")
    pw, ph = A4
    m, gap, head = 1.2 * cm, 0.6 * cm, 1.0 * cm
    colw = (pw - 2 * m - gap) / 2
    fh = ph - 2 * m - head
    pad = dict(leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc = BaseDocTemplate(path, pagesize=A4, title=title, leftMargin=m,
                          rightMargin=m, topMargin=m, bottomMargin=m)

    def decorate(c, d):
        c.saveState()
        c.setFont("Helvetica-Bold", 11)
        c.setFillColor(NAVY)
        c.drawString(m, ph - m - 0.45 * cm, title[:80])
        c.setFont("Helvetica", 7.5)
        c.setFillColor(colors.grey)
        c.drawRightString(pw - m, ph - m - 0.45 * cm,
                          "[!] = stressed by the doctor")
        c.setStrokeColor(NAVY)
        c.setLineWidth(0.8)
        c.line(m, ph - m - 0.65 * cm, pw - m, ph - m - 0.65 * cm)
        c.setFont("Helvetica", 7.5)
        c.drawCentredString(pw / 2, 0.6 * cm, f"- {d.page} -")
        c.restoreState()

    doc.addPageTemplates([PageTemplate(
        "c", [Frame(m, m, colw, fh, id="l", **pad),
              Frame(m + colw + gap, m, colw, fh, id="r", **pad)],
        pagesize=A4, onPage=decorate)])

    h = ParagraphStyle("chh", fontName="Helvetica-Bold", fontSize=9.2,
                       leading=11, textColor=NAVY, spaceBefore=6,
                       spaceAfter=2, keepWithNext=1)
    pt = ParagraphStyle("chp", fontName="Helvetica", fontSize=8, leading=9.8,
                        leftIndent=9, firstLineIndent=-9, spaceAfter=1.4)
    th = ParagraphStyle("cht", fontName="Helvetica-Bold", fontSize=7.4,
                        leading=8.8, textColor=colors.white)
    tc = ParagraphStyle("chc", fontName="Helvetica", fontSize=7.4,
                        leading=8.8)
    story, count = [], 0
    for b in data["blocks"]:
        story.append(Paragraph(_fmt(b["heading"]), h))
        for p in b["points"]:
            mark = STAR if p["star"] else "&bull;&nbsp;"
            story.append(Paragraph(mark + _fmt_b(p["text"]), pt))
            count += 1
    for t in data.get("tables") or []:
        story.append(Paragraph(_fmt(t["title"]), h))
        n = len(t["columns"])
        first = 0.3 if n > 2 else 0.4
        widths = [colw * first] + [colw * (1 - first) / (n - 1)] * (n - 1)
        rows = [[Paragraph(_fmt(c), th) for c in t["columns"]]]
        for r in t["rows"]:
            rows.append([Paragraph(_fmt_b(x), tc) for x in r["cells"]])
        tb = Table(rows, colWidths=widths, repeatRows=1)
        tb.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2D6")),
            ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#E8EEF8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        story += [tb, Spacer(1, 4)]
    _build(doc, story)
    return count


def make_cheatsheet(name, lecs, out, status, ctx=None):
    res = cheat_for_subject(name, lecs, status, ctx=ctx)
    n = build_cheat_pdf(name, res, out)
    return (f"{name}: {len(lecs)} lecture(s), {n} points, "
            f"{len(res['tables'])} table(s)")


# ----------------------------------------------------------- /glossary
GLOSSARY_PROMPT = """You are a medical-school tutor. Below are exam notes
made from the lectures of ONE subject: {subject}. Make a GLOSSARY of the
medical terms in them: diseases, structures, organisms, drugs, tests, signs,
syndromes, processes and abbreviations.

Rules:
- Use ONLY the notes. No outside facts. English only, plain ASCII (write
  beta, alpha, ->, >=, +/-).
- "definition" = ONE short sentence (max 25 words) saying what the term IS
  or does, taken from what the notes say. For an abbreviation start with
  its full name.
- One entry per term (no duplicates). Skip ordinary words and a term the
  notes never explain.
- "lecture" = the NUMBER of the lecture where the term appears first.

NOTES:
{notes}

Return ONLY JSON:
{{"terms": [{{"term": str, "definition": str, "lecture": int}}]}}"""


def _validate_glossary(data):
    if not isinstance(data, dict):
        raise ValueError("Model did not return a JSON object")
    out = []
    for t in data.get("terms") or []:
        if not isinstance(t, dict):
            continue
        term = str(t.get("term", "")).strip()
        dfn = str(t.get("definition", "")).strip()
        try:
            lec = int(t.get("lecture"))
        except (TypeError, ValueError):
            lec = 0
        if term and term == term.lower():
            term = term[0].upper() + term[1:]     # apoptosis -> Apoptosis
        if term and dfn:
            out.append({"term": term[:80], "definition": dfn[:300],
                        "lecture": lec})
    if not out:
        raise ValueError("Model returned no usable terms")
    return {"terms": out}


def _parse_glossary(text):
    return _validate_glossary(_json_text(text))


def glossary_for_subject(subject, lecs, status=None, ctx=None):
    """Big subjects are sent in several parts; the terms are merged and
    sorted A-Z."""
    chunks, cur, size = [], [], 0
    for n, lec in lecs:
        txt = "\n".join(_study_lines(lec, n))
        if cur and size + len(txt) > GLOSSARY_CHUNK_CHARS:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(txt)
        size += len(txt)
    if cur:
        chunks.append(cur)
    seen, terms = set(), []
    for k, parts in enumerate(chunks, start=1):
        if status:
            status(f"{subject}: glossary (part {k}/{len(chunks)})...")
        prompt = GLOSSARY_PROMPT.format(subject=subject,
                                        notes="\n\n".join(parts))
        if ctx is not None:             # bulk: this chunk is a parked stage
            key = (f"gloss:{_safe(subject)}:"
                   f"{hashlib.sha1(prompt.encode()).hexdigest()[:12]}")
            res = ctx.stage_json(key, lambda p=prompt: _study_call(
                p, _parse_glossary, status))
        else:
            res = _study_call(prompt, _parse_glossary, status)
        for t in res["terms"]:
            key = re.sub(r"[^a-z0-9]+", "", t["term"].lower())
            if key and key not in seen:
                seen.add(key)
                terms.append(t)
    terms.sort(key=lambda t: re.sub(r"[^a-z0-9 ]+", "", t["term"].lower()))
    return terms


def build_glossary_pdf(subject, terms, path):
    title = _clean(f"{subject} - Glossary")
    pw, ph = A4
    m = 1.5 * cm
    doc = BaseDocTemplate(path, pagesize=A4, title=title, leftMargin=m,
                          rightMargin=m, topMargin=m, bottomMargin=m)

    def decorate(c, d):
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.grey)
        c.drawString(m, ph - 0.9 * cm, title[:110])
        c.drawCentredString(pw / 2, 0.7 * cm, f"- {d.page} -")
        c.restoreState()

    doc.addPageTemplates([PageTemplate(
        "g", [Frame(m, m, pw - 2 * m, ph - 2 * m, id="f")],
        pagesize=A4, onPage=decorate)])
    S = _styles()
    width = pw - 2 * m
    letter = ParagraphStyle("gl", fontName="Helvetica-Bold", fontSize=14,
                            leading=16, textColor=NAVY, spaceBefore=8,
                            spaceAfter=3, keepWithNext=1)
    tc = ParagraphStyle("gc", fontName="Helvetica", fontSize=9.2,
                        leading=11.2)
    tt = ParagraphStyle("gt", parent=tc, fontName="Helvetica-Bold",
                        textColor=NAVY)
    tl = ParagraphStyle("gn", parent=tc, fontSize=8, textColor=colors.grey)
    story = [Paragraph(_fmt(title), ParagraphStyle(
                 "gtitle", parent=S["title"], leading=24, spaceAfter=4)),
             Paragraph(f"{len(terms)} terms, A to Z. The grey number = the "
                       "lecture where the term appears.", S["legend"])]
    groups = {}
    for t in terms:
        ch = t["term"][:1].upper()
        groups.setdefault(ch if ch.isalpha() else "#", []).append(t)
    for ch in sorted(groups, key=lambda x: (x == "#", x)):
        story.append(Paragraph(ch, letter))
        rows = [[Paragraph(_fmt_b(t["term"]), tt),
                 Paragraph(_fmt_b(t["definition"]), tc),
                 Paragraph(f"L{t['lecture']}" if t["lecture"] else "", tl)]
                for t in groups[ch]]
        tb = Table(rows, colWidths=[width * 0.25, width * 0.68, width * 0.07])
        tb.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D1E2")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        story.append(tb)
    _build(doc, story)
    return len(terms)


def make_glossary(name, lecs, out, status, ctx=None):
    terms = glossary_for_subject(name, lecs, status, ctx=ctx)
    n = build_glossary_pdf(name, terms, out)
    return f"{name}: {len(lecs)} lecture(s), {n} terms"


# ----------------------------------------------------------------- /vs
VS_PROMPT = """You are a medical-school tutor. Compare {names} using ONLY the
notes below, which come from the student's own lectures.

The student typed the names from memory, so they may be loose: a different
wording, a short description, or a whole group / property instead of one exact
heading (e.g. "high infective dose" = the organisms the notes say need MANY
organisms to cause disease). Understand each name by MEANING and find what the
notes say about it. For a group or property, fill its column with what the
notes say about it, naming the members the notes give. If the notes say
nothing at all about one of the names, list that name in "missing".

Rules:
- ONE table. First column "Feature", then ONE column per thing compared, in
  this order: {names_cols}. 6 to 14 rows, each row a feature the notes
  really talk about (definition, cause, features, investigation, treatment,
  complication, numbers ...). A cell the notes do not cover = "-". Never
  invent a fact; no outside knowledge, even if you know the answer.
- English only, plain ASCII (write beta, alpha, ->, >=, +/-). Cells are
  telegraphic; use " & " between points.
- A row that contains something stressed by the doctor ([!]) gets
  "star": true.
- "tip": ONE short line to tell them apart fast (the single most decisive
  difference, or a mnemonic ONLY if it is in the notes).

NOTES:
{notes}

Return ONLY JSON:
{{"title": str, "columns": [str], "rows": [{{"cells": [str], "star": bool}}],
  "tip": str, "missing": [str]}}"""


def _split_vs(text) -> list:
    """'apoptosis | necrosis' / 'a vs b' / 'a, b, c' / 'a and b' -> terms."""
    text = (text or "").strip()
    parts = re.split(r"\s*(?:\||;|,|\u060c|\u061b|\bvs\.?(?=\s|$)|\bversus\b)\s*",
                     text, flags=re.I)
    parts = [p.strip(" .:-") for p in parts if p and p.strip(" .:-")]
    if len(parts) < 2:                   # "salmonella and shigella"
        parts = [p.strip(" .:-") for p in
                 re.split(r"\s+(?:and|&)\s+|\s+\u0648\s+", text, flags=re.I)
                 if p.strip(" .:-")]
    out = []
    for p in parts:
        if p.lower() not in [o.lower() for o in out]:
            out.append(p[:60])
    return out[:4]


_VS_STOP = {"the", "and", "for", "with", "from", "that", "this", "high",
            "low", "only", "lecture", "lectures", "type", "types", "causes",
            "disease", "diseases"}


def _vs_scope(text):
    """'a | b in microbiology lectures only' -> ('a | b', 'microbiology')."""
    t = (text or "").strip()
    for pat in (r"\s+(?:in|from)\s+(.+?)(?:\s+(?:lectures?|notes|subject))?\s+only\s*$",
                r"\s+(?:in|from)\s+(.+?)\s+(?:lectures?|notes|subject)\s*$",
                r"\s+(?:\u0641\u064a|\u0645\u0646)\s+(?:\u0645\u062d\u0627\u0636\u0631\u0627\u062a|\u0645\u0627\u062f\u0629)\s+(.+?)\s*$"):
        m = re.search(pat, t, re.I)
        if m:
            return t[:m.start()].strip(), m.group(1).strip()
    return t, ""


def _vs_stem(w):
    return w[:5] if len(w) > 5 else w.rstrip("s")


def _vs_matcher(term, level):
    """level 0 = exact phrase, 1 = most of the words (any ending),
    2 = any one meaningful word."""
    words = [w for w in re.findall(r"[a-z0-9]+", term.lower())
             if len(w) >= 3 and w not in _VS_STOP]
    if level == 0 or not words:
        pat = re.compile(re.escape(term), re.I)
        return lambda ln, toks: bool(pat.search(ln))
    stems = [_vs_stem(w) for w in words]
    need = 1 if level >= 2 else max(1, -(-len(stems) * 6 // 10))

    def f(ln, toks):
        got = sum(1 for st in stems if any(t.startswith(st) for t in toks))
        return got >= need
    return f


def _vs_scan(sessions, terms, levels):
    ms = [_vs_matcher(t, lv) for t, lv in zip(terms, levels)]
    hits = [0] * len(terms)
    out, size = [], 0
    for n, lec in sessions:
        if lec.get("name") == MISSED_NAME:
            continue
        lines = _study_lines(lec, n)
        keep, head, head_in, sec_hit = [], "", False, False
        for ln in lines[1:]:
            toks = set(re.findall(r"[a-z0-9]+", ln.lower()))
            if ln.startswith("-- "):
                head, head_in = ln, False
                sec_hit = False
                for i, m in enumerate(ms):
                    if m(ln, toks):
                        hits[i] += 1
                        sec_hit = True
                continue
            direct = [i for i, m in enumerate(ms) if m(ln, toks)]
            if direct or sec_hit:
                for i in direct:
                    hits[i] += 1
                if head and not head_in:
                    keep.append(head)
                    head_in = True
                keep.append(ln)
        if keep:
            block = "\n".join([lines[0]] + keep)
            if size + len(block) > VS_MAX_CHARS:
                break
            out.append(block)
            size += len(block)
    return "\n\n".join(out), hits


def _vs_notes(sessions, terms):
    """Lines of the student's lectures about the terms. Starts with the exact
    wording; a term that finds nothing is retried with looser matching
    (most words, then any word), so a half-remembered phrase still works.
    `sessions` = list of (lecture number, lecture). Returns (text, hits)."""
    levels = [0] * len(terms)
    text, hits = _vs_scan(sessions, terms, levels)
    for lv in (1, 2):
        if all(hits):
            break
        levels = [l if h else lv for l, h in zip(levels, hits)]
        text, hits = _vs_scan(sessions, terms, levels)
    return text, hits


def _parse_vs(text):
    d = _json_text(text)
    if not isinstance(d, dict):
        raise ValueError("Model did not return a JSON object")
    t = _validate_tables({"tables": [{
        "lecture": "", "title": d.get("title") or "Comparison",
        "columns": d.get("columns"), "rows": d.get("rows")}]})["tables"][0]
    miss = [str(x).strip()[:60] for x in (d.get("missing") or [])
            if str(x).strip()]
    return {"table": t, "tip": str(d.get("tip") or "").strip()[:300],
            "missing": miss}


def vs_compare(terms, notes, status=None):
    names = " vs ".join(terms)
    prompt = VS_PROMPT.format(names=names, names_cols=", ".join(terms),
                              notes=notes)
    if status:
        status(f"Comparing {names}...")
    return _study_call(prompt, _parse_vs, status)


ANKI_HOWTO = ("In Anki (2.1.55 or newer): File > Import, choose this "
              "file, press Import.")


def _anki_html(text) -> str:
    """Card text as safe HTML: **bold**, and several lines become a list."""
    esc = str(text or "").replace("&", "&amp;").replace("<", "&lt;") \
        .replace(">", "&gt;")
    esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc).replace("\t", " ")
    lines = [l.strip() for l in esc.splitlines() if l.strip()]
    if len(lines) < 2:
        return "".join(lines)
    mark = re.compile(r"^(?:[-*\u2022]\s+|\d{1,2}[.)]\s+)")
    head = ""
    if lines[0].endswith(":"):
        head, lines = f"<div>{lines[0]}</div>", lines[1:]
    tag = "ol" if all(re.match(r"\d{1,2}[.)]\s", l) for l in lines) else "ul"
    body = "".join(f"<li>{mark.sub('', l)}</li>" for l in lines)
    return f'{head}<{tag} style="display:inline-block;text-align:left">' \
           f'{body}</{tag}>'


def build_anki_file(sessions, path):
    """Text file with Anki import headers: a deck per subject and lecture,
    tags, and a fixed ID per card (importing again updates the card instead
    of copying it). Stressed questions come first. Returns the card count."""
    import csv

    def part(x, fallback):
        x = re.sub(r"\s+", " ", str(x or "").replace("::", " - ")).strip()
        return x[:80] or fallback

    def tag(x):
        return re.sub(r"\W+", "_", x).strip("_")[:40] or "x"

    def small(x):
        return f'<div style="font-size:70%;opacity:.6">{_anki_html(x)}</div>'

    rows, seen = [], set()
    for lec in sessions:
        d = lec.get("data") or {}
        title = part(d.get("title") or lec.get("name"), "Lecture")
        subject = part(lec.get("subject"), "Other")
        deck = f"Lectures::{subject}::{title}"
        base = f"{tag(subject)}::{tag(title)}"
        cards = []
        for sec in d.get("sections", []):
            head = str(sec.get("heading") or "").strip()
            for it in sec.get("items", []):
                cards.append((it.get("q"), it.get("a"), head,
                              bool(it.get("star")), ""))
        for m in d.get("mnemonics", []):
            if m.get("mnemonic") and m.get("meaning"):
                cards.append((
                    f"{m.get('topic') or title}: what does "
                    f"\"{m['mnemonic']}\" stand for?",
                    m["meaning"], "Mnemonic", False, " mnemonic"))
        cards.sort(key=lambda c: not c[3])          # stressed first
        for q, a, head, star, extra in cards:
            q, a = str(q or "").strip(), str(a or "").strip()
            key = " ".join(q.lower().split())
            if not q or not a or (deck, key) in seen:
                continue
            seen.add((deck, key))
            guid = hashlib.sha1(f"{lec.get('name')}|{key}".encode(
                "utf-8", "ignore")).hexdigest()[:20]
            front = (small(head or title) + f'<div dir="auto">'
                     + ("\u2b50 " if star else "") + _anki_html(q) + "</div>")
            back = (f'<div dir="auto">{_anki_html(a)}</div>'
                    + small(f"{subject} \u2022 {title}"))
            tags = base + (" important" if star else "") + extra
            rows.append([guid, deck, front, back, tags])
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("#separator:tab\n#html:true\n#notetype:Basic\n"
                "#guid column:1\n#deck column:2\n#tags column:5\n")
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows(rows)
    return len(rows)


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


# --------------------------------------------- recordings and slide images
AUDIO_EXT = {".mp3": "audio/mp3", ".m4a": "audio/mp4", ".wav": "audio/wav",
             ".aac": "audio/aac", ".ogg": "audio/ogg", ".oga": "audio/ogg",
             ".opus": "audio/ogg", ".flac": "audio/flac"}
IMAGE_EXT = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
             ".png": "image/png", ".webp": "image/webp",
             ".heic": "image/heic", ".heif": "image/heif"}
_MIME_BY_EXT = {**AUDIO_EXT, **IMAGE_EXT}
MAX_IMAGES = 30
AUDIO_TOO_BIG = (
    "Telegram does not let bots download a file over 20 MB. For a long "
    "recording:\n1) shrink it (speech needs little): ffmpeg -i in.m4a -ac 1 "
    "-c:a libopus -b:a 24k out.ogg  (about 11 MB per hour), or\n"
    "2) cut it into parts under 20 MB and send them TOGETHER as one album "
    "(up to 10 parts): I join them into one lecture.\n"
    "(The bot owner can lift this limit: see TELEGRAM_API_ID in the code.)")
MEDIA_MAX_BYTES = 19 * 1024 * 1024    # Gemini inline limit is ~20 MB

_MEDIA_NOTE = {
    "audio": (
        "SOURCE NOTE: instead of a PDF you get an AUDIO RECORDING of the "
        "lecture (Arabic, English or a mix). If there are several audio "
        "files ({n} in total) they are consecutive PARTS of the SAME lecture, "
        "in order: treat them as one continuous recording. "
        "There are no highlights and no "
        "pages. Whatever the doctor stresses, repeats, or says is important "
        "or 'will come in the exam' counts as a highlight (star=true). "
        "Questions the doctor dictates are star=true items. Set page to 0 "
        "for every item. Write everything in English. Ignore small talk, "
        "attendance and anything unrelated to the subject. Use ONLY what is "
        "said in the recording."),
    "images": (
        "SOURCE NOTE: instead of a PDF you get {n} IMAGE(S) (photos or "
        "screenshots of lecture slides, notes or the board), in order. "
        "Marked, underlined, highlighted, boxed or handwritten parts count "
        "as highlights (star=true). Set page to the image number (1 = the "
        "first image). Use ONLY what is visible in the images."),
}


def _media_prompt(kind, n, extra):
    prompt = _MEDIA_NOTE[kind].format(n=n) + "\n\n" + PROMPT
    if extra:
        prompt += ("\n\nExtra instructions from the student (follow them, "
                   "but keep all rules above):\n" + extra)
    return prompt


MEDIA_TIMEOUT = _env_int("MEDIA_TIMEOUT", 420)     # long recordings, seconds
MEDIA_TOTAL_MAX = 400 * 1024 * 1024    # sanity limit for all parts together
MAX_AUDIO_PARTS = 10                    # one Telegram album


# ---------------------------------------- big files through MTProto (optional)
# The Bot API lets a bot download 20 MB at most. The MTProto protocol (the one
# the Telegram apps use) allows 2 GB, and the SAME bot token can log in there
# with Telethon. Needs: pip install telethon, and TELEGRAM_API_ID +
# TELEGRAM_API_HASH (free, from my.telegram.org -> API development tools).
# Without them nothing changes: files over 20 MB are refused as before.
MT_API_ID = os.environ.get("TELEGRAM_API_ID", "").strip()
MT_API_HASH = os.environ.get("TELEGRAM_API_HASH", "").strip()
MT_MAX_MB = _env_int("MT_MAX_MB", 1000)   # biggest single file this way
_MT = {"client": None, "lock": None}


def mt_enabled() -> bool:
    """True when the API id/hash are set and Telethon is installed."""
    if not (MT_API_ID.isdigit() and MT_API_HASH):
        return False
    try:
        import telethon  # noqa: F401
        return True
    except Exception:
        return False


async def _mt_noop(event):
    pass


async def _mt_client(token):
    if _MT["lock"] is None:
        _MT["lock"] = asyncio.Lock()
    async with _MT["lock"]:
        c = _MT["client"]
        if c is not None and c.is_connected():
            return c
        from telethon import TelegramClient, events
        c = TelegramClient(os.path.join(_store_dir(), "mt_bot"),
                           int(MT_API_ID), MT_API_HASH)
        await c.start(bot_token=token)
        # Telethon only learns who a user is from updates it receives; this
        # handler makes it keep every user that writes to the bot.
        c.add_event_handler(_mt_noop, events.NewMessage(incoming=True))
        _MT["client"] = c
        return c


async def mt_download(token, chat_id, message_id, path, progress=None):
    """Download the file of one message (any size up to 2 GB)."""
    c = await _mt_client(token)
    msg = None
    for attempt in range(4):
        try:
            msg = await c.get_messages(chat_id, ids=message_id)
            break
        except ValueError:          # this user is not known to Telethon yet
            await asyncio.sleep(2)
    if not msg or not getattr(msg, "media", None):
        raise RuntimeError(
            "Could not find the file through MTProto. Send it again, or "
            "shrink it / cut it into parts under 20 MB.")
    await c.download_media(msg, file=path, progress_callback=progress)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError("The MTProto download produced no file.")


# ------------------------------------- big recordings: compress after download
# A recording that came through MTProto (over 20 MB) is shrunk with ffmpeg
# BEFORE it goes to Gemini: mono, 16 kHz, 24 kbps Opus = about 10 MB per hour
# of speech, with no real loss for transcription. This makes the upload to
# Gemini fast and the whole job cheaper. If ffmpeg is missing or fails, the
# original file is used as before (nothing breaks).
COMPRESS_TIMEOUT = _env_int("COMPRESS_TIMEOUT", 900)   # seconds


def _ffmpeg_exe():
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:                      # pip install imageio-ffmpeg = bundled binary
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


async def compress_audio(src, dst_base):
    """Shrink a recording for speech. Returns (new_path, old_bytes,
    new_bytes), or None when it could not be done / did not get smaller."""
    exe = _ffmpeg_exe()
    if not exe:
        logger.warning("ffmpeg not found: recording used as it is")
        return None
    old = os.path.getsize(src)
    # (extension, codec options). Opus first, MP3 as a fallback for builds
    # of ffmpeg that have no libopus.
    attempts = (
        (".ogg", ["-c:a", "libopus", "-b:a", "24k", "-application", "voip"]),
        (".mp3", ["-c:a", "libmp3lame", "-b:a", "32k"]),
    )
    for ext, codec in attempts:
        dst = dst_base + ext
        cmd = [exe, "-nostdin", "-y", "-v", "error", "-i", src, "-vn",
               "-map_metadata", "-1", "-ac", "1", "-ar", "16000", *codec,
               # same input -> same bytes, so the answer cache still hits
               "-fflags", "+bitexact", "-flags:a", "+bitexact", dst]
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE)
            _, err = await asyncio.wait_for(proc.communicate(),
                                            COMPRESS_TIMEOUT)
            ok = (proc.returncode == 0 and os.path.exists(dst)
                  and os.path.getsize(dst) > 0)
            if ok and os.path.getsize(dst) < old:
                return dst, old, os.path.getsize(dst)
            logger.warning("ffmpeg (%s) failed: %s", ext,
                           (err or b"")[-300:].decode("utf-8", "ignore"))
        except asyncio.CancelledError:
            if proc and proc.returncode is None:
                proc.kill()
            raise
        except Exception:
            if proc and proc.returncode is None:
                proc.kill()
            logger.warning("ffmpeg crashed", exc_info=True)
        if os.path.exists(dst):
            try:
                os.remove(dst)
            except OSError:
                pass
    return None


def audio_album_base(first_name, fallback) -> str:
    """Lecture name for a recording sent in parts: the first file name
    without its extension and without a trailing 'part 2' marker."""
    base = re.sub(r"\.\w+$", "", str(first_name or "")).strip()
    base = re.sub(r"[\s_\-]*(?:part|pt|\u062c\u0632\u0621)[\s_\-]*0*\d{1,2}$",
                  "", base, flags=re.I).strip()
    return base or fallback


def _content_fp(paths) -> str:
    """Fingerprint of the files' CONTENT (not their names): the same
    recording sent again gets the same value, whatever it is called."""
    h = hashlib.sha256()
    for p in paths:
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(fh.digest())
    return h.hexdigest()[:32]


def _media_key(paths, kind, extra, salt="") -> str:
    """Cache key. Files are hashed in chunks, so a 100 MB recording never
    has to sit in memory."""
    h = hashlib.sha256()
    for p in paths:
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(fh.digest())
    h.update((kind + "|" + extra + "|" + _MEDIA_NOTE.get(kind, "")
              + salt).encode())
    h.update(PROMPT.encode())
    return h.hexdigest()[:40]


def cache_has_media(paths, kind, extra="") -> bool:
    try:
        extra = (extra or "").strip()[:MAX_EXTRA_CHARS]
        return _cache_get(_media_key(paths, kind, extra)) is not None
    except Exception:
        return False


def _mime_of(path) -> str:
    return _MIME_BY_EXT.get(os.path.splitext(path)[1].lower(),
                            "application/octet-stream")


def _file_state(f) -> str:
    s = getattr(f, "state", None)
    name = getattr(s, "name", None) or str(s or "")
    return name.split(".")[-1].upper()


def _delete_uploaded(client, files):
    for f in files:
        try:
            client.files.delete(name=f.name)
        except Exception:
            logger.warning("Could not delete the uploaded file %s",
                           getattr(f, "name", "?"))


def _upload_media(client, paths, say=None):
    """Files API: for inputs over the 19 MB inline limit (a long recording
    or many pictures). Returns the uploaded files once they are ACTIVE."""
    uploaded = []
    try:
        for i, p in enumerate(paths, start=1):
            if say:
                say(f"Uploading to Gemini ({i}/{len(paths)})...")
            uploaded.append(client.files.upload(
                file=p, config={"mime_type": _mime_of(p)}))
        t0 = time.time()
        for i in range(len(uploaded)):
            while _file_state(uploaded[i]) not in ("ACTIVE", "", "NONE"):
                if _file_state(uploaded[i]) == "FAILED":
                    raise RuntimeError(
                        "Gemini could not process the uploaded file.")
                if time.time() - t0 > 300:
                    raise TimeoutError(
                        "Gemini took too long to process the upload.")
                time.sleep(3)
                uploaded[i] = client.files.get(name=uploaded[i].name)
        return uploaded
    except Exception:
        _delete_uploaded(client, uploaded)
        raise


def extract_media(paths, kind, extra="", status=None, refresh=False) -> dict:
    """Questions JSON from a lecture recording (one file or several parts)
    or from slide images. Up to 19 MB goes inline; more is uploaded with
    the Gemini Files API (and deleted afterwards)."""
    def say(text):
        if status:
            try:
                status(text)
            except Exception:
                pass

    total = sum(os.path.getsize(p) for p in paths)
    if total > MEDIA_TOTAL_MAX:
        raise ValueError(f"The files are too big ({total // 1048576} MB). "
                         f"The limit is {MEDIA_TOTAL_MAX // 1048576} MB.")
    extra = (extra or "").strip()[:MAX_EXTRA_CHARS]
    key = _media_key(paths, kind, extra)
    cached = None if refresh else _cache_get(key)
    if cached:
        say("Found this in cache, building the PDF...")
        return cached
    with _single_flight(key):
        cached = None if refresh else _cache_get(key)
        if cached:
            return cached
        big = total > MEDIA_MAX_BYTES
        slow = big or kind == "audio"
        client = _get_client(MEDIA_TIMEOUT if slow else None)
        uploaded = []
        try:
            if big:
                uploaded = _upload_media(client, paths, say)
                parts = [types.Part.from_uri(file_uri=f.uri,
                                             mime_type=f.mime_type)
                         for f in uploaded]
            else:
                parts = []
                for p in paths:
                    with open(p, "rb") as fh:
                        parts.append(types.Part.from_bytes(
                            data=fh.read(), mime_type=_mime_of(p)))
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                max_output_tokens=MAX_OUTPUT_TOKENS)
            data = _run_models(
                client, parts + [_media_prompt(kind, len(paths), extra)],
                config, _parse_json, say, think=True,
                timeout=MEDIA_TIMEOUT if slow else None)
        finally:
            _delete_uploaded(client, uploaded)
        _cache_put(key, data)
        say("Gemini answered, building the PDF...")
        return data


# ------------------------------------------- recordings: transcript + focus
TRANSCRIPT_MAX_TOKENS = _env_int("TRANSCRIPT_MAX_TOKENS", 40000)

# Long recordings: the questions, transcript and notebook calls each send the
# whole audio, so together they can pass Gemini's tokens-per-minute limit
# (429). For a recording longer than STAGGER_AFTER_MIN the calls run one
# after the other (questions, transcript, notebook), with STAGGER_DELAY_SEC
# between them. The length is estimated from the file size AFTER
# compression: speech is stored at 24 kbps Opus = about 3000 bytes per
# second (about 10.8 MB/hour).
AUDIO_BYTES_PER_SEC = _env_int("AUDIO_BYTES_PER_SEC", 3000)
STAGGER_AFTER_MIN = _env_int("STAGGER_AFTER_MIN", 40)    # minutes
STAGGER_DELAY_SEC = _env_int("STAGGER_DELAY_SEC", 60)    # seconds


def _audio_minutes(total_bytes) -> float:
    """Estimated recording length (minutes) from its compressed size."""
    return total_bytes / AUDIO_BYTES_PER_SEC / 60.0

TRANSCRIPT_PROMPT = """You are a careful note-taker for a medical student. You
get the AUDIO RECORDING of a lecture (Arabic, English or a mix). Several files
are consecutive PARTS of the SAME lecture, in order.

Task 1 - TRANSCRIPT. Write a clean and COMPLETE transcript of what the doctor
teaches, __LANG1__
- Do NOT summarise. Keep every explanation, definition, example, case,
  number, name, drug, dose, mnemonic and remark, in the order they were said.
- __LANG2__
- Remove only filler words, stutters, a sentence repeated word for word,
  greetings, attendance, jokes and talk unrelated to the subject.
- Split it into topic sections, each with a short heading. Inside a section
  use normal paragraphs separated by a blank line.
- Wrap every sentence or phrase the doctor STRESSED in double square brackets,
  like [[this is important]]: things said to be important, repeated on
  purpose, dictated, "write this", "this will come in the exam", "don't
  forget". Do not wrap more than about 15% of the text.
- A word you cannot understand: write (unclear). Never invent content.
- "time" = approximate start of the section as MM:SS (H:MM:SS if over an
  hour). With several files write P2 MM:SS = part 2.

Task 2 - EMPHASIZED POINTS. List EVERYTHING the doctor stressed, repeated,
called important, said will come in the exam, or dictated as a question.
- One telegraphic line per point ("point") __LANG3__, plus a very short
  reason ("why"), e.g. "said it will come in the exam", "repeated 3 times",
  "dictated a question". Follow the order of the lecture.
- If nothing was stressed, return an empty list.

__ASCII__ Use ONLY the recording.
Return ONLY JSON ("title" is always a short English title):
{"title": str,
 "transcript": [{"heading": str, "time": str, "text": str}],
 "emphasized": [{"point": str, "why": str}]}"""


def transcript_lang() -> str:
    """'ar' = the transcript keeps the doctor's Arabic (needs an Arabic font,
    see arabic_fonts). 'en' = everything translated to English.
    TRANSCRIPT_LANG=en|ar overrides; the default is ar when a font exists."""
    want = os.environ.get("TRANSCRIPT_LANG", "").strip().lower()
    if want == "en":
        return "en"
    if want == "ar" and not arabic_fonts():
        logger.warning("TRANSCRIPT_LANG=ar but no Arabic font: using English")
    return "ar" if arabic_fonts() else "en"


def _transcript_prompt(lang) -> str:
    if lang == "ar":
        parts = {
            "__LANG1__": "in the language the doctor spoke.",
            "__LANG2__": ("Arabic speech stays ARABIC: write it as clear, "
                          "simple Arabic (turn the Egyptian dialect into "
                          "easy standard Arabic, same meaning), with no "
                          "tashkeel. English words and ALL medical terms, "
                          "drug names and abbreviations stay in English "
                          "letters inside the Arabic sentence. Do not "
                          "translate English speech into Arabic."),
            "__LANG3__": "in the doctor's language (Arabic or English)",
            "__ASCII__": ("English words: plain ASCII only (write beta, "
                          "alpha, ->, >=, +/-)."),
        }
    else:
        parts = {
            "__LANG1__": "in English.",
            "__LANG2__": ("Arabic speech is translated into clear English; "
                          "medical terms stay in English."),
            "__LANG3__": "in English",
            "__ASCII__": ("Plain ASCII only (write beta, alpha, ->, >=, "
                          "+/-)."),
        }
    text = TRANSCRIPT_PROMPT
    for k, v in parts.items():
        text = text.replace(k, v)
    return text


def _parse_transcript(text) -> dict:
    txt = (text or "").strip()
    txt = re.sub(r"^```(?:json)?", "", txt).strip()
    txt = re.sub(r"```$", "", txt).strip()
    data = json.loads(txt)
    if not isinstance(data, dict):
        raise ValueError("Model did not return a JSON object")
    tr = _clean_transcript(data.get("transcript"))
    if not tr:
        raise ValueError("Model returned no transcript")
    return {"title": str(data.get("title") or "").strip(),
            "transcript": tr,
            "emphasized": _clean_emphasized(data.get("emphasized"))}


def _audio_keys(paths, extra, lang=None):
    """(extra, questions key, transcript key, notebook key or None)."""
    extra = (extra or "").strip()[:MAX_EXTRA_CHARS]
    lang = lang or transcript_lang()
    prompt = _transcript_prompt(lang)
    nkey = (_media_key(paths, "audio-notebook-text", extra,
                       _notebook_text_prompt(lang)) if NOTEBOOK_ON else None)
    return (extra, _media_key(paths, "audio", extra),
            _media_key(paths, "audio-transcript", extra, prompt), nkey)


def cache_has_audio(paths, extra="") -> bool:
    try:
        _, qkey, tkey, nkey = _audio_keys(paths, extra)
        return (_cache_get(qkey) is not None
                and _cache_get(tkey) is not None
                and (nkey is None or _cache_get(nkey) is not None))
    except Exception:
        return False


def _merge_audio(q, t, n=None) -> dict:
    d = dict(q)
    d["transcript"] = t["transcript"]
    d["emphasized"] = t["emphasized"]
    if t.get("title") and d.get("title") in ("", "Essay Questions"):
        d["title"] = t["title"]
    if n:                       # study notebook + drawings (not saved)
        d["notebook"] = n
    return d


def extract_audio(paths, extra="", status=None, refresh=False) -> dict:
    """Recording -> transcript + the doctor's focus points + essay questions
    (+ the study notebook and drawings). Questions and transcript listen to
    the audio: side by side for short recordings, one after the other with a
    pause for long ones (see STAGGER_AFTER_MIN), to stay under the 429
    limit. The notebook is built from the transcript TEXT afterwards. Each is cached on
    its own, so a retry only repeats the one that failed. The notebook call
    is optional: if it fails, the rest works."""
    def say(text):
        if status:
            try:
                status(text)
            except Exception:
                pass

    total = sum(os.path.getsize(p) for p in paths)
    if total > MEDIA_TOTAL_MAX:
        raise ValueError(f"The files are too big ({total // 1048576} MB). "
                         f"The limit is {MEDIA_TOTAL_MAX // 1048576} MB.")
    lang = transcript_lang()
    extra, qkey, tkey, nkey = _audio_keys(paths, extra, lang)

    def cached():
        if refresh:
            return None, None, None
        return (_cache_get(qkey), _cache_get(tkey),
                _cache_get(nkey) if nkey else None)

    def complete(q, t, n):
        return bool(q and t and (n or nkey is None))

    q, t, n = cached()
    if complete(q, t, n):
        say("Found this in cache, building the PDF...")
        return _merge_audio(q, t, n)
    with _single_flight(qkey):
        q, t, n = cached()
        if complete(q, t, n):
            return _merge_audio(q, t, n)
        big = total > MEDIA_MAX_BYTES
        client = _get_client(MEDIA_TIMEOUT)
        uploaded = []
        try:
            parts = []
            if not (q and t):         # only the notebook is missing: it
                if big:               # reads the saved transcript, no audio
                    uploaded = _upload_media(client, paths, say)
                    parts = [types.Part.from_uri(file_uri=f.uri,
                                                 mime_type=f.mime_type)
                             for f in uploaded]
                else:
                    for p in paths:
                        with open(p, "rb") as fh:
                            parts.append(types.Part.from_bytes(
                                data=fh.read(), mime_type=_mime_of(p)))

            def run_q():
                cfg = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    max_output_tokens=MAX_OUTPUT_TOKENS)
                data = _run_models(
                    client, parts + [_media_prompt("audio", len(paths),
                                                   extra)],
                    cfg, _parse_json, lambda s: say("Questions: " + s),
                    think=True, timeout=MEDIA_TIMEOUT)
                _cache_put(qkey, data)
                return data

            def run_t():
                prompt = (f"SOURCE NOTE: {len(paths)} audio file(s).\n\n"
                          + _transcript_prompt(lang))
                if extra:
                    prompt += ("\n\nExtra instructions from the student "
                               "(follow them, but keep all rules above):\n"
                               + extra)
                cfg = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    max_output_tokens=TRANSCRIPT_MAX_TOKENS)
                data = _run_models(
                    client, parts + [prompt], cfg, _parse_transcript,
                    lambda s: say("Transcript: " + s),
                    think=True, timeout=MEDIA_TIMEOUT)
                _cache_put(tkey, data)
                return data

            def run_n(tdata):
                """Study notebook + drawings, built from the TRANSCRIPT
                text (no audio, far fewer tokens). Never raises: on any
                problem (also a deadline) the normal PDF is still
                delivered."""
                prompt = _notebook_text_prompt(lang)
                if extra:
                    prompt += ("\n\nExtra instructions from the student "
                               "(follow them, but keep all rules above):\n"
                               + extra)
                prompt += "\n\n" + _transcript_text(tdata)
                cfg = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    max_output_tokens=NOTEBOOK_MAX_TOKENS)
                try:
                    data = _call_with_deadline(
                        lambda: _run_models(
                            client, [prompt], cfg, _parse_notebook,
                            lambda s: say("Notebook: " + s),
                            think=True, timeout=MEDIA_TIMEOUT),
                        NOTEBOOK_DEADLINE)
                except Exception as e:
                    logger.warning("Notebook call failed, the normal PDF "
                                   "is still built: %s", e)
                    say("The notebook could not be built. You still get "
                        "the normal PDF.")
                    return None
                _cache_put(nkey, data)
                return data

            minutes = _audio_minutes(total)
            if minutes > STAGGER_AFTER_MIN:
                # long recording: one call at a time, with a pause between
                logger.info("Long recording (~%.0f min): staggered calls",
                            minutes)
                todo = []
                if not q:
                    todo.append("q")
                if not t:
                    todo.append("t")
                if not (n or nkey is None):
                    todo.append("n")
                if todo:
                    say(f"Long recording (~{minutes:.0f} min): the calls "
                        "run one after the other.")
                for i, step in enumerate(todo):
                    if i and step != "n":   # audio call after an audio call
                        # (the notebook is text only: no pause before it)
                        for left in range(STAGGER_DELAY_SEC, 0, -5):
                            say(f"Waiting {left}s before the next call "
                                "(avoids the rate limit)...")
                            time.sleep(min(5, left))
                    if step == "q":
                        q = run_q()
                    elif step == "t":
                        t = run_t()
                    else:
                        n = run_n(t)
            else:
                # leaving the "with" waits for ALL calls, so the uploaded
                # files are deleted only when none of them still needs them
                with ThreadPoolExecutor(max_workers=3) as pool:
                    fq = None if q else pool.submit(run_q)
                    ft = None if t else pool.submit(run_t)
                    if ft:
                        t = ft.result()
                    # the notebook needs the transcript, so it starts as
                    # soon as that is ready (the questions may still run)
                    fn = (None if (n or nkey is None)
                          else pool.submit(run_n, t))
                    if fq:
                        q = fq.result()
                    if fn:
                        n = fn.result()
        finally:
            _delete_uploaded(client, uploaded)
        say("Gemini answered, building the PDF...")
        return _merge_audio(q, t, n)


# ------------------------------------- recordings: study notebook + drawings
# A 3rd Gemini call (it runs side by side with the questions and the
# transcript calls) listens to the recording and builds:
#   * a STUDY NOTEBOOK: what was said, with a tag for HOW it was said
#     (stressed / "will come in the exam" / repeated / skipped / unclear),
#     a time for every block, the 8 key points, what the doctor ignored and
#     review questions;
#   * DRAWINGS: flow-chart style diagrams of the big mechanisms.
# build_notebook_pdf() prints both in ONE PDF: part 1 = notebook (portrait,
# ruled paper), part 2 = drawings (landscape). Pages are linked: every
# notebook section has a link to its drawing and every drawing links back.
# Switch it off with NOTEBOOK_PDF=0. It never breaks the normal PDF: if this
# call fails or is too slow the normal transcript PDF is still sent.
NOTEBOOK_ON = os.environ.get("NOTEBOOK_PDF", "1").strip().lower() not in (
    "0", "off", "no", "false")
NOTEBOOK_MAX_TOKENS = _env_int("NOTEBOOK_MAX_TOKENS", 30000)
NOTEBOOK_DEADLINE = _env_int("NOTEBOOK_DEADLINE", 600)   # seconds, real time
NB_TAGS = ("stress", "exam", "repeat", "skip", "unclear", "plain")
NB_COLORS = ("blue", "red", "orange", "green", "yellow")

NOTEBOOK_PROMPT = """You are a study buddy for a medical student. You get the
AUDIO RECORDING of a lecture (Arabic, English or a mix). Several files are
consecutive PARTS of the SAME lecture, in order.

Build a STUDY NOTEBOOK that shows not only WHAT the doctor said but HOW:
where the doctor stressed, repeated, dictated, skipped or was unclear. Add
DIAGRAMS for the big mechanisms. Listen to the voice: loudness, pauses,
repetition, speed, "write this", "this is for the exam".

TAGS (one per block, the strongest one):
- "stress": the doctor stopped on it, said it with emphasis, as if important.
- "exam": the doctor said openly it may come in the exam, dictated a
  question, or asked it to the class.
- "repeat": the doctor came back to it more than once.
- "skip": the doctor said it is not important / not for you, or rushed it.
- "unclear": the audio is not clear here; the student must check the slide.
- "plain": normal teaching, no special signal.
Never invent a signal. If you are not sure use "plain".

Language: __LANG__

Parts:
1. "top": the 8 most important things to know before starting (a summary;
   fewer only if the lecture is very short). Each {"text", "time"}.
2. "sections": in the order of the lecture. Each has a short ENGLISH
   "heading", "blocks" and optionally one "table" (use it when the doctor
   compared things: headers max 5, rows max 8, short cells, else null).
   - A block = {"tag", "time", "text"}. text = 1 to 3 sentences. Put the key
     terms in **double asterisks**. Cover EVERYTHING the doctor taught, do
     not drop content (plain blocks are fine).
   - "time" = "MM:SS" or "MM:SS - MM:SS" (H:MM:SS if over an hour). With
     several files write P2 MM:SS = part 2.
3. "ignored": what the doctor skipped, ignored or said is not important:
   [{"topic", "said", "time"}] (empty list if nothing).
4. "review": 6 to 12 review questions built ONLY on what was stressed or
   tagged "exam": [{"q", "a"}], the answer short.
5. "diagrams": one diagram for every big mechanism / classification /
   comparison / algorithm worth drawing (4 to 10 in total). Each:
   {"title": short ENGLISH title, "subtitle": one line, "section": number of
   the section it belongs to (1 = first section), "tag": one of the tags,
   "time": as above, "columns": 1 to 4 columns, each {"title", "color",
   "steps"} where color is blue|red|orange|green|yellow and steps are 2 to 5
   short boxes read from top to bottom (max 12 words each), "takeaway": one
   line the student must remember}.

__ASCII__ Use ONLY the recording. Never invent content.
Return ONLY JSON ("title" is always a short English title):
{"title": str,
 "top": [{"text": str, "time": str}],
 "sections": [{"heading": str,
               "blocks": [{"tag": str, "time": str, "text": str}],
               "table": {"headers": [str], "rows": [[str]]}}],
 "ignored": [{"topic": str, "said": str, "time": str}],
 "review": [{"q": str, "a": str}],
 "diagrams": [{"title": str, "subtitle": str, "section": int, "tag": str,
               "time": str,
               "columns": [{"title": str, "color": str, "steps": [str]}],
               "takeaway": str}]}"""


# Language of the STUDY NOTEBOOK (recording and PDF versions), separate from
# the transcript's TRANSCRIPT_LANG. Default "en": the whole notebook is
# English (summary, blocks, tables, questions, drawings and the page's own
# labels). NOTEBOOK_LANG=ar brings back the Arabic notebook (it still needs
# an Arabic font and TRANSCRIPT_LANG not set to en).
NOTEBOOK_LANG = os.environ.get("NOTEBOOK_LANG", "en").strip().lower()


def _nb_lang(lang) -> str:
    return lang if NOTEBOOK_LANG == "ar" else "en"


def _notebook_prompt(lang) -> str:
    lang = _nb_lang(lang)
    if lang == "ar":
        parts = {
            "__LANG__": ("write the notes in SIMPLE ARABIC, the way a friend "
                         "explains it (easy Egyptian wording is fine), no "
                         "tashkeel. English words and ALL medical terms, drug "
                         "names and abbreviations stay in English letters "
                         "inside the Arabic sentence. Do not translate "
                         "English speech into Arabic. Headings and diagram "
                         "titles stay in English."),
            "__ASCII__": ("English words: plain ASCII only (write beta, "
                          "alpha, ->, >=, +/-)."),
        }
    else:
        parts = {
            "__LANG__": ("write everything in clear English. Arabic speech "
                         "is translated; medical terms stay in English."),
            "__ASCII__": "Plain ASCII only (write beta, alpha, ->, >=, +/-).",
        }
    text = NOTEBOOK_PROMPT
    for k, v in parts.items():
        text = text.replace(k, v)
    return text


# The notebook is built from the TRANSCRIPT text, not from the audio again:
# the audio costs about 115k input tokens per hour, the transcript only a
# small part of that. The transcript already carries the signals: [[ ]] =
# stressed, the emphasized-points list (with the reason), "(unclear)".
_NB_TEXT_SWAPS = (
    ("You get the\nAUDIO RECORDING of a lecture (Arabic, English or a mix). "
     "Several files are\nconsecutive PARTS of the SAME lecture, in order.",
     "You get the\nTRANSCRIPT of a lecture (Arabic, English or a mix), already "
     "cleaned, split\ninto topic sections with their approximate start time "
     "(P2 = part 2 of the\nrecording), plus the list of EMPHASIZED POINTS."),
    ("Listen to the voice: loudness, pauses,\nrepetition, speed, \"write "
     "this\", \"this is for the exam\".",
     "Read the\nsignals in the text: a phrase in [[double brackets]] was "
     "stressed by the doctor;\nthe EMPHASIZED POINTS list says what was "
     "stressed / repeated / said to be for\nthe exam / dictated (and why); "
     "(unclear) marks an unclear place; remarks like\n\"this is not "
     "important\" are kept in the text. You only know the START time of "
     "each\nsection: give its blocks that time (or a later one only if the "
     "text says it). Never\ninvent a time or a signal."),
    ("Use ONLY the recording. Never invent content.",
     "Use ONLY the transcript. Never invent content."),
)


def _notebook_text_prompt(lang) -> str:
    text = _notebook_prompt(lang)
    for old, new in _NB_TEXT_SWAPS:
        text = text.replace(old, new)
    return text


def _transcript_text(t) -> str:
    """The saved transcript + emphasized points as plain text for the
    notebook call."""
    out = ["TRANSCRIPT ([[ ]] = stressed by the doctor):"]
    for sec in (t or {}).get("transcript") or []:
        out.append("\n## %s [%s]\n%s" % (sec.get("heading", ""),
                                         sec.get("time", ""),
                                         sec.get("text", "")))
    em = (t or {}).get("emphasized") or []
    if em:
        out.append("\nEMPHASIZED POINTS (what the doctor stressed, and why):")
        for e in em:
            out.append("- %s (%s)" % (e.get("point", ""), e.get("why", "")))
    return "\n".join(out)


def _nb_str(x, n) -> str:
    return str(x if x is not None else "").strip()[:n]


def _clean_notebook(raw) -> dict:
    """Model answer -> safe dict. Empty things are dropped; a notebook
    without any section is rejected (the next model is tried)."""
    if not isinstance(raw, dict):
        raise ValueError("Model did not return a JSON object")

    def tag(v):
        v = str(v or "").strip().lower()
        return v if v in NB_TAGS else "plain"

    sections = []
    for sec in raw.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        blocks = []
        for b in sec.get("blocks") or []:
            if isinstance(b, str):
                b = {"text": b}
            if not isinstance(b, dict):
                continue
            text = _nb_str(b.get("text"), 1500)
            if text:
                blk = {"tag": tag(b.get("tag")),
                       "time": _nb_str(b.get("time"), 30),
                       "text": text}
                doc_say = _nb_str(b.get("doctor"), 400)
                if doc_say:                  # /slides: what the doctor said
                    blk["doctor"] = doc_say
                blocks.append(blk)
        table = None
        tb = sec.get("table")
        if isinstance(tb, dict):
            heads = [_nb_str(h, 60) for h in (tb.get("headers") or [])][:5]
            rows = []
            for r in tb.get("rows") or []:
                if heads and isinstance(r, (list, tuple)):
                    cells = [_nb_str(c, 200) for c in r][:len(heads)]
                    cells += [""] * (len(heads) - len(cells))
                    if any(cells):
                        rows.append(cells)
            if heads and rows:
                table = {"headers": heads, "rows": rows[:10]}
        if blocks or table:
            sections.append({"heading": _nb_str(sec.get("heading"), 120),
                             "blocks": blocks, "table": table})
    if not sections:
        raise ValueError("Model returned no notebook sections")

    top = []
    for t in raw.get("top") or []:
        if isinstance(t, str):
            t = {"text": t}
        if isinstance(t, dict) and _nb_str(t.get("text"), 600):
            top.append({"text": _nb_str(t.get("text"), 600),
                        "time": _nb_str(t.get("time"), 30)})
    ignored = []
    for g in raw.get("ignored") or []:
        if isinstance(g, dict) and _nb_str(g.get("topic"), 200):
            ignored.append({"topic": _nb_str(g.get("topic"), 200),
                            "said": _nb_str(g.get("said"), 300),
                            "time": _nb_str(g.get("time"), 30)})
    review = []
    for r in raw.get("review") or []:
        if (isinstance(r, dict) and _nb_str(r.get("q"), 400)
                and _nb_str(r.get("a"), 600)):
            review.append({"q": _nb_str(r.get("q"), 400),
                           "a": _nb_str(r.get("a"), 600)})
    diagrams = []
    for d in raw.get("diagrams") or []:
        if not isinstance(d, dict):
            continue
        cols = []
        for c in d.get("columns") or []:
            if not isinstance(c, dict):
                continue
            steps = [_nb_str(s, 140) for s in (c.get("steps") or [])]
            steps = [s for s in steps if s][:5]
            ctitle = _nb_str(c.get("title"), 80)
            if ctitle or steps:
                color = str(c.get("color") or "").strip().lower()
                cols.append({"title": ctitle, "steps": steps,
                             "color": color if color in NB_COLORS
                             else "blue"})
        if not cols:
            continue
        si = d.get("section")
        si = int(si) if str(si).isdigit() and \
            1 <= int(si) <= len(sections) else None
        diagrams.append({"title": _nb_str(d.get("title"), 80),
                         "subtitle": _nb_str(d.get("subtitle"), 200),
                         "section": si, "tag": tag(d.get("tag")),
                         "time": _nb_str(d.get("time"), 30),
                         "columns": cols[:4],
                         "takeaway": _nb_str(d.get("takeaway"), 240)})
    return {"title": _nb_str(raw.get("title"), 120), "top": top[:8],
            "sections": sections[:40], "ignored": ignored[:12],
            "review": review[:12], "diagrams": diagrams[:10]}


def _parse_notebook(text) -> dict:
    txt = (text or "").strip()
    txt = re.sub(r"^```(?:json)?", "", txt).strip()
    txt = re.sub(r"```$", "", txt).strip()
    return _clean_notebook(json.loads(txt))


# ---------------------------------------- notebook from a lecture PDF
# /notebook: the same Study Notebook + Drawings, built from a lecture PDF
# instead of a recording. Same JSON, same builder; only the wording of the
# prompt changes: the signals are the marks in the file (highlights, bold,
# boxes, stars, "exam" labels, "not required" parts) and "time" = the page.
NOTEBOOK_ARM_SEC = _env_int("NOTEBOOK_ARM_SEC", 30)    # /notebook window, seconds
_NB_PDF_SWAPS = (
    ("You get the\nAUDIO RECORDING of a lecture (Arabic, English or a mix). "
     "Several files are\nconsecutive PARTS of the SAME lecture, in order.",
     "You get a lecture as a PDF (slides or notes; Arabic, English or a\n"
     "mix), maybe with the student's own highlights, underlines, boxes and\n"
     "handwritten notes."),
    ("Build a STUDY NOTEBOOK that shows not only WHAT the doctor said but "
     "HOW:\nwhere the doctor stressed, repeated, dictated, skipped or was "
     "unclear. Add\nDIAGRAMS for the big mechanisms. Listen to the voice: "
     "loudness, pauses,\nrepetition, speed, \"write this\", \"this is for "
     "the exam\".",
     "Build a STUDY NOTEBOOK that shows not only WHAT the lecture says but "
     "what\nMATTERS: what is highlighted or marked, what is said to be an "
     "exam point, what\ncomes back, what can be skipped. Add DIAGRAMS for "
     "the big mechanisms. Read the\nsignals in the file: highlights, "
     "underlines, bold or boxed text, stars, red text,\n\"important\" / "
     "\"exam\" / \"MCQ\" labels, handwritten notes, repetition, and "
     "\"not required\" or\ncrossed-out parts."),
    ('- "stress": the doctor stopped on it, said it with emphasis, as if '
     'important.',
     '- "stress": highlighted, underlined, bold, boxed, starred or in red: '
     'marked as important.'),
    ('- "exam": the doctor said openly it may come in the exam, dictated a\n'
     '  question, or asked it to the class.',
     '- "exam": the file says it is for the exam, or it is an exam-style / '
     'past\n  question.'),
    ('- "repeat": the doctor came back to it more than once.',
     '- "repeat": the same point appears in more than one place.'),
    ('- "skip": the doctor said it is not important / not for you, or rushed '
     'it.',
     '- "skip": marked not required / for reading only / crossed out.'),
    ('- "unclear": the audio is not clear here; the student must check the '
     'slide.',
     '- "unclear": hard to read here (blurry, cut off); the student must '
     'check the original.'),
    ('- "plain": normal teaching, no special signal.',
     '- "plain": normal content, no special mark.'),
    ('(use it when the doctor\n   compared things',
     '(use it when the lecture\n   compares things'),
    ('Cover EVERYTHING the doctor taught, do',
     'Cover EVERYTHING the lecture teaches, do'),
    ('"time" = "MM:SS" or "MM:SS - MM:SS" (H:MM:SS if over an hour). With\n'
     '     several files write P2 MM:SS = part 2.',
     '"time" = the page or slide number, like "p. 5" or "p. 5-7".'),
    ('what the doctor skipped, ignored or said is not important:',
     'what the file marks as not required, for reading only or crossed out:'),
    ('built ONLY on what was stressed or\n   tagged "exam": [{"q", "a"}], the '
     'answer short.',
     'built first on what is marked or\n   tagged "exam", then on the core '
     'content: [{"q", "a"}], the answer short.'),
    ('Use ONLY the recording. Never invent content.',
     'Use ONLY the PDF. Never invent content.'),
)


def _notebook_pdf_prompt(lang) -> str:
    """Notebook prompt for a lecture PDF. Language: the WHOLE notebook
    (summary at the start, blocks, tables, review questions, drawings) is
    written in the language of the lecture, so an English lecture gives a
    fully ENGLISH notebook. Only the labels the page itself prints (titles
    like the summary heading, the tag names) follow the Arabic setting."""
    text = NOTEBOOK_PROMPT
    for old, new in _NB_PDF_SWAPS:
        text = text.replace(old, new)
    if _nb_lang(lang) != "ar":                 # default: all English
        parts = {
            "__LANG__": ("write EVERYTHING (the \"top\" summary, section "
                         "blocks, tables, \"ignored\", review questions, "
                         "diagram titles and steps) in clear ENGLISH. An "
                         "Arabic lecture is translated; medical terms stay "
                         "in English."),
            "__ASCII__": "Plain ASCII only (write beta, alpha, ->, >=, +/-).",
        }
        for k, v in parts.items():
            text = text.replace(k, v)
        return text
    parts = {
        "__LANG__": (
            "write EVERYTHING (the \"top\" summary, section blocks, "
            "tables, \"ignored\", review questions, diagram titles and "
            "steps) in the language of the lecture. An English lecture "
            "gives a fully ENGLISH notebook: never translate English into "
            "Arabic. If the lecture itself is in Arabic, write simple "
            "Arabic and keep English words and ALL medical terms, drug "
            "names and abbreviations in English letters."),
        "__ASCII__": ("English words: plain ASCII only (write beta, alpha, "
                      "->, >=, +/-)."),
    }
    for k, v in parts.items():
        text = text.replace(k, v)
    return text


def _nbpdf_key(raw: bytes, extra: str, lang) -> str:
    return hashlib.sha256(raw + extra.encode() + b"|notebook-pdf|"
                          + _notebook_pdf_prompt(lang).encode()
                          ).hexdigest()[:40]


def cache_has_nbpdf(pdf_path, extra="") -> bool:
    try:
        with open(pdf_path, "rb") as f:
            raw = f.read()
        key = _nbpdf_key(raw, (extra or "").strip()[:MAX_EXTRA_CHARS],
                         transcript_lang())
        return _cache_get(key) is not None
    except Exception:
        return False


def extract_notebook_pdf(pdf_path, extra="", status=None,
                         refresh=False) -> dict:
    """Lecture PDF -> the notebook JSON (cached like everything else)."""
    def say(text):
        if status:
            try:
                status(text)
            except Exception:
                pass

    with open(pdf_path, "rb") as f:
        raw = f.read()
    extra = (extra or "").strip()[:MAX_EXTRA_CHARS]
    lang = transcript_lang()
    key = _nbpdf_key(raw, extra, lang)
    cached = None if refresh else _cache_get(key)
    if cached:
        say("Found this file in cache, building the notebook...")
        return cached
    with _single_flight(key):
        cached = None if refresh else _cache_get(key)
        if cached:
            return cached
        prompt = _notebook_pdf_prompt(lang)
        if extra:
            prompt += ("\n\nExtra instructions from the student (follow "
                       "them, but keep all rules above):\n" + extra)
        client = _get_client(MEDIA_TIMEOUT)
        part = types.Part.from_bytes(data=raw, mime_type="application/pdf")
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=NOTEBOOK_MAX_TOKENS)
        data = _run_models(client, [part, prompt], cfg, _parse_notebook,
                           lambda s: say("Notebook: " + s), think=True,
                           timeout=MEDIA_TIMEOUT)
        _cache_put(key, data)
        return data


def process_notebook_pdf(pdf_path, out_path, extra="", status=None,
                         refresh=False):
    """Runs in a worker thread. Returns (out_path, {"title": ...})."""
    nb = extract_notebook_pdf(pdf_path, extra, status, refresh)
    if status:
        try:
            status("Building the notebook + drawings PDF...")
        except Exception:
            pass
    build_notebook_pdf(nb, out_path, nb.get("title") or "", source="pdf")
    return out_path, {"title": str(nb.get("title") or "")}


# ------------------------------------------------------- notebook PDF
NB_PAPER = colors.HexColor("#FFFEF7")
NB_FILL_BORDER = {            # color name -> (pale fill, border)
    "blue": ("#EAF1FB", "#2F5DA8"), "red": ("#FDE8E8", "#C62828"),
    "orange": ("#FFF0DC", "#E8890C"), "green": ("#E6F4EA", "#2E7D32"),
    "yellow": ("#FFF6CC", "#C99A00"),
}
NB_TAG_LOOK = {               # tag -> (fill, border, text colour)
    "stress": ("#FFF3BF", "#C99A00", "#7A5B00"),
    "exam": ("#FDE8E8", "#D32F2F", "#9B1C1C"),
    "repeat": ("#EAF1FB", "#2F5DA8", "#1F3864"),
    "skip": ("#EFEFEF", "#8A8A8A", "#555555"),
    "unclear": ("#FFF0DC", "#E8890C", "#9A5500"),
    "plain": ("#FFFFFF", "#C9CED8", "#333333"),
}
NB_TEXT_PDF = {               # labels that change when the source is a PDF
    "ar": {
        "sub": "نوت بوك المذاكرة: اللي في المحاضرة، واللي متعلّم عليه إنه "
               "مهم، واللي ممكن تعدّي عليه",
        "stress": "متعلّم عليه", "exam": "جاي سؤال", "repeat": "اتكرر",
        "skip": "ممكن تعدّي", "unclear": "؟ مش واضح",
        "d_stress": "متعلّم عليه، أو بخط عريض، أو في مربع كأنه مهم",
        "d_exam": "مكتوب إنه للامتحان، أو سؤال امتحان",
        "d_repeat": "اتكرر في أكتر من مكان",
        "d_skip": "مكتوب إنه مش مطلوب، أو للقراءة بس",
        "d_unclear": "مش واضح في الملف، راجع الأصل",
        "time_note": "الأرقام زي p. 5 = رقم الصفحة أو السلايد في الـ PDF",
        "ignored": "اللي مش مطلوب أو ممكن تعدّي عليه (بالصفحة)",
        "review": "أسئلة مراجعة (مبنية على المهم)",
        "h_said": "المكتوب", "h_time": "الصفحة",
    },
    "en": {
        "sub": "What the lecture says, what is marked as important and what "
               "can be skipped",
        "stress": "* MARKED", "exam": "EXAM", "repeat": "REPEATED",
        "skip": "SKIPPABLE", "unclear": "? UNCLEAR",
        "d_stress": "highlighted, bold, boxed or otherwise marked as "
                    "important",
        "d_exam": "said to be for the exam, or an exam-style question",
        "d_repeat": "appears in more than one place",
        "d_skip": "marked not required, or for reading only",
        "d_unclear": "hard to read in the file, check the original",
        "time_note": "Numbers like p. 5 = the page / slide in the PDF",
        "ignored": "Not required or skippable (with pages)",
        "review": "Review questions (based on what is important)",
        "h_said": "What the file says", "h_time": "Page",
    },
}
NB_TEXT = {
    "ar": {
        "cover": "Study Notebook",
        "sub": "نوت بوك المذاكرة: اللي اتقال في المحاضرة، واتشدّد عليه، "
               "واتجاهل",
        "how": "إزاي تقري الملف:",
        "stress": "شدّدت عليه", "exam": "جاي سؤال", "repeat": "كرّرته",
        "skip": "عدّت عليه", "unclear": "؟ مش واضح",
        "d_stress": "اتقالت بتشديد، أو وقف عندها كأنها مهمة",
        "d_exam": "اتقال صراحة إنها ممكن تيجي في الامتحان، أو اتسأل عليها",
        "d_repeat": "رجع لها أكتر من مرة",
        "d_skip": "اتقال مش مهم، أو اتعدّت بسرعة",
        "d_unclear": "التسجيل مش واضح هنا، راجعها من السلايد",
        "time_note": "الأرقام زي 38:40 = مكانها تقريبًا في التسجيل "
                     "(دقيقة:ثانية)",
        "contents": "المحتويات (اضغط على أي عنوان)",
        "top": "أهم النقاط قبل ما تبدأ (الخلاصة)",
        "ignored": "اللي اتجاهل أو اتقال مش مهم (بالتوقيت)",
        "review": "أسئلة مراجعة (مبنية على اللي اتشدّد عليه)",
        "h_topic": "الموضوع", "h_said": "اللي اتقال", "h_time": "التوقيت",
        "part2": "الرسومات والمخططات",
        "part2_sub": "كل صفحة فيها مخطط، والشريط اللي فوق بيقولك اتشدّد "
                     "عليه ولا اتعدّى",
        "to_draw": "الرسم", "to_note": "الشرح في النوت بوك",
        "keep": "افتكر",
    },
    "en": {
        "cover": "Study Notebook",
        "sub": "What was said in the lecture, what was stressed and what "
               "was skipped",
        "how": "How to read this file:",
        "stress": "* STRESSED", "exam": "EXAM", "repeat": "REPEATED",
        "skip": "SKIPPED", "unclear": "? UNCLEAR",
        "d_stress": "said with emphasis, or the doctor stopped on it",
        "d_exam": "said openly it may come in the exam, or dictated a "
                  "question",
        "d_repeat": "came back to it more than once",
        "d_skip": "said not important, or rushed",
        "d_unclear": "audio is not clear here, check the slide",
        "time_note": "Numbers like 38:40 = about where it is in the "
                     "recording (min:sec)",
        "contents": "Contents (click a title)",
        "top": "Top points before you start (summary)",
        "ignored": "Ignored or said not important (with times)",
        "review": "Review questions (based on what was stressed)",
        "h_topic": "Topic", "h_said": "What was said", "h_time": "Time",
        "part2": "Drawings & diagrams",
        "part2_sub": "One diagram per page; the tag on top says if it was "
                     "stressed or skipped",
        "to_draw": "Drawing", "to_note": "Explanation in the notebook",
        "keep": "Remember",
    },
}


class _NbArrow(Flowable):
    """A small arrow pointing down (between two boxes of a diagram)."""

    def __init__(self, width, height=13, color="#555555"):
        super().__init__()
        self.width, self.height, self.color = width, height, color

    def wrap(self, aw, ah):
        return (self.width, self.height)

    def draw(self):
        c, x, h = self.canv, self.width / 2.0, self.height
        c.setStrokeColor(colors.HexColor(self.color))
        c.setFillColor(colors.HexColor(self.color))
        c.setLineWidth(1.3)
        c.line(x, h, x, 5)
        p = c.beginPath()
        p.moveTo(x - 4, 6)
        p.lineTo(x + 4, 6)
        p.lineTo(x, 0)
        p.close()
        c.drawPath(p, stroke=0, fill=1)


def _nb_ar_ok(lang) -> bool:
    return lang == "ar" and arabic_fonts() is not None


def _nb_fonts(lang):
    return arabic_fonts() if _nb_ar_ok(lang) else ("Helvetica",
                                                   "Helvetica-Bold")


def _nb_md_marks(text) -> str:
    """**key term** -> [[key term]] (the RTL engine turns it into a
    highlighter mark)."""
    return re.sub(r"\*\*(.+?)\*\*", r"[[\1]]", str(text), flags=re.S)


def _nb_fmt(text) -> str:
    """English paragraph markup: **bold**."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _fmt(text), flags=re.S)


def _nb_rtl(tokens, style, width, hilite):
    """Like rtl_block() but with the highlighter colour as a parameter."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    width = width * 0.97
    lines, cur, used = [], [], 0.0
    for t in tokens:
        w = stringWidth(t["txt"], t["font"], t["size"])
        gap = stringWidth(" ", t["font"], t["size"]) if cur else 0.0
        if cur and used + gap + w > width:
            lines.append(cur)
            cur, used, gap = [], 0.0, 0.0
        cur.append(t)
        used += gap + w
    if cur:
        lines.append(cur)
    out, last = [], len(lines) - 1
    for k, line in enumerate(lines):
        kw = {}
        if k:
            kw["spaceBefore"] = 0
        if k != last:
            kw["spaceAfter"] = 0
        st = ParagraphStyle("nbl", parent=style, **kw) if kw else style
        out.append(Paragraph(_line_markup(line, hilite), st))
    return out


def _nb_text(text, ar_st, en_st, width, hilite="#FFF2A8", prefix="",
             suffix="", wrap="{}"):
    """Mixed Arabic/English text -> list of Paragraphs. 'prefix' sits at
    the start (right side for Arabic, e.g. a number) and 'suffix' (a grey
    time) at the end. 'wrap' is markup put around every word."""
    text = str(text)
    if ar_st is not None and has_arabic(text):
        f, s = ar_st.fontName, ar_st.fontSize
        toks = []
        if prefix:
            pre = rtl_tokens(prefix, f, s, wrap)
            for t in pre:
                t["kind"] = "R"          # always at the right edge
            toks += pre
        toks += rtl_tokens(_nb_md_marks(text), f, s, wrap)
        if suffix:
            toks.append({"kind": "L", "txt": suffix, "hl": False, "font": f,
                         "size": 8, "wrap": '<font size="8" '
                         'color="#888888">{}</font>'})
        return _nb_rtl(toks, ar_st, width, hilite)
    mk = _nb_fmt(text)
    if wrap != "{}":
        mk = wrap.replace("{}", mk)
    if prefix:
        mk = _fmt(prefix) + " " + mk
    if suffix:
        mk += (' <font name="Helvetica" size="8" color="#888888">'
               f"{_fmt(suffix)}</font>")
    return [Paragraph(mk, en_st)]


def _nb_line(text, font, size, wrap="{}"):
    """One short line (a pill label) -> (markup, width in points)."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    if has_arabic(text):
        toks = rtl_tokens(text, font, size, wrap)
        w = sum(stringWidth(t["txt"], t["font"], t["size"]) for t in toks)
        w += stringWidth(" ", font, size) * max(0, len(toks) - 1)
        return _line_markup(toks), w
    return (wrap.replace("{}", _fmt(text)),
            stringWidth(_clean(text), font, size))


def _nb_pill(tag, labels, lang, size=9):
    """A small coloured label (Table) for a tag."""
    fill, border, txt = NB_TAG_LOOK[tag]
    _, bold = _nb_fonts(lang)
    mk, w = _nb_line(labels[tag], bold, size,
                     f'<font color="{txt}">{{}}</font>')
    st = ParagraphStyle("pill", fontName=bold, fontSize=size,
                        leading=size + 3, alignment=TA_CENTER)
    t = Table([[Paragraph(mk, st)]], colWidths=[w + 18])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fill)),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor(border)),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t, w + 18


def _nb_styles(lang):
    reg, bold = _nb_fonts(lang)
    ar = _nb_ar_ok(lang)
    S = {
        "body_en": ParagraphStyle("nbbe", fontName="Helvetica", fontSize=10.5,
                                  leading=14.5, spaceAfter=2),
        "time": ParagraphStyle("nbt", fontName="Helvetica", fontSize=8,
                               leading=10, textColor=colors.HexColor(
                                   "#888888")),
        "cover_k": ParagraphStyle("nbck", fontName="Helvetica", fontSize=12,
                                  leading=16, alignment=TA_CENTER,
                                  textColor=colors.HexColor("#C62828")),
        "cover_t": ParagraphStyle("nbct", fontName="Helvetica-Bold",
                                  fontSize=28, leading=34,
                                  alignment=TA_CENTER, textColor=NAVY,
                                  spaceAfter=6),
        "h1_en": ParagraphStyle("nbh1e", fontName="Helvetica-Bold",
                                fontSize=15, leading=19, textColor=NAVY,
                                spaceBefore=12, spaceAfter=2),
        "link_en": ParagraphStyle("nblk", fontName="Helvetica", fontSize=10.5,
                                  leading=17),
    }
    if ar:
        S.update({
            "body_ar": ParagraphStyle("nbba", fontName=reg, fontSize=11.5,
                                      leading=19, spaceAfter=2,
                                      alignment=TA_RIGHT),
            "h1_ar": ParagraphStyle("nbh1a", fontName=bold, fontSize=15,
                                    leading=22, textColor=NAVY,
                                    spaceBefore=12, spaceAfter=2,
                                    alignment=TA_RIGHT),
            "sub_ar": ParagraphStyle("nbsa", fontName=reg, fontSize=11.5,
                                     leading=18, textColor=colors.HexColor(
                                         "#555555"), alignment=TA_CENTER),
            "link_ar": ParagraphStyle("nbla", fontName=reg, fontSize=11.5,
                                      leading=19, alignment=TA_RIGHT),
            "q_ar": ParagraphStyle("nbqa", fontName=bold, fontSize=11.5,
                                   leading=19, spaceBefore=6,
                                   alignment=TA_RIGHT),
            "cell_ar": ParagraphStyle("nbca", fontName=reg, fontSize=10,
                                      leading=16, alignment=TA_RIGHT),
            "cellh_ar": ParagraphStyle("nbcha", fontName=bold, fontSize=10.5,
                                       leading=16, alignment=TA_RIGHT,
                                       textColor=colors.white),
        })
    if ar:
        for k in ("body_en", "h1_en", "link_en"):
            S[k].alignment = TA_RIGHT
    S["sub_en"] = ParagraphStyle("nbse", fontName="Helvetica", fontSize=11,
                                 leading=15, alignment=TA_CENTER,
                                 textColor=colors.HexColor("#555555"))
    S["q_en"] = ParagraphStyle("nbqe", fontName="Helvetica-Bold",
                               fontSize=10.5, leading=14.5, spaceBefore=6)
    S["cell_en"] = ParagraphStyle("nbce", fontName="Helvetica", fontSize=9.5,
                                  leading=13,
                                  alignment=TA_RIGHT if ar else 0)
    S["cellh_en"] = ParagraphStyle("nbche", fontName="Helvetica-Bold",
                                   fontSize=10, leading=13,
                                   textColor=colors.white)
    return S


def _nb_h1(text, key, S, W, lang, link_to=None, labels=None, level=1,
           mark=None):
    """Section heading with a bookmark (+ optional link to its drawing).
    'mark' = ASCII title for the PDF sidebar (Arabic cannot go there)."""
    out = [_Mark(key, mark or text or key, level)]
    out += _nb_text(text, S.get("h1_ar"), S["h1_en"], W)
    if link_to and labels:
        _, bold = _nb_fonts(lang)
        mk, _w = _nb_line(labels["to_draw"], bold, 9.5,
                          f'<a href="#{link_to}" color="#C62828">{{}}</a>')
        st = ParagraphStyle("nbdl", fontName=bold, fontSize=9.5, leading=13,
                            alignment=TA_RIGHT if _nb_ar_ok(lang) else 0)
        out.append(Paragraph(mk, st))
    line = Table([[""]], colWidths=[W], rowHeights=[2])
    line.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1.6, NAVY)]))
    out += [line, Spacer(1, 4)]
    return out


def _nb_block(b, S, W, lang, labels):
    fill, border, txt = NB_TAG_LOOK[b["tag"]]
    inner = W - 20
    rows = []
    if b["tag"] != "plain" or b["time"]:
        left = Paragraph(_fmt(b["time"]), S["time"]) if b["time"] else ""
        if b["tag"] != "plain":
            pill, pw = _nb_pill(b["tag"], labels, lang)
        else:
            pill, pw = "", 10
        hdr = Table([[left, pill]], colWidths=[inner - pw - 4, pw + 4])
        hdr.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (1, 0), "RIGHT"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        rows.append([hdr])
    hl = "#FFE066" if b["tag"] == "stress" else "#FFF2A8"
    for p in _nb_text(b["text"], S.get("body_ar"), S["body_en"], inner, hl):
        rows.append([p])
    if b.get("doctor"):
        dl = labels.get("doc_label") or "Doctor:"
        if has_arabic(dl) and not has_arabic(b["doctor"]):
            dl = "Doctor:"          # Helvetica cannot print the Arabic label
        for p in _nb_text(b["doctor"], S.get("body_ar"), S["body_en"], inner,
                          "#FFF2A8", prefix=dl,
                          wrap='<font color="#9B1C1C">{}</font>'):
            rows.append([p])
    t = Table(rows, colWidths=[W])
    style = [
        ("LINEAFTER", (0, 0), (0, -1), 3 if b["tag"] != "plain" else 1.5,
         colors.HexColor(border)),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ("TOPPADDING", (0, 0), (0, 0), 5),
        ("BOTTOMPADDING", (0, -1), (0, -1), 6),
    ]
    if b["tag"] != "plain":
        style.append(("BACKGROUND", (0, 0), (-1, -1),
                      colors.HexColor(fill)))
    t.setStyle(TableStyle(style))
    return KeepTogether([t, Spacer(1, 5)])


def _nb_table(tb, S, W, lang, rtl):
    """A comparison table (zebra rows, navy header). Arabic pages put the
    first column on the right."""
    heads, rows = list(tb["headers"]), [list(r) for r in tb["rows"]]
    if rtl:
        heads = heads[::-1]
        rows = [r[::-1] for r in rows]
    n = len(heads)
    cw = (W - 2) / n

    def cell(txt, head=False):
        a = S.get("cellh_ar" if head else "cell_ar")
        e = S["cellh_en" if head else "cell_en"]
        return _nb_text(txt, a, e, cw - 12)

    data = [[cell(h, True) for h in heads]]
    data += [[cell(c) for c in r] for r in rows]
    t = Table(data, colWidths=[cw] * n, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY),
          ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C4D6")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for i in range(2, len(data), 2):
        st.append(("BACKGROUND", (0, i), (-1, i),
                   colors.HexColor("#F1F5FB")))
    t.setStyle(TableStyle(st))
    return [t, Spacer(1, 8)]


def _nb_diagram(d, idx, labels, lang, W, fs=14, max_steps=5):
    """One diagram page: tag band, columns of boxes joined by arrows, a
    'remember' bar and a link back to the notebook."""
    ar = _nb_ar_ok(lang)
    reg, bold = _nb_fonts(lang)
    lead = fs + 6
    pad = max(3, fs * 0.55)          # box padding grows with the font
    arrow_h = max(12, fs * 1.1)
    box_en = ParagraphStyle("dbe", fontName="Helvetica", fontSize=fs,
                            leading=fs + 3.5, alignment=TA_CENTER)
    box_ar = ParagraphStyle("dba", fontName=reg, fontSize=fs, leading=lead,
                            alignment=TA_CENTER) if ar else None
    band_en = ParagraphStyle("dbn", fontName="Helvetica-Bold", fontSize=18,
                             leading=22, textColor=colors.white)
    band_ar = ParagraphStyle("dbna", fontName=bold, fontSize=18, leading=24,
                             textColor=colors.white,
                             alignment=TA_RIGHT) if ar else None

    out = [_Mark(f"dg_{idx}", d["title"] or f"Drawing {idx}", 1)]
    # band: title (left) + tag pill (right)
    ttl = _nb_text(d["title"] or f"Drawing {idx}", band_ar, band_en, W - 200)
    if d["tag"] != "plain":
        pill, pw = _nb_pill(d["tag"], labels, lang, 10)
    else:
        pill, pw = "", 10
    band = Table([[ttl, pill]], colWidths=[W - pw - 28, pw + 20])
    band.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    out.append(band)
    sub_st = ParagraphStyle("dsub", fontName="Helvetica", fontSize=10,
                            leading=14, textColor=colors.HexColor("#555555"),
                            spaceBefore=3, spaceAfter=6)
    sub_ar = ParagraphStyle("dsuba", fontName=reg, fontSize=10.5, leading=16,
                            textColor=colors.HexColor("#555555"),
                            spaceBefore=3, spaceAfter=6,
                            alignment=TA_RIGHT) if ar else None
    if d["subtitle"] or d["time"]:
        out += _nb_text(d["subtitle"], sub_ar, sub_st, W,
                        suffix=f"[{d['time']}]" if d["time"] else "")

    cols = list(d["columns"])
    k = len(cols)
    gap = 14
    cw = (W - gap * (k - 1)) / k
    cells = []
    for c in cols:
        fill, border = NB_FILL_BORDER[c["color"]]
        rows, sty = [], []
        r = 0
        if c["title"]:
            rows.append([_nb_text_white(c["title"], bold, fs + 1, cw - 14,
                                        ar)])
            sty += [("BACKGROUND", (0, r), (0, r), colors.HexColor(border)),
                    ("BOX", (0, r), (0, r), 1.4, colors.HexColor(border))]
            r += 1
        for si, step in enumerate(c["steps"][:max_steps]):
            if r:
                rows.append([_NbArrow(cw, arrow_h, border)])
                r += 1
            rows.append([_nb_text(step, box_ar, box_en, cw - 14)])
            sty += [("BACKGROUND", (0, r), (0, r), colors.HexColor(fill)),
                    ("BOX", (0, r), (0, r), 1.1, colors.HexColor(border))]
            r += 1
        if not rows:
            rows = [[""]]
        t = Table(rows, colWidths=[cw])
        sty += [("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), pad),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad + 1),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        # arrow rows: no padding
        for i, row in enumerate(rows):
            if isinstance(row[0], _NbArrow):
                sty += [("TOPPADDING", (0, i), (0, i), 0),
                        ("BOTTOMPADDING", (0, i), (0, i), 0),
                        ("LEFTPADDING", (0, i), (0, i), 0),
                        ("RIGHTPADDING", (0, i), (0, i), 0)]
        t.setStyle(TableStyle(sty))
        cells.append(t)
    if ar:
        cells = cells[::-1]                    # first column on the right
    row, widths = [], []
    for i, t in enumerate(cells):
        if i:
            row.append("")
            widths.append(gap)
        row.append(t)
        widths.append(cw)
    outer = Table([row], colWidths=widths)
    outer.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    out += [Spacer(1, 4), outer, Spacer(1, 8)]

    if d["takeaway"]:
        tk_ar = ParagraphStyle("dtka", fontName=bold, fontSize=fs + 1,
                               leading=lead + 1, alignment=TA_CENTER) \
            if ar else None
        tk_en = ParagraphStyle("dtke", fontName="Helvetica-Bold",
                               fontSize=fs + 1, leading=fs + 5,
                               alignment=TA_CENTER)
        body = _nb_text(d["takeaway"], tk_ar, tk_en, W - 30,
                        prefix=labels["keep"] + ":")
        tk = Table([[body]], colWidths=[W])
        tk.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF6CC")),
            ("BOX", (0, 0), (-1, -1), 1.4, colors.HexColor("#C99A00")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        out.append(tk)
    if d.get("section"):
        mk, _w = _nb_line(labels["to_note"], bold, 9.5,
                          f'<a href="#nb_s{d["section"]}" '
                          f'color="#C62828">{{}}</a>')
        out += [Spacer(1, 3),
                Paragraph(mk, ParagraphStyle(
                    "dback", fontName=bold, fontSize=9.5, leading=13,
                    alignment=TA_RIGHT if ar else 0))]
    return out


def _nb_text_white(text, font, size, width, ar):
    """Header text of a diagram column (white on the colour)."""
    st_ar = ParagraphStyle("dhw", fontName=font, fontSize=size,
                           leading=size + 5, alignment=TA_CENTER,
                           textColor=colors.white) if ar else None
    st_en = ParagraphStyle("dhwe", fontName="Helvetica-Bold", fontSize=size,
                           leading=size + 3.5, alignment=TA_CENTER,
                           textColor=colors.white)
    return _nb_text(text, st_ar, st_en, width)


def _nb_flat_height(flow, W, H=100000) -> float:
    total = 0.0
    for f in flow:
        try:
            total += f.wrap(W, H)[1]
        except Exception:
            pass
    return total


def build_notebook_pdf(nb, out_path, title="", source="audio"):
    """ONE PDF: the study notebook (portrait, ruled paper) followed by the
    drawings (landscape), with a clickable contents page, bookmarks and
    links between a notebook section and its drawing. source = "audio"
    (a recording), "pdf" (a lecture file) or "combo" (the slides + what the
    doctor said in the recording): only some labels change."""
    lang = _nb_lang(transcript_lang())
    _lk = "ar" if _nb_ar_ok(lang) else "en"
    labels = dict(NB_TEXT[_lk])
    if source == "pdf":
        labels.update(NB_TEXT_PDF[_lk])
    elif source == "combo":
        labels.update(NB_TEXT_PDF[_lk])
        labels.update(NB_TEXT_COMBO[_lk])
    rtl = _nb_ar_ok(lang)
    S = _nb_styles(lang)
    title = _clean(title or nb.get("title") or "Lecture")[:90]
    pw, ph = A4
    lw, lh = landscape(A4)
    ml, mr, mv = 1.6 * cm, 2.1 * cm, 1.6 * cm
    W = pw - ml - mr
    DW, DH = lw - 2.8 * cm, lh - 3.4 * cm

    def paper(c, d):
        w, h = c._pagesize
        c.saveState()
        c.setFillColor(NB_PAPER)
        c.rect(0, 0, w, h, stroke=0, fill=1)
        c.setStrokeColor(colors.HexColor("#CFDCEE"))
        c.setLineWidth(0.5)
        y = h - 2.0 * cm
        while y > 1.2 * cm:
            c.line(0, y, w, y)
            y -= 0.68 * cm
        c.setStrokeColor(colors.HexColor("#E57373"))
        c.setLineWidth(1.4)
        c.line(w - 1.45 * cm, 0, w - 1.45 * cm, h)
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.grey)
        c.drawString(ml, h - 0.9 * cm, title[:80])
        c.drawCentredString((w - 1.45 * cm) / 2, 0.8 * cm, f"- {d.page} -")
        c.restoreState()

    def sheet(c, d):
        w, h = c._pagesize
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.grey)
        c.drawString(1.4 * cm, h - 0.9 * cm, title[:80] + " - Drawings")
        c.drawCentredString(w / 2, 0.8 * cm, f"- {d.page} -")
        c.restoreState()

    doc = BaseDocTemplate(out_path, pagesize=A4, title=title + " - Notebook",
                          leftMargin=ml, rightMargin=mr, topMargin=mv,
                          bottomMargin=mv)
    doc.addPageTemplates([
        PageTemplate("nb", [Frame(ml, mv, W, ph - 2 * mv, id="n1",
                                  leftPadding=0, rightPadding=0)],
                     pagesize=A4, onPage=paper),
        PageTemplate("dg", [Frame(1.4 * cm, 1.4 * cm, DW, lh - 2.8 * cm,
                                  id="d1", leftPadding=0, rightPadding=0)],
                     pagesize=landscape(A4), onPage=sheet),
    ])

    secs, diagrams = nb["sections"], nb["diagrams"]
    sec_dg = {}                       # section number -> first drawing no.
    for i, d in enumerate(diagrams, start=1):
        if d.get("section") and d["section"] not in sec_dg:
            sec_dg[d["section"]] = i

    # ---------------------------------------------------------- cover
    story = [Spacer(1, 1.5 * cm),
             Paragraph(_fmt(labels["cover"]), S["cover_k"]),
             Paragraph(_fmt(title), S["cover_t"])]
    story += _nb_text(labels["sub"], S.get("sub_ar"), S["sub_en"], W)
    story.append(Spacer(1, 14))

    legend = [[_nb_text(labels["how"], S.get("h1_ar"), S["h1_en"], W - 24),
               ""]]
    for tg in ("stress", "exam", "repeat", "skip", "unclear"):
        pill, pwid = _nb_pill(tg, labels, lang)
        legend.append([_nb_text(labels["d_" + tg], S.get("body_ar"),
                                S["body_en"], W - pwid - 40), pill])
    legend.append([_nb_text(labels["time_note"], S.get("body_ar"),
                            S["body_en"], W - 24), ""])
    lt = Table(legend, colWidths=[W - 130, 130])
    lt.setStyle(TableStyle([
        ("SPAN", (0, 0), (1, 0)), ("SPAN", (0, len(legend) - 1),
                                   (1, len(legend) - 1)),
        ("BOX", (0, 0), (-1, -1), 1.3, NAVY),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 1), (1, -2), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [lt, Spacer(1, 16)]

    story += _nb_text(labels["contents"], S.get("h1_ar"), S["h1_en"], W)
    link_ar, link_en = S.get("link_ar"), S["link_en"]

    def toc(text, key, n=None):
        wrap = f'<a href="#{key}" color="#1F3864">{{}}</a>'
        pre = f"{n}." if n else ""
        return _nb_text(text, link_ar, link_en, W - 10, prefix=pre, wrap=wrap)

    if nb["top"]:
        story += toc(labels["top"], "nb_top")
    for i, sec in enumerate(secs, start=1):
        story += toc(sec["heading"] or f"Section {i}", f"nb_s{i}", i)
    if nb["ignored"]:
        story += toc(labels["ignored"], "nb_ign")
    if nb["review"]:
        story += toc(labels["review"], "nb_rev")
    if diagrams:
        story.append(Spacer(1, 6))
        story += toc(labels["part2"], "dg_1")
        for i, d in enumerate(diagrams, start=1):
            story += toc(d["title"] or f"Drawing {i}", f"dg_{i}", i)
    story.append(PageBreak())

    # ------------------------------------------------------- notebook
    story.append(_Mark("nb_cover", "Study Notebook", 0))
    if nb["top"]:
        story += _nb_h1(labels["top"], "nb_top", S, W, lang, mark="Top points")
        for n, t in enumerate(nb["top"], start=1):
            story += _nb_text(t["text"], S.get("body_ar"), S["body_en"],
                              W - 10, prefix=f"{n}.",
                              suffix=f"[{t['time']}]" if t["time"] else "")
        story.append(Spacer(1, 6))
    for i, sec in enumerate(secs, start=1):
        link = f"dg_{sec_dg[i]}" if i in sec_dg else None
        story += _nb_h1(sec["heading"] or f"Section {i}", f"nb_s{i}", S, W,
                        lang, link, labels)
        for b in sec["blocks"]:
            story.append(_nb_block(b, S, W, lang, labels))
        if sec["table"]:
            story += _nb_table(sec["table"], S, W, lang, rtl)
    if nb["ignored"]:
        story += _nb_h1(labels["ignored"], "nb_ign", S, W, lang,
                        mark="Ignored / not important")
        story += _nb_table(
            {"headers": [labels["h_topic"], labels["h_said"],
                         labels["h_time"]],
             "rows": [[g["topic"], g["said"], g["time"]]
                      for g in nb["ignored"]]}, S, W, lang, rtl)
    if nb["review"]:
        story += _nb_h1(labels["review"], "nb_rev", S, W, lang,
                        mark="Review questions")
        green = '<font color="#2E7D32">{}</font>'
        for n, r in enumerate(nb["review"], start=1):
            qa = _nb_text(r["q"], S.get("q_ar"), S["q_en"], W - 10,
                          prefix=f"{n}.")
            qa += _nb_text(r["a"], S.get("body_ar"), S["body_en"], W - 10,
                           wrap=green)
            story.append(KeepTogether(qa + [Spacer(1, 4)]))

    # ------------------------------------------------------- drawings
    if diagrams:
        story += [NextPageTemplate("dg"), PageBreak(),
                  _Mark("dg_part", "Drawings", 0)]
        for i, d in enumerate(diagrams, start=1):
            flow = None
            # biggest font that fits the page; last resort = 4 steps
            for fs, steps in ((15, 5), (13.5, 5), (12, 5), (10.5, 5),
                              (9.5, 5), (9, 4)):
                flow = _nb_diagram(d, i, labels, lang, DW, fs, steps)
                if _nb_flat_height(flow, DW) <= DH:
                    break
            story += flow
            if i < len(diagrams):
                story.append(PageBreak())
    _build(doc, story)
    return out_path


def job_cache_has(job, srcs) -> bool:
    if job["kind"] == "pdf" and job.get("combo"):
        try:
            return cache_has_combo(
                srcs[0], combo_transcript(job["uid"], job["combo"]),
                job.get("caption", ""))
        except Exception:
            return False
    if job["kind"] == "pdf" and job.get("notebook"):
        return cache_has_nbpdf(srcs[0], job.get("caption", ""))
    if job["kind"] == "pdf":
        return cache_has(srcs[0], job.get("caption", ""), job.get("lite"))
    if job["kind"] == "audio":
        return cache_has_audio(srcs, job.get("caption", ""))
    return cache_has_media(srcs, job["kind"], job.get("caption", ""))


def job_process(job, srcs, out, status):
    """Runs in a worker thread. Returns (out_path, data)."""
    kind = job["kind"]
    if kind == "pdf" and job.get("combo"):         # /slides: PDF + recording
        text = combo_transcript(job["uid"], job["combo"])
        return process_combo(srcs[0], out, text, job.get("caption", ""),
                             status, bool(job.get("redo")))
    if kind == "pdf" and job.get("notebook"):      # /notebook: no questions
        return process_notebook_pdf(srcs[0], out, job.get("caption", ""),
                                    status, bool(job.get("redo")))
    if kind == "pdf":
        if job.get("lite"):
            return process_lite(srcs[0], out, status)
        return process_full(srcs[0], out, job.get("caption", ""), status,
                            bool(job.get("redo")))
    if kind == "audio":
        data = extract_audio(srcs, job.get("caption", ""), status,
                             bool(job.get("redo")))
    else:
        data = extract_media(srcs, kind, job.get("caption", ""), status,
                             bool(job.get("redo")))
    nb = data.pop("notebook", None)      # not part of the lecture "data"
    build_pdf(data, out)
    if nb:
        data["_nbdata"] = nb             # run_job saves it BESIDE the data
        nb_out = out[:-4] + "_nb.pdf"
        try:
            status("Building the notebook + drawings PDF...")
            build_notebook_pdf(nb, nb_out, data.get("title") or "")
            data["_nb"] = nb_out
        except Exception:
            logger.exception("Notebook PDF failed (the normal PDF is fine)")
    return out, data


# ------------------------------------------------------------- quota
def _lite_limit() -> int:
    """Tries per day for lite users (not registered): LITE_DAILY_LIMIT."""
    raw = os.environ.get("LITE_DAILY_LIMIT", "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_LITE_LIMIT
    except ValueError:
        return DEFAULT_LITE_LIMIT


def _registered_limit():
    """Tries per day for registered users (ALLOWED via /allow, not the
    owner). None = unlimited (variable missing or not a number)."""
    raw = os.environ.get("REGISTERED_DAILY_LIMIT", "").strip()
    try:
        return max(0, int(raw)) if raw else None
    except ValueError:
        return None


def _now_cairo() -> datetime:
    """Current time in Egypt (falls back to UTC)."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Africa/Cairo"))
    except Exception:
        return datetime.now(timezone.utc)


def _today() -> str:
    """Today's date in Egypt time."""
    return _now_cairo().strftime("%Y-%m-%d")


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
        _atomic_dump(_usage_path(), data)
    except Exception as e:
        logger.warning("Usage write failed: %s", e)


def _ai_limit() -> int:
    try:
        return max(0, int(os.environ.get("AI_DAILY_LIMIT",
                                         DEFAULT_AI_LIMIT)))
    except ValueError:
        return DEFAULT_AI_LIMIT


@_guarded(lambda *a, **k: _usage_path())
def quota_take(user_id, limit=None):
    """Use one try. Returns (allowed, tries_left_after)."""
    limit = _lite_limit() if limit is None else limit
    data = _usage_load()
    used = int(data["users"].get(str(user_id), 0))
    if used >= limit:
        return False, 0
    data["users"][str(user_id)] = used + 1
    _usage_save(data)
    return True, limit - used - 1


@_guarded(lambda *a, **k: _usage_path())
def quota_refund(user_id: int):
    """Give the try back (used when the job failed)."""
    data = _usage_load()
    used = int(data["users"].get(str(user_id), 0))
    if used > 0:
        data["users"][str(user_id)] = used - 1
        _usage_save(data)


def quota_left(user_id, limit=None) -> int:
    limit = _lite_limit() if limit is None else limit
    used = int(_usage_load()["users"].get(str(user_id), 0))
    return max(0, limit - used)


# ------------------------------------------------ Gemini token tracking
# Google does not tell the API how much of a quota is left, so the bot adds
# up the tokens of every successful call itself (all users, one API key).
# Weekly = the last 7 days including today. Numbers are the bot's own count:
# calls that failed with 429 / timeout are not in it.
TOKENS_WEEKLY_LIMIT = _env_int("TOKENS_WEEKLY_LIMIT", 1000000)
TOKENS_DAILY_LIMIT = _env_int("TOKENS_DAILY_LIMIT",
                              max(1, TOKENS_WEEKLY_LIMIT // 7))


def _tokens_path() -> str:
    d = os.environ.get("CACHE_DIR", "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "tokens.json")


def _usage_total(usage) -> int:
    """Total tokens of one answer (prompt + answer + thinking)."""
    if not usage:
        return 0
    def g(name):
        v = getattr(usage, name, None)
        return v if isinstance(v, int) else 0
    total = g("total_token_count")
    return total or (g("prompt_token_count") + g("candidates_token_count")
                     + g("thoughts_token_count"))


@_guarded(lambda *a, **k: _tokens_path())
def tokens_add(n: int):
    """Add n tokens to today's total (keeps only the last 14 days)."""
    if n <= 0:
        return
    try:
        with open(_tokens_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    today = _today()
    data[today] = int(data.get(today, 0)) + int(n)
    keep = sorted(data)[-14:]
    data = {k: data[k] for k in keep}
    try:
        _atomic_dump(_tokens_path(), data)
    except Exception as e:
        logger.warning("Token usage write failed: %s", e)


def tokens_report() -> str:
    try:
        with open(_tokens_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    now = _now_cairo()
    days = [(now - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(7)]
    today_used = int(data.get(days[0], 0))
    week_used = sum(int(data.get(d, 0)) for d in days)
    d_left = max(0, TOKENS_DAILY_LIMIT - today_used)
    w_left = max(0, TOKENS_WEEKLY_LIMIT - week_used)
    hours_left = w_left / 260000.0           # ~260k tokens per audio hour
    return (
        "\U0001F50B Gemini tokens (counted by the bot)\n\n"
        f"Today: {today_used:,} used | {d_left:,} left "
        f"(of {TOKENS_DAILY_LIMIT:,})\n"
        f"Last 7 days: {week_used:,} used | {w_left:,} left "
        f"(of {TOKENS_WEEKLY_LIMIT:,})\n\n"
        f"About {hours_left:.1f} hours of recordings left this week "
        "(each recording hour costs about 260k tokens).\n"
        "Limits: TOKENS_WEEKLY_LIMIT / TOKENS_DAILY_LIMIT.")


# ------------------------------------------------- collection / stats / acl
MAX_LECTURES = max(1, _env_int("MAX_LECTURES", 300))   # per user


def _store_dir() -> str:
    d = os.environ.get("CACHE_DIR", "cache")
    os.makedirs(d, exist_ok=True)
    return d


def _json_load(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        # Never silently start from "empty" and overwrite the user's data
        # on the next save: keep a copy of the broken file first.
        logger.error("Corrupt JSON file %s (copy kept as .corrupt.tmp)", path)
        try:
            import shutil
            shutil.copyfile(path, path + ".corrupt.tmp")
        except OSError:
            pass
        return default
    except Exception:
        return default


def _json_save(path, data):
    try:
        _atomic_dump(path, data)
    except Exception as e:
        logger.warning("Write failed (%s): %s", path, e)


def _sess_path(uid) -> str:
    return os.path.join(_store_dir(), f"session_{int(uid)}.json")


def sess_load(uid) -> list:
    data = _json_load(_sess_path(uid), [])
    return data if isinstance(data, list) else []


def _norm_lec_name(n) -> str:
    """Name without case, extension or spacing differences:
    'Lecture_5.PDF' == 'lecture 5'."""
    n = str(n or "").casefold().strip()
    n = re.sub(r"\.(?:pdf|pptx?|docx?|mp3|m4a|wav|ogg|opus|aac)$", "", n)
    return re.sub(r"[\s_\-.]+", " ", n).strip()


def _lec_questions(data) -> set:
    qs = set()
    for sec in (data or {}).get("sections") or []:
        if not isinstance(sec, dict):
            continue
        for it in sec.get("items") or []:
            if isinstance(it, dict):
                q = re.sub(r"\W+", " ", str(it.get("q", "")).casefold())
                if q.strip():
                    qs.add(q.strip())
    return qs


def _same_questions(da, db) -> bool:
    """Two answers that share (almost) every question are one lecture even
    when the name changed, the file was re-exported, or one of them was
    edited later (stars, order...)."""
    a, b = _lec_questions(da), _lec_questions(db)
    if len(a) < 4 or len(b) < 4:
        return False
    return len(a & b) / float(len(a | b)) >= 0.8


@_guarded(lambda uid, *a, **k: _sess_path(uid))
def sess_add(uid, name, data, fp=None, info=None, notebook=None) -> int:
    """Add a lecture to the user's collection. Returns the new size,
    or -1 if the collection is full. The SAME lecture is never added twice:
    same name, same file content (fp), or - for a lecture that was saved
    before fingerprints existed - the same transcript / the very same
    saved answer (what a cache hit gives back). It is updated in place and
    keeps its name and its number. info (a dict) receives
    info["replaced"] = its number when that happened. notebook = the study
    notebook JSON of a recording, kept beside the lecture so /get can
    rebuild that PDF too."""
    items = sess_load(uid)
    tr = (data or {}).get("transcript")
    for idx, it in enumerate(items):
        old = it.get("data") or {}
        same = (it.get("name") == name
                or _norm_lec_name(it.get("name")) == _norm_lec_name(name)
                or bool(fp and it.get("fp") == fp)
                or bool(tr and old.get("transcript") == tr)
                or bool(data and old == data)
                or _same_questions(old, data))
        if same:
            it["data"] = data
            if fp:
                it["fp"] = fp
            if notebook:
                it["notebook"] = notebook
            _json_save(_sess_path(uid), items)
            if info is not None:
                info["replaced"] = idx + 1
            return len(items)
    if len(items) >= MAX_LECTURES:
        return -1
    item = {"name": name, "data": data}
    if fp:
        item["fp"] = fp
    if notebook:
        item["notebook"] = notebook
    items.append(item)
    _json_save(_sess_path(uid), items)
    return len(items)


@_guarded(lambda uid, *a, **k: _sess_path(uid))
def sess_remove(uid, index) -> str:
    """Remove lecture number `index` (1-based). Returns its name or ''."""
    items = sess_load(uid)
    if not 1 <= index <= len(items):
        return ""
    name = items.pop(index - 1).get("name", "")
    _json_save(_sess_path(uid), items)
    return name


def _same_lecture_items(a, b) -> bool:
    """The same lecture saved twice (see sess_add): same name, same file
    fingerprint, same transcript, or the very same saved answer."""
    if a.get("name") == b.get("name"):
        return True
    if _norm_lec_name(a.get("name")) == _norm_lec_name(b.get("name")):
        return True
    if a.get("fp") and a.get("fp") == b.get("fp"):
        return True
    da, db = a.get("data") or {}, b.get("data") or {}
    if da.get("transcript") and da.get("transcript") == db.get("transcript"):
        return True
    return bool(da and da == db) or _same_questions(da, db)


@_guarded(lambda uid, *a, **k: _sess_path(uid))
def sess_dedupe(uid) -> list:
    """Remove lectures that are in the list twice. The FIRST one stays (it
    keeps its number and name) and takes over subject / order / notebook /
    fingerprint from the copies if it has none. Returns the removed ones as
    [(old 1-based number, lecture, number it was a copy of), ...]."""
    items = sess_load(uid)
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if find(i) != find(j) and _same_lecture_items(items[i], items[j]):
                a, b = find(i), find(j)
                parent[max(a, b)] = min(a, b)      # the first one is the root
    removed, drop = [], set()
    for j in range(len(items)):
        r = find(j)
        if r == j:
            continue
        drop.add(j)
        keep = items[r]
        for k in ("subject", "order", "fp", "notebook"):
            if items[j].get(k) and not keep.get(k):
                keep[k] = items[j][k]
        removed.append((j + 1, items[j], r + 1))
    if removed:
        _json_save(_sess_path(uid),
                   [it for i, it in enumerate(items) if i not in drop])
    return removed


@_guarded(lambda uid, *a, **k: _sess_path(uid))
def sess_clear(uid):
    _json_save(_sess_path(uid), [])


def _trash_path(uid) -> str:
    return os.path.join(_store_dir(), f"trash_{int(uid)}.json")


@_guarded(lambda uid, *a, **k: _trash_path(uid))
def trash_save(uid, picked):
    """Remember the last removed lectures so /undo can bring them back.
    picked = [(1-based position, lecture dict), ...]"""
    _json_save(_trash_path(uid),
               [{"i": i, "lec": lec} for i, lec in picked])


@_guarded(lambda uid, *a, **k: (_sess_path(uid), _trash_path(uid)))
def undo_restore(uid) -> list:
    """Put the last removed lectures back. Returns their names."""
    trash = _json_load(_trash_path(uid), [])
    if not isinstance(trash, list) or not trash:
        return []
    items = sess_load(uid)
    have = {it.get("name") for it in items}
    back = []
    for t in sorted(trash, key=lambda x: x.get("i", 0)):
        lec = t.get("lec") or {}
        if lec.get("name") in have or len(items) >= MAX_LECTURES:
            continue
        items.insert(min(max(int(t.get("i", 1)) - 1, 0), len(items)), lec)
        have.add(lec.get("name"))
        back.append(lec.get("data", {}).get("title") or lec.get("name"))
    _json_save(_sess_path(uid), items)
    _json_save(_trash_path(uid), [])
    return back


# ----------------------------------------- lecture order inside a subject
# The order the student took the lectures in college. Detected from the
# file name / title ("Lecture 3", "L3", "محاضرة 3", "03 - Anemia") unless
# the student set it with /order (stored in the lecture as "order").
_ORDER_WORD = re.compile(
    r"(?<![A-Za-z\u0600-\u06FF])"
    r"(?:lectures?|lecs?|lect|l|محاضرة|محاضره|م)"
    r"[\s\-_.#:()]*(\d{1,3})(?!\d)", re.I)
_ORDER_LEAD = re.compile(r"^\s*(\d{1,3})(?!\d)\s*[-_.)\s]")


def detect_order(name, title=""):
    name, title = str(name or ""), str(title or "")
    m = (_ORDER_WORD.search(name) or _ORDER_LEAD.match(name)
         or _ORDER_WORD.search(title))
    return int(m.group(1)) if m else None


def lec_order(lec):
    v = lec.get("order")
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    return detect_order(lec.get("name"), (lec.get("data") or {}).get("title"))


def order_sort(sessions, idxs):
    """Indexes sorted by lecture order; lectures with no number go last, in
    the order they were added."""
    def key(i):
        o = lec_order(sessions[i])
        return (o is None, o or 0, i)
    return sorted(idxs, key=key)


def ordered_all(sessions):
    """Every lecture: subjects A-Z, each subject in the student's order."""
    groups = {}
    for i, lec in enumerate(sessions):
        groups.setdefault(_subject_key(lec.get("subject")), []).append(i)
    out = []
    for k in sorted(groups, key=lambda k: (k == "", k)):
        out += order_sort(sessions, groups[k])
    return out


def find_subject(sessions, name):
    """(label, [indexes in the student's order]) when exactly one subject
    matches, else (None, [subject names to suggest])."""
    key = _subject_key(name)
    labels = {}
    for lec in sessions:
        s = str(lec.get("subject") or "").strip()
        if s and lec.get("name") != MISSED_NAME:
            labels.setdefault(_subject_key(s), s)
    if key:
        hits = [k for k in labels if k == key] or \
               [k for k in labels if key in k]
        if len(hits) == 1:
            k = hits[0]
            idxs = [i for i, l in enumerate(sessions)
                    if _subject_key(l.get("subject")) == k
                    and l.get("name") != MISSED_NAME]
            return labels[k], order_sort(sessions, idxs)
    return None, sorted(labels.values(), key=str.lower)


@_guarded(lambda uid, *a, **k: _sess_path(uid))
def sess_set_order(uid, mapping):
    """mapping: lecture name -> number (None = back to automatic)."""
    items = sess_load(uid)
    for it in items:
        n = it.get("name")
        if n in mapping:
            if mapping[n] is None:
                it.pop("order", None)
            else:
                it["order"] = int(mapping[n])
    _json_save(_sess_path(uid), items)


def search_notes(sessions, text, limit=8):
    """Offline keyword search over every question and answer. No AI."""
    words = [w for w in re.split(r"\s+", text.lower().strip()) if w]
    hits = []
    for n, lec in enumerate(sessions, start=1):
        d = lec.get("data", {})
        title = d.get("title") or lec.get("name", "")
        for sec in d.get("sections", []):
            for it in sec.get("items", []):
                hay = f"{it.get('q', '')} {it.get('a', '')}".lower()
                score = sum(1 for w in words if w in hay)
                if score == len(words):
                    hits.append((score + (1 if it.get("star") else 0),
                                 n, title, it))
    hits.sort(key=lambda x: -x[0])
    return hits[:limit], len(hits)


def count_questions(sessions) -> int:
    return sum(len(sec.get("items", []))
               for lec in sessions
               for sec in lec.get("data", {}).get("sections", []))


# ---- quiz helpers
# Subjects that get their own buttons under /list. A subject counts as
# medical when one of its words starts with one of these stems.
# Add more stems here if a subject of yours is missing its buttons.
MEDICAL_STEMS = (
    "anatom", "histolog", "embryolog", "physiolog", "biochem", "patholog",
    "microbiolog", "parasitolog", "pharmacolog", "immunolog", "forensic",
    "toxicolog", "community", "epidemiolog", "public", "medicine", "medical",
    "surger", "surgical", "pediatric", "paediatric", "obstetric",
    "gynecolog", "gynaecolog", "ophthalmolog", "dermatolog", "psychiatr",
    "neurolog", "neuroscien", "radiolog", "hematolog", "haematolog",
    "cardiolog", "genetic", "anesthe", "anaesthe", "orthop", "urolog",
    "nephrolog", "endocrin", "gastro", "pulmon", "oncolog", "rheumat",
    "emergency", "biophysic", "virolog", "bacteriolog", "mycolog",
    "cytolog", "clinical", "otolaryng", "dental",
)


def is_medical_subject(subj) -> bool:
    words = re.findall(r"[a-z]+", str(subj or "").lower())
    return any(w == "ent" or w.startswith(MEDICAL_STEMS) for w in words)


def lec_id(name) -> str:
    """Short stable id of a lecture for button data (Telegram allows only
    64 bytes there). Stays valid when other lectures are removed."""
    return hashlib.md5(str(name).encode("utf-8")).hexdigest()[:10]


def subject_flag(subj) -> str:
    """Short stable code for a subject, used in quiz flags / button data."""
    key = re.sub(r"\s+", " ", str(subj or "")).strip().lower()
    return "g" + hashlib.md5(key.encode("utf-8")).hexdigest()[:6]


def quiz_pool(sessions, flag="a"):
    """All (lecture, section, item) indexes. flag 's' = starred only,
    'l3' = lecture 3 only, 'g<code>' = one subject only."""
    pool = []
    only = None
    if isinstance(flag, str) and flag[:1] == "l" and flag[1:].isdigit():
        only = int(flag[1:]) - 1        # "l3" = lecture number 3 only
    subj_only = (flag if isinstance(flag, str) and len(flag) == 7
                 and flag[0] == "g" else None)
    for li, lec in enumerate(sessions):
        if only is not None and li != only:
            continue
        if subj_only and subject_flag(lec.get("subject")) != subj_only:
            continue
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
@_guarded(lambda *a, **k: os.path.join(_store_dir(), "stats.json"))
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


_RT_CACHE = (None, (), ())   # replaced as ONE tuple: safe across threads


def rt_load():
    """(ids, names) of users added with /allow. Called for every update, so
    the file is only re-read when it really changed."""
    global _RT_CACHE
    path = _rt_path()
    try:
        st = os.stat(path)
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        sig = None
    cached = _RT_CACHE
    if sig is None or sig != cached[0]:
        d = _json_load(path, {})
        cached = (sig, tuple(d.get("ids", [])),
                  tuple(str(n).lower() for n in d.get("names", [])))
        _RT_CACHE = cached
    return set(cached[1]), set(cached[2])


def parse_user_token(tok):
    """'@name' / 'name' -> ('name', 'name'); '12345' -> ('id', 12345)."""
    tok = (tok or "").strip().lstrip("@").replace("https://t.me/", "")
    if not tok:
        return None, None
    return ("id", int(tok)) if tok.isdigit() else ("name", tok.lower())


@_guarded(lambda *a, **k: _rt_path())
def rt_change(tok, add: bool) -> str:
    kind, val = parse_user_token(tok)
    if not kind:
        return ""
    ids, names = rt_load()
    target = ids if kind == "id" else names
    (target.add if add else target.discard)(val)
    _json_save(_rt_path(), {"ids": sorted(ids), "names": sorted(names)})
    return str(val)


# ------------------------------------------- spaced repetition (weak spots)
INTERVALS = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16}  # days until the next review


def qid_of(item) -> str:
    q = str(item.get("q", "")).strip().lower().encode()
    return hashlib.sha1(q).hexdigest()[:10]


def _prog_path(uid) -> str:
    return os.path.join(_store_dir(), f"progress_{int(uid)}.json")


def progress_load(uid) -> dict:
    d = _json_load(_prog_path(uid), {})
    return d if isinstance(d, dict) else {}


def _streak_path(uid) -> str:
    return os.path.join(_store_dir(), f"streak_{int(uid)}.json")


@_guarded(lambda uid, *a, **k: _streak_path(uid))
def streak_mark(uid, today=None):
    """Count one answered question for today (kept for the last 60 days)."""
    today = today or _today()
    path = _streak_path(uid)
    days = _json_load(path, {})
    if not isinstance(days, dict):
        days = {}
    days[today] = int(days.get(today, 0)) + 1
    for old in sorted(days)[:-60]:
        days.pop(old, None)
    _json_save(path, days)


def streak_info(uid, today=None):
    """(current streak in days, [(date, count) for the last 7 days])."""
    today = today or _today()
    days = _json_load(_streak_path(uid), {})
    if not isinstance(days, dict):
        days = {}
    d0 = datetime.strptime(today, "%Y-%m-%d")
    week = []
    for k in range(6, -1, -1):
        d = (d0 - timedelta(days=k)).strftime("%Y-%m-%d")
        week.append((d, int(days.get(d, 0))))
    # a streak survives until the end of today even if you have not studied yet
    cur = d0 if days.get(today) else d0 - timedelta(days=1)
    streak = 0
    while days.get(cur.strftime("%Y-%m-%d")):
        streak += 1
        cur -= timedelta(days=1)
    return streak, week


@_guarded(lambda uid, *a, **k: _prog_path(uid))
def progress_record(uid, qid, knew, today=None):
    today = today or _today()
    try:
        streak_mark(uid, today)
    except Exception:
        pass  # a streak problem must never block studying
    prog = progress_load(uid)
    rec = prog.get(qid) or {"box": 1, "seen": 0, "miss": 0, "due": today}
    rec["seen"] += 1
    if knew:
        rec["box"] = min(5, rec["box"] + 1)
    else:
        rec["box"] = 1
        rec["miss"] += 1
    due = datetime.strptime(today, "%Y-%m-%d") + timedelta(
        days=INTERVALS[rec["box"]])
    rec["due"] = due.strftime("%Y-%m-%d")
    prog[qid] = rec
    _json_save(_prog_path(uid), prog)


def item_weight(rec, today) -> float:
    """How much we want to ask this question now."""
    if not rec:
        return 3.0                      # never seen
    if rec.get("due", today) <= today:
        return 5.0 if rec.get("box", 1) <= 1 else 2.5   # due for review
    return 0.3                          # learned recently


def quiz_pick(sessions, flag, progress, today=None, rng=random):
    """Pick one (lecture, section, item) index, favouring weak/due ones."""
    today = today or _today()
    pool = quiz_pool(sessions, flag)
    if not pool:
        return None
    weights = []
    for li, si, ii in pool:
        it = sessions[li]["data"]["sections"][si]["items"][ii]
        weights.append(item_weight(progress.get(qid_of(it)), today))
    return rng.choices(pool, weights=weights, k=1)[0]


def weighted_sample(sessions, flag, progress, n, today=None, rng=random):
    """n different questions, favouring weak/due ones."""
    today = today or _today()
    pool = quiz_pool(sessions, flag)
    picks = []
    weights = []
    for li, si, ii in pool:
        it = sessions[li]["data"]["sections"][si]["items"][ii]
        weights.append(item_weight(progress.get(qid_of(it)), today))
    while pool and len(picks) < n:
        k = rng.choices(range(len(pool)), weights=weights, k=1)[0]
        picks.append(pool.pop(k))
        weights.pop(k)
    return picks


def weak_groups(sessions, progress):
    """[(lecture title, [items])] for questions you keep forgetting."""
    groups = []
    for lec in sessions:
        d = lec.get("data", {})
        items = []
        for sec in d.get("sections", []):
            for it in sec.get("items", []):
                rec = progress.get(qid_of(it))
                if rec and rec.get("seen", 0) > 0 and rec.get("box", 1) <= 2:
                    items.append(it)
        if items:
            groups.append((d.get("title") or lec.get("name", ""), items))
    return groups


def progress_summary(sessions, progress):
    """(total, new, learning, known)"""
    total = new = learning = known = 0
    for li, si, ii in quiz_pool(sessions, "a"):
        it = sessions[li]["data"]["sections"][si]["items"][ii]
        rec = progress.get(qid_of(it))
        total += 1
        if not rec:
            new += 1
        elif rec.get("box", 1) >= 4:
            known += 1
        else:
            learning += 1
    return total, new, learning, known


# ------------------------------------------------------ /ask (search notes)
_STOP = set("the and for with what whats are was were how why when which "
            "that this from have has had does did not you your can will "
            "about into than then them they their there".split())


def _tokens(text) -> set:
    return {w for w in re.findall(r"[a-z0-9]{3,}", str(text).lower())
            if w not in _STOP}


def retrieve(sessions, question, top=40, max_chars=60000):
    """Most relevant notes for the question: [(title, item)].
    If nothing matches (e.g. Arabic question) falls back to the starred
    notes first, then the rest, up to max_chars."""
    qt = _tokens(question)
    scored, everything = [], []
    for lec in sessions:
        d = lec.get("data", {})
        title = d.get("title") or lec.get("name", "")
        for sec in d.get("sections", []):
            for it in sec.get("items", []):
                text = f"{it.get('q', '')} {it.get('a', '')}"
                score = len(qt & _tokens(text))
                everything.append((title, it))
                if score:
                    scored.append((score, title, it))
    if scored:
        scored.sort(key=lambda x: -x[0])
        return [(t, it) for _, t, it in scored[:top]]
    everything.sort(key=lambda x: not x[1].get("star"))
    out, size = [], 0
    for title, it in everything:
        size += len(it.get("q", "")) + len(it.get("a", ""))
        if size > max_chars:
            break
        out.append((title, it))
    return out


ASK_PROMPT = """You are a study assistant for a medical student. Answer the
question using ONLY the notes below (exam notes made from the student's
lectures). Rules:
- If the notes do not contain the answer, say exactly: "Not covered in your
  lectures." and stop. Do not use outside knowledge.
- Answer in the language of the question (keep medical terms in English).
- Be short and exam-ready. End with the sources, like: (Neisseria, p.12).

NOTES:
{notes}

QUESTION: {question}"""


def format_notes(hits) -> str:
    lines = []
    for title, it in hits:
        page = f", p.{it['page']}" if it.get("page") else ""
        lines.append(f"[{title}{page}] Q: {it.get('q', '')} "
                     f"A: {str(it.get('a', '')).replace(chr(10), ' ; ')}")
    return "\n".join(lines)


def ask_gemini(question, hits, status=None) -> str:
    client = _get_client()
    prompt = ASK_PROMPT.format(notes=format_notes(hits),
                               question=question[:500])
    key = hashlib.sha256(("ask|" + prompt).encode()).hexdigest()[:40]
    hit = _cache_get(key)                 # same question, same notes: free
    if isinstance(hit, dict) and hit.get("t"):
        return hit["t"]
    config = types.GenerateContentConfig(max_output_tokens=2000)

    def parse(text):
        text = (text or "").strip()
        if not text:
            raise ValueError("Empty answer")
        return text

    res = _run_models(client, [prompt], config, parse, status, think=True)
    _cache_put(key, {"t": res})
    return res


# ---------------------------------------------------------- mock exam
GRADE_PROMPT = """You are a fair medical examiner. For every item you get an
exam question, the model answer, and the student's answer (typed text or an
audio recording, Arabic or English - transcribe audio first).
Grade each student answer from 0 to 10 against the model answer: give marks
for every key point that is present (different wording is fine). List the key
points the student missed (short, English). Use ONLY the model answer; do not
add outside facts. If there is no answer, the score is 0.
Return ONLY JSON:
{"results": [{"n": int, "score": int, "heard": str, "missed": [str],
              "comment": str}]}
"heard" = a short transcript or summary (max 150 chars) of what the student
said; "comment" = one short line."""


def _parse_grades(text, count):
    data = json.loads(re.sub(r"^```(?:json)?|```$", "",
                             (text or "").strip()).strip())
    res = {}
    for r in data.get("results", []):
        try:
            n = int(r.get("n"))
            score = max(0, min(10, int(r.get("score"))))
        except (TypeError, ValueError):
            continue
        res[n] = {"score": score,
                  "heard": str(r.get("heard", ""))[:200],
                  "missed": [str(x) for x in (r.get("missed") or [])][:6],
                  "comment": str(r.get("comment", ""))[:200]}
    if not res:
        raise ValueError("No grades returned")
    return [res.get(i + 1, {"score": 0, "heard": "", "missed": [],
                            "comment": "Not graded"})
            for i in range(count)]


def grade_exam(items, answers, status=None):
    """items = [(title, item)], answers = [None | ("text", s) |
    ("audio", bytes, mime)]. Returns one grade dict per item."""
    client = _get_client()
    contents = [GRADE_PROMPT]
    for i, ((title, it), ans) in enumerate(zip(items, answers), start=1):
        contents.append(f"\n--- Item {i} ---\nQuestion: {it['q']}\n"
                        f"Model answer: {it['a']}\nStudent answer:")
        if ans is None:
            contents.append("[no answer]")
        elif ans[0] == "text":
            contents.append(str(ans[1])[:3000])
        else:
            contents.append(types.Part.from_bytes(data=ans[1],
                                                  mime_type=ans[2]))
    config = types.GenerateContentConfig(
        response_mime_type="application/json", max_output_tokens=6000)
    return _run_models(client, contents, config,
                       lambda t: _parse_grades(t, len(items)), status)


def exam_report(items, grades) -> str:
    total = sum(g["score"] for g in grades)
    maximum = 10 * len(items)
    pct = round(100 * total / maximum) if maximum else 0
    lines = [f"Mock exam result: {total}/{maximum} ({pct}%)\n"]
    for i, ((title, it), g) in enumerate(zip(items, grades), start=1):
        lines.append(f"{i}) {g['score']}/10 - {it['q']}")
        if g["missed"]:
            lines.append("   Missed: " + "; ".join(g["missed"]))
        if g["comment"]:
            lines.append("   " + g["comment"])
        lines.append("")
    lines.append("Weak answers will come up more often in /quiz. "
                 "See them all with /weak.")
    return "\n".join(lines)


def split_message(text, limit=3800):
    """Split a long text at line breaks to fit Telegram's message limit."""
    parts, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > limit and cur:
            parts.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        parts.append(cur)
    return parts


# ------------------------------------------------------ study plan (/plan)
def parse_exam_date(text, today):
    """'2026-12-20', '20/12', '20-12-2026' or just '10' (days from now)."""
    t = (text or "").strip()
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t)
    try:
        if m:
            return date(int(m[1]), int(m[2]), int(m[3]))
        m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})(?:[/-](\d{4}))?", t)
        if m:
            year = int(m[3]) if m[3] else today.year
            d = date(year, int(m[2]), int(m[1]))
            if not m[3] and d < today:
                d = date(year + 1, int(m[2]), int(m[1]))
            return d
        if re.fullmatch(r"\d{1,3}", t):
            return today + timedelta(days=int(t))
    except ValueError:
        return None
    return None


def plan_slices(n, days):
    """Split n lectures over `days` days as evenly as possible."""
    days = max(1, days)
    base, extra = divmod(n, days)
    out, start = [], 0
    for d in range(days):
        size = base + (1 if d < extra else 0)
        out.append((start, start + size))
        start += size
    return out


def _lec_line(lec) -> str:
    d = lec.get("data", {})
    return (f"- {d.get('title') or lec.get('name', '')} "
            f"({count_questions([lec])} questions)")


def plan_day_text(plan, sessions, today):
    """What to do today. plan = {'exam': 'YYYY-MM-DD', 'start': '...'}"""
    exam = datetime.strptime(plan["exam"], "%Y-%m-%d").date()
    start = datetime.strptime(plan["start"], "%Y-%m-%d").date()
    left = (exam - today).days
    if left < 0:
        return "Your exam date has passed. Use /plan to set a new one."
    if left == 0:
        return ("Exam day! Last look: /last_hour and /quiz_star.\n"
                "Good luck!")
    if left == 1:
        return ("Final review day (exam tomorrow):\n"
                "- /last_hour - the most important points\n"
                "- /quiz_star - highlighted questions\n"
                "- /weak - what you keep forgetting\n"
                "Then sleep well.")
    study_days = max(1, (exam - start).days - 1)
    k = min(max(0, (today - start).days), study_days - 1)
    a, b = plan_slices(len(sessions), study_days)[k]
    head = f"Study day {k + 1} of {study_days} ({left} days to the exam)"
    if a == b:
        body = "No new lecture today: review with /quiz and /weak."
    else:
        body = "Today's lectures:\n" + "\n".join(
            _lec_line(l) for l in sessions[a:b])
        body += "\n\nThen 10 minutes of /quiz."
    return f"{head}\n{body}"


def plan_schedule_text(plan, sessions):
    exam = datetime.strptime(plan["exam"], "%Y-%m-%d").date()
    start = datetime.strptime(plan["start"], "%Y-%m-%d").date()
    study_days = max(0, (exam - start).days - 1)
    lines = [f"Exam: {exam.strftime('%a %d %b %Y')}\n"]
    if study_days and sessions:
        for k, (a, b) in enumerate(plan_slices(len(sessions), study_days)):
            day = start + timedelta(days=k)
            names = ", ".join(
                (l.get("data", {}).get("title") or l.get("name", ""))
                for l in sessions[a:b]) or "review (/quiz, /weak)"
            lines.append(f"{day.strftime('%a %d %b')}: {names}")
    elif not sessions:
        lines.append("Send me your lectures and the schedule will fill in.")
    if study_days or (exam - start).days == 1:
        final = exam - timedelta(days=1)
        lines.append(f"{final.strftime('%a %d %b')}: final review "
                     "(/last_hour, /quiz_star, /weak)")
    lines.append("\nI will remind you every day at 9:00 (Cairo time). "
                 "/plan_off to stop.")
    return "\n".join(lines)


def _plans_path() -> str:
    return os.path.join(_store_dir(), "plans.json")


def plans_load() -> dict:
    d = _json_load(_plans_path(), {})
    return d if isinstance(d, dict) else {}


def plan_set(uid, exam: date, start: date):
    plans = plans_load()
    plans[str(uid)] = {"exam": exam.isoformat(), "start": start.isoformat(),
                       "last_sent": ""}
    _json_save(_plans_path(), plans)


def plan_off(uid) -> bool:
    plans = plans_load()
    had = plans.pop(str(uid), None) is not None
    _json_save(_plans_path(), plans)
    return had


async def send_due_reminders(bot, now=None):
    """Send today's plan to everyone who has not got it yet (after 9:00)."""
    now = now or _now_cairo()
    if now.hour < 9:
        return 0
    today = now.strftime("%Y-%m-%d")
    plans = plans_load()
    sent = 0
    for uid, plan in list(plans.items()):
        if plan.get("last_sent") == today:
            continue
        exam = datetime.strptime(plan["exam"], "%Y-%m-%d").date()
        if (exam - now.date()).days < -1:
            plans.pop(uid, None)       # old plan: forget it
            continue
        text = plan_day_text(plan, sess_load(uid), now.date())
        try:
            await bot.send_message(chat_id=int(uid),
                                   text="Daily study plan\n\n" + text)
            sent += 1
        except Exception as e:
            logger.warning("Reminder to %s failed: %s", uid, e)
        plan["last_sent"] = today
    _json_save(_plans_path(), plans)
    return sent


# ------------------------------------------------------- share (/share)
SHARE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
SHARE_DAYS = 30


def _share_dir() -> str:
    d = os.path.join(_store_dir(), "shares")
    os.makedirs(d, exist_ok=True)
    return d


def share_create(uid, indexes=None) -> str:
    """Snapshot of (some of) the user's lectures. Returns the code."""
    sessions = sess_load(uid)
    if indexes:
        sessions = [sessions[i - 1] for i in indexes
                    if 1 <= i <= len(sessions)]
    if not sessions:
        return ""
    code = "".join(secrets.choice(SHARE_ALPHABET) for _ in range(8))
    _json_save(os.path.join(_share_dir(), code + ".json"),
               {"owner": uid, "created": _today(), "lectures": sessions})
    return code


def share_join(uid, code):
    """Import a shared snapshot. Returns (added, skipped, error)."""
    code = re.sub(r"[^A-Z0-9]", "", str(code).upper())
    if len(code) != 8:
        return 0, 0, "Invalid code."
    snap = _json_load(os.path.join(_share_dir(), code + ".json"), None)
    if not snap:
        return 0, 0, "Code not found."
    created = datetime.strptime(snap.get("created", _today()), "%Y-%m-%d")
    if (datetime.now() - created).days > SHARE_DAYS:
        return 0, 0, "This code has expired."
    mine = sess_load(uid)
    names = {l.get("name") for l in mine}
    added = skipped = 0
    for lec in snap.get("lectures", []):
        name = lec.get("name", "lecture")
        data = lec.get("data", {})
        if any(l.get("name") == name and l.get("data") == data
               for l in mine):
            skipped += 1               # you already have this exact lecture
            continue
        if name in names:
            name += " (shared)"
        if name in names or len(mine) >= MAX_LECTURES:
            skipped += 1
            continue
        mine.append({"name": name, "data": data})
        names.add(name)
        added += 1
    _json_save(_sess_path(uid), mine)
    return added, skipped, ""


# ------------------------------- missed questions / review / progress / status
MISSED_NAME = "Missed exam questions"
REVIEW_HOUR = 17        # evening review reminder starts at this hour (Cairo)
REVIEW_LAST_HOUR = 22   # ...and is not sent after this hour

MISSED_PROMPT = """You are a study assistant for a medical student. The student
got this question in a real exam. Answer it using ONLY the notes below (exam
notes made from the student's lectures).
Rules:
- If the notes do not contain enough to answer it, set "covered" to false
  and "a" to "".
- Otherwise write a short exam-ready model answer in English: telegraphic,
  1-6 lines, use " & " or " - " between points, no bullets, no bold. For
  comparisons use one line per side, e.g. "Emetic: ...".
- Use plain ASCII only (beta, alpha, ->, >=, +/-).
Return ONLY JSON: {{"covered": bool, "a": str}}

NOTES:
{notes}

QUESTION: {question}"""


def _parse_missed(text):
    data = json.loads(re.sub(r"^```(?:json)?|```$", "",
                             (text or "").strip()).strip())
    if not isinstance(data, dict):
        raise ValueError("Not a JSON object")
    covered = (data.get("covered") is True
               or str(data.get("covered")).lower() == "true")
    answer = str(data.get("a", "")).strip()
    if covered and not answer:
        raise ValueError("Empty answer")
    return {"covered": covered and bool(answer), "a": answer}


def missed_gemini(question, hits, status=None) -> dict:
    client = _get_client()
    prompt = MISSED_PROMPT.format(notes=format_notes(hits),
                                  question=question[:500])
    key = hashlib.sha256(("missed|" + prompt).encode()).hexdigest()[:40]
    hit = _cache_get(key)
    if isinstance(hit, dict) and isinstance(hit.get("d"), dict) and hit["d"]:
        return hit["d"]
    config = types.GenerateContentConfig(
        response_mime_type="application/json", max_output_tokens=1500)
    res = _run_models(client, [prompt], config, _parse_missed, status)
    if isinstance(res, dict) and res:
        _cache_put(key, {"d": res})
    return res


@_guarded(lambda uid, *a, **k: _sess_path(uid))
def missed_add(uid, question, answer) -> int:
    """Save an exam question in the special 'Missed exam questions' lecture.
    Returns how many missed questions are saved, or -1 if the collection
    is full."""
    items = sess_load(uid)
    entry = next((l for l in items if l.get("name") == MISSED_NAME), None)
    if entry is None:
        if len(items) >= MAX_LECTURES:
            return -1
        entry = {"name": MISSED_NAME,
                 "data": {"title": MISSED_NAME,
                          "sections": [{"heading": "Asked in exams",
                                        "items": []}],
                          "mnemonics": [], "key_points": []}}
        items.append(entry)
    new = {"q": question.strip(), "a": answer.strip(), "star": True,
           "page": None, "alts": []}
    bucket = _missed_bucket(entry, "Asked in exams")
    for i, old in enumerate(bucket):
        if qid_of(old) == qid_of(new):     # same question again: update
            bucket[i] = new
            break
    else:
        bucket.append(new)
    _json_save(_sess_path(uid), items)
    return len(bucket)


# ---- daily review reminder (questions that are due)
def _reviews_path() -> str:
    return os.path.join(_store_dir(), "reviews.json")


def reviews_load() -> dict:
    d = _json_load(_reviews_path(), {})
    return d if isinstance(d, dict) else {}


def review_set(uid, on: bool):
    reviews = reviews_load()
    if on:
        reviews.setdefault(str(uid), {"last_sent": ""})
    else:
        reviews.pop(str(uid), None)
    _json_save(_reviews_path(), reviews)


def due_count(sessions, progress, today) -> int:
    """Questions you have seen before whose review day has come."""
    due = 0
    for li, si, ii in quiz_pool(sessions, "a"):
        it = sessions[li]["data"]["sections"][si]["items"][ii]
        rec = progress.get(qid_of(it))
        if rec and rec.get("due", today) <= today:
            due += 1
    return due


async def send_review_reminders(bot, now=None):
    """Evening message to users who turned it on AND have questions due."""
    now = now or _now_cairo()
    if not REVIEW_HOUR <= now.hour < REVIEW_LAST_HOUR:
        return 0
    today = now.strftime("%Y-%m-%d")
    marks, sent = [], 0
    for uid, rec in list(reviews_load().items()):
        if rec.get("last_sent") == today:
            continue
        marks.append(uid)
        due = due_count(sess_load(uid), progress_load(uid), today)
        if not due:
            continue
        try:
            await bot.send_message(
                chat_id=int(uid),
                text=f"Review time: {due} question(s) are due for review "
                     "today.\nStart with /quiz (due and weak ones come up "
                     "most). /review off to stop these messages.")
            sent += 1
        except Exception as e:
            logger.warning("Review reminder to %s failed: %s", uid, e)
    if marks:
        fresh = reviews_load()      # /review may have changed it meanwhile
        for uid in marks:
            if uid in fresh:
                fresh[uid]["last_sent"] = today
        _json_save(_reviews_path(), fresh)
    return sent


# ---- /progress
def lecture_stats(sessions, progress):
    """[(lecture number, title, total, known, weak, new)]"""
    out = []
    for n, lec in enumerate(sessions, start=1):
        d = lec.get("data", {})
        title = d.get("title") or lec.get("name", "")
        total = known = weak = new = 0
        for sec in d.get("sections", []):
            for it in sec.get("items", []):
                rec = progress.get(qid_of(it))
                total += 1
                if not rec:
                    new += 1
                elif rec.get("box", 1) >= 4:
                    known += 1
                elif rec.get("box", 1) <= 2:
                    weak += 1
        out.append((n, title, total, known, weak, new))
    return out


def progress_text(sessions, progress) -> str:
    rows = [r for r in lecture_stats(sessions, progress) if r[2]]
    if not rows:
        return "No questions yet. Send lecture PDFs first."

    def pct(r):
        return round(100 * r[3] / r[2])

    total = sum(r[2] for r in rows)
    known = sum(r[3] for r in rows)
    weak = sum(r[4] for r in rows)
    new = sum(r[5] for r in rows)
    lines = [f"Your progress: {round(100 * known / total)}% known "
             f"({known} of {total} questions)",
             f"Weak: {weak} | Not seen yet: {new}\n"]
    first = sorted((r for r in rows if pct(r) < 100),
                   key=lambda r: (pct(r), -r[4]))[:3]
    if first:
        lines.append("Study first:")
        for r in first:
            lines.append(f"{r[0]}- {r[1]}: {pct(r)}% known, {r[4]} weak, "
                         f"{r[5]} not seen")
        lines.append("")
    lines.append("All lectures:")
    for r in rows:
        lines.append(f"{r[0]}- {r[1]}: {pct(r)}% ({r[3]}/{r[2]})")
    lines.append("\nKnown = you answered it right several times in a row "
                 "in /quiz or /exam.")
    return "\n".join(lines)


# ---- /status (owner)
def _dir_size(path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _ago(seconds) -> str:
    m = int(seconds // 60)
    if m < 1:
        return "just now"
    return f"{m} min ago" if m < 90 else f"{m // 60} h ago"


def status_report(jobs) -> str:
    base = _store_dir()
    users = lectures = 0
    for f in os.listdir(base):
        if re.fullmatch(r"session_\d+\.json", f):
            data = _json_load(os.path.join(base, f), [])
            if isinstance(data, list) and data:
                users += 1
                lectures += len(data)
    if _backup_chat() is None:
        backup = "NOT configured (set BACKUP_CHAT_ID)"
    elif _BK["restore_failed"]:
        backup = "PAUSED: restore failed at start"
    elif _BK["ok_t"]:
        backup = "last OK " + _ago(time.time() - _BK["ok_t"])
    else:
        backup = "none sent yet since the bot started"
    return (f"Users with lectures: {users}\n"
            f"Lectures saved: {lectures}\n"
            f"Data folder: {_dir_size(base) / 1048576:.1f} MB\n"
            f"Queue: {jobs['running']} running, {jobs['waiting']} waiting\n"
            f"Backup: {backup}\n"
            f"Plans: {len(plans_load())} | "
            f"Review reminders: {len(reviews_load())}\n\n"
            + stats_text())


# ------------------------- queue that survives restarts + owner alerts
STUCK_ALERT_SECONDS = _env_int("STUCK_ALERT_MINUTES", 10) * 60
MAX_RESUMES = 2          # a job that keeps crashing the bot is dropped


def _pending_path() -> str:
    return os.path.join(_store_dir(), "pending_jobs.json")


@_guarded(lambda *a, **k: _pending_path())
def pending_add(job):
    data = _json_load(_pending_path(), {})
    if not isinstance(data, dict):
        data = {}
    data[job["id"]] = job
    _json_save(_pending_path(), data)


@_guarded(lambda *a, **k: _pending_path())
def pending_remove(job_id):
    data = _json_load(_pending_path(), {})
    if isinstance(data, dict) and data.pop(job_id, None) is not None:
        _json_save(_pending_path(), data)


@_guarded(lambda *a, **k: _pending_path())
def pending_bump(job_id):
    """attempts += 1 and return the job (None if it is gone)."""
    data = _json_load(_pending_path(), {})
    job = data.get(job_id) if isinstance(data, dict) else None
    if job is not None:
        job["attempts"] = int(job.get("attempts", 0)) + 1
        _json_save(_pending_path(), data)
    return job


def pending_all():
    data = _json_load(_pending_path(), {})
    return list(data.values()) if isinstance(data, dict) else []


def _owners_path() -> str:
    return os.path.join(_store_dir(), "owners.json")


@_guarded(lambda *a, **k: _owners_path())
def owners_remember(uid):
    """The bot can only message a person who wrote to it first, so the
    owner's numeric id is saved the first time he sends anything."""
    data = _json_load(_owners_path(), [])
    if not isinstance(data, list):
        data = []
    if uid not in data:
        data.append(uid)
        _json_save(_owners_path(), data)


def owner_ids() -> set:
    ids = set(_allowed_users()[0])
    saved = _json_load(_owners_path(), [])
    if isinstance(saved, list):
        ids |= {int(x) for x in saved if str(x).lstrip("-").isdigit()}
    return ids


async def owner_alert(bot, text):
    """Telegram message to the owner(s). Never raises."""
    for oid in owner_ids():
        try:
            await bot.send_message(oid, text[:3900])
        except Exception:
            logger.warning("Owner alert to %s failed", oid)


class JobCancelled(BaseException):
    """The user pressed the Cancel button. A BaseException on purpose: the
    retry loops that catch Exception must not swallow it."""


_CANCEL = {}      # button token -> {"uids": set of user ids, "fn": callable}
JOB_CANCEL = {}   # upload job id -> (threading.Event, asyncio.Event)


def _cancel_markup(token, label="\u26D4 Cancel"):
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton(label, callback_data=f"cx|{token}")]])


def _swallow(fut):
    """A worker thread that finishes after its job was cancelled must not
    log 'exception was never retrieved'."""
    if not fut.cancelled():
        fut.exception()


async def _race(fut, stop_evt, timeout=None, grace=0):
    """await fut (a task), but stop waiting the moment stop_evt is set
    (JobCancelled) or after `timeout` seconds (asyncio.TimeoutError). A
    worker THREAD cannot be killed: it is told to stop (its next status
    call raises JobCancelled) and, with grace=N, we wait up to N seconds
    for it before going on, so memory is free again."""
    stop = asyncio.ensure_future(stop_evt.wait())
    try:
        done, _ = await asyncio.wait({fut, stop}, timeout=timeout,
                                     return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop.cancel()
    if fut in done:
        return fut.result()
    fut.add_done_callback(_swallow)
    if stop in done:
        if grace:
            await asyncio.wait({fut}, timeout=grace)
        raise JobCancelled()
    raise asyncio.TimeoutError()


class _Gate:
    """`async with _Gate(semaphore, cancel_event)`: like `async with
    semaphore`, but waiting in the queue ends with JobCancelled as soon as
    the user cancels."""

    def __init__(self, sem, evt):
        self.sem, self.evt = sem, evt

    async def __aenter__(self):
        acq = asyncio.ensure_future(self.sem.acquire())
        stop = asyncio.ensure_future(self.evt.wait())
        try:
            await asyncio.wait({acq, stop},
                               return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            if acq.done() and not acq.cancelled():
                self.sem.release()
            else:
                acq.cancel()
            raise
        finally:
            stop.cancel()
        if not acq.done() or acq.cancelled():
            acq.cancel()
            raise JobCancelled()
        return self

    async def __aexit__(self, *exc):
        self.sem.release()


class BatchView:
    """ONE status message for all the files a chat sent together."""
    ICON = {"wait": "\U0001F552", "run": "\u23F3",
            "done": "\u2705", "fail": "\u274C", "stop": "\u26D4"}

    def __init__(self, bot, chat_id):
        self.bot, self.chat_id = bot, chat_id
        self.loop = asyncio.get_running_loop()
        self.files = {}              # key -> {"name", "state", "detail"}
        self.msg = None
        self.ready = asyncio.Event()
        self.dirty = False
        self._flusher = None
        self._last = None
        self.header = ""
        self.tail = ""
        self.saved = 0
        self.size = None
        self.token = secrets.token_hex(4)     # the Cancel button
        self.uids = set()
        _CANCEL[self.token] = {"uids": self.uids, "fn": self.cancel_all}

    # ---- state (event-loop thread)
    def add(self, key, name, detail="In the queue...", uid=None):
        self.files[key] = {"name": name, "state": "wait", "detail": detail}
        if uid is not None:
            self.uids.add(uid)
        self.touch()

    def cancel_all(self) -> int:
        """The Cancel button: every file of this message that has not
        finished stops (running ones at their next step)."""
        n = 0
        for key, f in self.files.items():
            if f["state"] in ("wait", "run"):
                ev = JOB_CANCEL.get(key)
                if ev:
                    ev[0].set()
                    ev[1].set()
                f["state"], f["detail"] = "stop", "Cancelled"
                n += 1
        self.touch()
        return n

    def _markup(self):
        live = sum(1 for f in self.files.values()
                   if f["state"] in ("wait", "run"))
        if not live:
            return None
        return _cancel_markup(self.token,
                              "\u26D4 Cancel" if live == 1
                              else "\u26D4 Cancel all")

    def set(self, key, state=None, detail=None):
        f = self.files.get(key)
        if not f:
            return
        if f["state"] == "stop":
            return                      # cancelled: nothing changes it now
        if f["state"] in ("done", "fail") and state is None:
            return                      # a late progress note
        if state:
            f["state"] = state
        if detail is not None:
            f["detail"] = detail
        self.touch()

    def note(self, key, text):         # safe from any thread
        self.loop.call_soon_threadsafe(self.set, key, None, text)

    @property
    def finished(self) -> bool:
        return bool(self.files) and all(
            f["state"] in ("done", "fail", "stop")
            for f in self.files.values())

    # ---- text
    def render(self) -> str:
        fs = list(self.files.values())
        n = len(fs)
        count = lambda s: sum(1 for f in fs if f["state"] == s)
        if n == 1:
            f = fs[0]
            text = f"{self.ICON[f['state']]} {f['name'][:60]}"
            if f["detail"]:
                text += "\n" + f["detail"][:300]
        else:
            parts = [f"{count('done')}/{n} done"]
            for s, label in (("run", "running"), ("wait", "waiting"),
                             ("fail", "failed"), ("stop", "cancelled")):
                if count(s):
                    parts.append(f"{count(s)} {label}")
            lines = ["\U0001F4E5 " + ", ".join(parts), ""]
            for f in fs[:25]:
                line = f"{self.ICON[f['state']]} {f['name'][:35]}"
                if f["state"] != "done" and f["detail"]:
                    line += " - " + f["detail"][:60]
                lines.append(line)
            if n > 25:
                lines.append(f"... and {n - 25} more")
            text = "\n".join(lines)
        if self.header:
            text = self.header + "\n\n" + text
        if self.finished:
            if self.saved and self.size is not None:
                text += (f"\n\nSaved. Your collection has {self.size} "
                         "lecture(s). /list to see them, /merge for "
                         "study summaries.")
            if self.tail:
                text += "\n" + self.tail
        return text[:4000]

    # ---- Telegram
    async def start(self):
        try:
            text, mk = self.render(), self._markup()
            self.msg = await self.bot.send_message(self.chat_id, text,
                                                   reply_markup=mk)
            self._last = (text, bool(mk))
        except Exception:
            logger.warning("Could not send the status message",
                           exc_info=True)
        finally:
            self.ready.set()

    def touch(self):
        self.dirty = True
        if self._flusher is None or self._flusher.done():
            self._flusher = asyncio.ensure_future(self._flush())

    async def _flush(self):
        await self.ready.wait()
        if self.msg is None:
            return
        while self.dirty:
            self.dirty = False
            text, mk = self.render(), self._markup()
            if (text, bool(mk)) != self._last:
                self._last = (text, bool(mk))
                try:      # no markup = the Cancel button disappears
                    await self.msg.edit_text(text, reply_markup=mk)
                except Exception as ex:
                    if "not modified" not in str(ex).lower():
                        logger.debug("Status edit failed: %s", ex)
            if mk is None and self.finished:
                _CANCEL.pop(self.token, None)
            await asyncio.sleep(1.5)       # Telegram edit rate limit


# ------------------------------------------------ backup (survive wipes)
# Layer 1 (automatic): a zip of the whole data folder is sent to a private
#   Telegram group and pinned. If the host wipes the disk, the bot restores
#   the pinned zip when it starts.
# Layer 2 (manual): every user can get his own data file with /backup and
#   bring it back with /restore.
BACKUP_MAX_BYTES = 19 * 1024 * 1024   # bots can only DOWNLOAD up to 20 MB
BACKUP_MIN_GAP = 600                  # seconds between automatic backups
USER_ZIP_MAX = 15 * 1024 * 1024
_HASH_JSON = re.compile(r"^[0-9a-f]{40}\.json$")   # Gemini cache files
_BK = {"sig": None, "t": 0.0, "last_msg": None, "restore_failed": False,
       "ok_t": 0.0}


def _bk_lock():
    # created lazily, inside the running event loop
    if "lock" not in _BK:
        _BK["lock"] = asyncio.Lock()
    return _BK["lock"]


def _log_chat():
    """Telegram group that gets a silent copy of every file sent by users
    other than the owner (LOG_CHAT_ID env var; empty = feature off)."""
    raw = os.environ.get("LOG_CHAT_ID", "").strip()
    if not raw:
        return None
    return int(raw) if raw.lstrip("-").isdigit() else raw


def _backup_chat():
    raw = os.environ.get("BACKUP_CHAT_ID", "").strip()
    if not raw:
        return None
    return int(raw) if raw.lstrip("-").isdigit() else raw


def _backup_files(skip_cache=False):
    """[(full path, path inside the zip)] of everything worth saving."""
    base = _store_dir()
    out = []
    for root, _, files in os.walk(base):
        for fn in files:
            if (fn.endswith((".tmp", ".session", ".session-journal"))
                    or fn in ("usage.json", "pending_jobs.json",
                              "bulk_jobs.json")):
                continue
            if skip_cache and _HASH_JSON.match(fn):
                continue
            p = os.path.join(root, fn)
            out.append((p, os.path.relpath(p, base)))
    out.sort(key=lambda x: x[1])
    return out


def _has_data() -> bool:
    return any(f.startswith("session_") for f in os.listdir(_store_dir()))


def _store_signature() -> str:
    """Changes whenever any saved file changes."""
    h = hashlib.sha1()
    for p, rel in _backup_files():
        try:
            st = os.stat(p)
        except OSError:
            continue
        h.update(f"{rel}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


def make_backup_zip() -> bytes:
    """Zip of the data folder. If it is too big, the Gemini cache (which
    can be rebuilt) is left out first."""
    data = b""
    for skip_cache in (False, True):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p, rel in _backup_files(skip_cache):
                try:
                    z.write(p, rel)
                except OSError:
                    pass
        data = buf.getvalue()
        if len(data) <= BACKUP_MAX_BYTES:
            break
    return data


def restore_zip_bytes(data: bytes) -> int:
    """Unpack a backup into the data folder. Returns the file count."""
    base = os.path.realpath(_store_dir())
    n = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            target = os.path.realpath(os.path.join(base, info.filename))
            if not target.startswith(base + os.sep):
                continue          # never write outside the data folder
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            n += 1
    return n


async def backup_now(bot, force=False, min_gap=BACKUP_MIN_GAP) -> str:
    """Send the zip to the backup group and pin it.
    Returns 'ok', 'skipped' or a short error text. Never raises."""
    chat = _backup_chat()
    if chat is None:
        return "BACKUP_CHAT_ID is not set"
    if _BK["restore_failed"]:
        return "restore failed at start, backups paused (fix it, restart)"
    try:
        async with _bk_lock():
            if not _has_data():
                return "skipped"   # never replace a good backup with nothing
            sig = await asyncio.to_thread(_store_signature)
            if not force and (sig == _BK["sig"]
                              or time.time() - _BK["t"] < min_gap):
                return "skipped"
            try:
                data = await asyncio.to_thread(make_backup_zip)
                stamp = _now_cairo().strftime("%Y-%m-%d_%H-%M")
                msg = await bot.send_document(
                    chat, io.BytesIO(data), filename=f"backup_{stamp}.zip",
                    caption=f"Backup {stamp} ({len(data) // 1024} KB)")
                await bot.pin_chat_message(
                    chat, msg.message_id, disable_notification=True)
                old = _BK["last_msg"]
                if old:
                    try:
                        await bot.unpin_chat_message(chat, message_id=old)
                    except Exception:
                        pass
                _BK.update(sig=sig, t=time.time(), last_msg=msg.message_id,
                           ok_t=time.time())
                logger.info("Backup sent (%s KB)", len(data) // 1024)
                return "ok"
            except Exception as e:
                _BK["t"] = time.time()    # retry after the minimum gap
                logger.warning("Backup failed: %s", e)
                return str(e)[:200]
    except Exception as e:
        logger.warning("Backup error: %s", e)
        return str(e)[:200]


async def restore_if_empty(bot) -> str:
    """At start-up: if the data folder is empty, restore the pinned zip.
    Never raises."""
    chat = _backup_chat()
    if chat is None:
        return "no backup group configured"
    try:
        if _has_data():
            return "local data found, nothing to restore"
        info = await bot.get_chat(chat)
        pinned = info.pinned_message
        if not pinned or not pinned.document:
            return "no backup found yet (first run)"
        tg_file = await pinned.document.get_file()
        data = bytes(await tg_file.download_as_bytearray())
        n = await asyncio.to_thread(restore_zip_bytes, data)
        _BK["sig"] = await asyncio.to_thread(_store_signature)
        _BK["last_msg"] = pinned.message_id
        return f"restored {n} files from the pinned backup"
    except Exception as e:
        # do not let an empty folder overwrite the good backup later
        _BK["restore_failed"] = True
        logger.error("Restore failed: %s", e)
        return f"restore FAILED: {str(e)[:200]}"


# ---- per-user backup file (/backup, /restore)
def user_backup_zip(uid) -> bytes:
    buf = io.BytesIO()
    plan = plans_load().get(str(uid))
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("meta.json", json.dumps({"version": 1,
                                            "date": _today()}))
        z.writestr("session.json", json.dumps(sess_load(uid)))
        z.writestr("progress.json", json.dumps(progress_load(uid)))
        if plan:
            z.writestr("plan.json", json.dumps(plan))
    return buf.getvalue()


def _zip_json(z, name):
    if name not in z.namelist():
        return None
    if z.getinfo(name).file_size > USER_ZIP_MAX:
        raise ValueError("a file inside the zip is too big")
    return json.loads(z.read(name).decode("utf-8"))


def user_restore_zip(uid, data: bytes):
    """Merge a /backup zip into this user's data (nothing is deleted).
    Returns (lectures added, skipped, progress records, plan restored)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        sessions = _zip_json(z, "session.json")
        progress = _zip_json(z, "progress.json") or {}
        plan = _zip_json(z, "plan.json")
    if not isinstance(sessions, list):
        raise ValueError("this is not a file made by /backup")

    mine = sess_load(uid)
    have = {l.get("name") for l in mine}
    added = skipped = 0
    for lec in sessions:
        try:
            name = str(lec["name"])[:100]
            clean = _validate(lec["data"])   # same checks as new lectures
        except Exception:
            skipped += 1
            continue
        if name in have or len(mine) >= MAX_LECTURES:
            skipped += 1
            continue
        entry = {"name": name, "data": clean}
        if isinstance(lec.get("notebook"), dict):
            try:
                entry["notebook"] = _clean_notebook(lec["notebook"])
            except Exception:
                pass                 # a bad notebook never blocks a lecture
        mine.append(entry)
        have.add(name)
        added += 1
    _json_save(_sess_path(uid), mine)

    cur = progress_load(uid)
    recs = 0
    if isinstance(progress, dict):
        for qid, rec in progress.items():
            try:
                rec = {"box": min(5, max(1, int(rec["box"]))),
                       "seen": int(rec["seen"]), "miss": int(rec["miss"]),
                       "due": str(rec["due"])[:10]}
                datetime.strptime(rec["due"], "%Y-%m-%d")
            except Exception:
                continue
            old = cur.get(str(qid))
            if not old or old.get("seen", 0) < rec["seen"]:
                cur[str(qid)] = rec
                recs += 1
        _json_save(_prog_path(uid), cur)

    plan_ok = False
    plans = plans_load()
    if isinstance(plan, dict) and str(uid) not in plans:
        try:
            datetime.strptime(str(plan["exam"]), "%Y-%m-%d")
            datetime.strptime(str(plan["start"]), "%Y-%m-%d")
            plans[str(uid)] = {"exam": str(plan["exam"]),
                               "start": str(plan["start"]),
                               "last_sent": ""}
            _json_save(_plans_path(), plans)
            plan_ok = True
        except Exception:
            pass
    return added, skipped, recs, plan_ok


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


# =====================================================================
# v13 additions
#   * "Explain simply" button under a quiz answer      (explain_gemini)
#   * /mcq  multiple-choice questions from your notes  (mcq_*)
#   * /listen  a ~5 minute audio summary               (listen_*, tts_*)
#   * /slides  recording + lecture PDF in one notebook (combo_*)
# =====================================================================

# ------------------------------------------------ explain it simply
EXPLAIN_LANG = os.environ.get("EXPLAIN_LANG", "ar").strip().lower()
EXPLAIN_LABELS = {"ar": ("ليه", "مثال", "احفظها"),
                  "en": ("Why", "Example", "Remember")}
EXPLAIN_LANG_RULE = {
    "ar": ("Write in simple Egyptian Arabic, like a friend explaining. "
           "Keep ALL medical terms, drug names and abbreviations in English "
           "letters inside the Arabic sentence."),
    "en": "Write in simple, clear English.",
}

EXPLAIN_PROMPT = """You are a friendly tutor for a medical student who is
confused by an exam question. Explain the answer in EXACTLY 3 short lines
(each line at most 30 words):
{l1}: the reason behind the answer, in plain simple words.
{l2}: one simple example, analogy or tiny clinical picture that makes it click.
{l3}: a memory trick (use a mnemonic from the NOTES if one fits, otherwise
make a short one).
Rules:
- Use ONLY facts found in the QUESTION, ANSWER and NOTES below. No outside
  facts.
- {lang}
- Plain text only: no markdown, no asterisks, no bullets, no numbering. Start
  each line with its label followed by a colon.

QUESTION: {q}

ANSWER: {a}

NOTES (from the same lecture):
{notes}"""


def find_item_by_qid(sessions, qid):
    """(lecture index, section index, item index) of the saved question
    with this id, or None."""
    for li, lec in enumerate(sessions):
        for si, sec in enumerate((lec.get("data") or {}).get("sections", [])):
            for ii, it in enumerate(sec.get("items", [])):
                if qid_of(it) == qid:
                    return li, si, ii
    return None


def lecture_context(lec, si=None, skip_qid=None, max_chars=6000) -> str:
    """Notes of ONE lecture for the explanations: the items of the same
    section first, then its mnemonics and key points."""
    d = (lec or {}).get("data") or {}
    secs = d.get("sections", [])
    order = list(range(len(secs)))
    if si is not None and 0 <= si < len(secs):
        order.remove(si)
        order.insert(0, si)
    lines = []
    for k in order:
        sec = secs[k]
        for it in sec.get("items", []):
            if skip_qid and qid_of(it) == skip_qid:
                continue
            a = str(it.get("a", "")).replace("\n", " ; ")[:500]
            lines.append(f"[{sec.get('heading', '')}] Q: {it.get('q', '')} "
                         f"A: {a}")
    for mn in d.get("mnemonics", []):
        lines.append(f"Mnemonic ({mn.get('topic', '')}): "
                     f"{mn.get('mnemonic', '')} = {mn.get('meaning', '')}")
    for kp in d.get("key_points", []):
        lines.append(f"Key point: {kp}")
    out, size = [], 0
    for ln in lines:
        size += len(ln) + 1
        if size > max_chars:
            break
        out.append(ln)
    return "\n".join(out)


def _plain_text(text) -> str:
    """Model text -> plain lines (no markdown marks)."""
    t = re.sub(r"[*`#_]{1,3}", "", str(text or ""))
    t = re.sub(r"^\s*[-•]\s+", "", t, flags=re.M)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return "\n".join(lines)


def explain_gemini(question, answer, notes, status=None) -> str:
    """3 short lines: why / example / memory trick. Cached by content."""
    lang = EXPLAIN_LANG if EXPLAIN_LANG in EXPLAIN_LABELS else "ar"
    l1, l2, l3 = EXPLAIN_LABELS[lang]
    prompt = EXPLAIN_PROMPT.format(
        l1=l1, l2=l2, l3=l3, lang=EXPLAIN_LANG_RULE[lang],
        q=str(question)[:1500], a=str(answer)[:1500],
        notes=(notes or "(none)")[:6000])
    key = hashlib.sha256(prompt.encode()).hexdigest()[:40]
    cached = _cache_get(key)
    if isinstance(cached, dict) and cached.get("t"):
        return cached["t"]

    def parse(text):
        t = _plain_text(text)
        if len(t.splitlines()) < 2 or len(t) < 20:
            raise ValueError("Explanation too short")
        return t[:1200]

    config = types.GenerateContentConfig(max_output_tokens=1500)
    res = _run_models(_get_client(), [prompt], config, parse, status,
                      think=True)
    _cache_put(key, {"t": res})
    return res


# ------------------------------------------------------------- /mcq
MCQ_DEFAULT = 5
MCQ_MAX = 10
MCQ_LETTERS = "ABCDE"
MCQ_BUCKET = "MCQ mistakes"      # section of the 'Missed exam questions' lecture
MCQ_BUCKET_MAX = 300

MCQ_PROMPT = """You are a medical-school exam writer. Write multiple-choice
questions (MCQs, single best answer, FIVE options) from the numbered SOURCES
below. They are exam notes made from the student's own lectures.

Rules:
- Write exactly ONE MCQ for every SOURCE (keep its number in "src").
- When the topic allows it (diseases, microbes, drugs, pathology, anatomy of
  a lesion) write the stem as a short CLINICAL CASE: age, sex, presentation
  and one or two key findings, then the question. For a pure basic-science
  fact a direct question is fine. The stem is 1 to 4 sentences. Never reveal
  the answer in the stem.
- Exactly 5 options. Plain text, WITHOUT letters in front (the bot adds
  A to E). Only ONE option is correct. The 4 wrong options must be plausible
  and of the same kind as the right one (other organisms, drugs, mechanisms,
  diagnoses...). Never use "all of the above" or "none of the above".
- The CORRECT answer and the "why" must come from the notes (the SOURCE and
  its RELATED notes). Wrong options may use ordinary medical knowledge.
- "answer" is the letter of the correct option: A, B, C, D or E. Spread the
  correct letters around.
- "why": ONE line (max 30 words): why the right answer is right and, if
  there is room, why the closest wrong option is wrong.
- English. Plain ASCII only (write beta, alpha, ->, >=, +/-).

Return ONLY JSON:
{{"questions": [{{"src": int, "stem": str, "options": [str, str, str, str,
str], "answer": "A", "why": str}}]}}

{sources}"""


def _mcq_sources_text(sessions, picks, related=5, max_chars=45000) -> str:
    parts, size = [], 0
    for k, (li, si, ii) in enumerate(picks, start=1):
        lec = sessions[li]
        d = lec.get("data") or {}
        sec = d["sections"][si]
        it = sec["items"][ii]
        a = str(it.get("a", "")).replace("\n", " ; ")[:900]
        block = [f"SOURCE {k} [{d.get('title') or lec.get('name', '')}"
                 f" / {sec.get('heading', '')}]",
                 f"Q: {it.get('q', '')}", f"A: {a}", "RELATED:"]
        n = 0
        for jj, other in enumerate(sec.get("items", [])):
            if jj == ii:
                continue
            block.append(f"- Q: {other.get('q', '')} A: "
                         f"{str(other.get('a', '')).replace(chr(10), ' ; ')[:300]}")
            n += 1
            if n >= related:
                break
        text = "\n".join(block)
        size += len(text)
        if size > max_chars:
            break
        parts.append(text)
    return "\n\n".join(parts)


def _parse_mcq(text, n_src):
    data = _json_text(text)
    arr = data.get("questions") if isinstance(data, dict) else data
    out = []
    for x in arr or []:
        if not isinstance(x, dict):
            continue
        stem = _clean(str(x.get("stem", ""))).strip()
        opts = [re.sub(r"^\(?[A-Ea-e][\).:]\s+", "", _clean(str(o)).strip())
                for o in (x.get("options") or [])]
        ans = str(x.get("answer", "")).strip().upper()[:1]
        why = _clean(str(x.get("why", ""))).strip()
        if (not stem or len(opts) != 5 or any(not o for o in opts)
                or len({o.lower() for o in opts}) != 5
                or ans not in MCQ_LETTERS or not why
                or any("of the above" in o.lower() for o in opts)):
            continue
        src = x.get("src")
        src = int(src) if str(src).isdigit() and 1 <= int(src) <= n_src \
            else None
        out.append({"stem": stem[:900], "options": [o[:200] for o in opts],
                    "ans": MCQ_LETTERS.index(ans), "why": why[:400],
                    "src": src})
    if not out:
        raise ValueError("Model returned no usable MCQs")
    return {"questions": out}


def mcq_generate(sessions, picks, status=None, n_opts=4) -> list:
    """One Gemini call -> a list of MCQs (options shuffled again on every
    call, so a cached answer never gives the same letters twice)."""
    prompt = MCQ_PROMPT.format(sources=_mcq_sources_text(sessions, picks))
    key = hashlib.sha256(prompt.encode()).hexdigest()[:40]
    res = _cache_get(key)
    if not (isinstance(res, dict) and res.get("questions")):
        config = types.GenerateContentConfig(
            response_mime_type="application/json", max_output_tokens=9000)
        res = _run_models(_get_client(), [prompt], config,
                          lambda t: _parse_mcq(t, len(picks)), status,
                          think=True)
        _cache_put(key, res)
    qs = []
    for q in res["questions"]:
        q = dict(q)
        right = q["options"][q["ans"]]
        opts = list(q["options"])
        if n_opts == 4:          # drop one wrong option at random
            opts.remove(random.choice([o for o in opts if o != right]))
        random.shuffle(opts)
        q["options"], q["ans"] = opts, opts.index(right)
        k = q.get("src")
        if k and 1 <= k <= len(picks):
            li, si, ii = picks[k - 1]
            lec = sessions[li]
            it = lec["data"]["sections"][si]["items"][ii]
            q["src_qid"] = qid_of(it)
            q["lecture"] = (lec.get("data") or {}).get("title") \
                or lec.get("name", "")
        q["pick"] = None
        qs.append(q)
    return qs


def _mcq_path(uid) -> str:
    return os.path.join(_store_dir(), f"mcq_{int(uid)}.json")


# ---- per-user settings (kept until the user changes them)
SETTINGS_DEFAULT = {"options": 4, "anonymous": True}
MCQ_POLLS_MAX = 2000


def _settings_path(uid) -> str:
    return os.path.join(_store_dir(), f"settings_{int(uid)}.json")


def settings_load(uid) -> dict:
    d = _json_load(_settings_path(uid), {})
    out = dict(SETTINGS_DEFAULT)
    if isinstance(d, dict):
        if d.get("options") in (4, 5):
            out["options"] = d["options"]
        if isinstance(d.get("anonymous"), bool):
            out["anonymous"] = d["anonymous"]
    return out


@_guarded(lambda uid, *a, **k: _settings_path(uid))
def settings_set(uid, key, value) -> dict:
    d = settings_load(uid)
    d[key] = value
    _json_save(_settings_path(uid), d)
    return d


def _polls_path() -> str:
    return os.path.join(_store_dir(), "mcq_polls.json")


def poll_map_get(poll_id):
    """[uid, set id, question number, chat id] of a poll the bot sent."""
    d = _json_load(_polls_path(), {})
    return d.get(str(poll_id)) if isinstance(d, dict) else None


@_guarded(lambda *a, **k: _polls_path())
def poll_map_add(poll_id, uid, sid, i, chat_id):
    d = _json_load(_polls_path(), {})
    if not isinstance(d, dict):
        d = {}
    d[str(poll_id)] = [int(uid), sid, int(i), int(chat_id)]
    for old in list(d)[:-MCQ_POLLS_MAX]:
        del d[old]
    _json_save(_polls_path(), d)


def mcq_poll_parts(q, i, n):
    """(text to send before the poll or None, poll question, poll options).
    Telegram limits: question 300 characters, each option 100."""
    stem = f"MCQ {i + 1}/{n}\n{q['stem']}"
    long_opts = any(len(o) > 100 for o in q["options"])
    if len(stem) <= 300 and not long_opts:
        return None, stem, list(q["options"])
    if not long_opts:
        return mcq_text(q, i, n).split("\n\n" + MCQ_LETTERS[0] + ") ")[0], \
            f"MCQ {i + 1}/{n}", list(q["options"])
    return mcq_text(q, i, n)[:4000], f"MCQ {i + 1}/{n}", \
        list(MCQ_LETTERS[:len(q["options"])])


def mcq_load(uid) -> dict:
    d = _json_load(_mcq_path(uid), {})
    return d if isinstance(d, dict) else {}


@_guarded(lambda uid, *a, **k: _mcq_path(uid))
def mcq_new(uid, qs) -> str:
    sid = secrets.token_hex(3)
    _json_save(_mcq_path(uid), {"id": sid, "qs": qs, "score": 0,
                                "date": _today()})
    return sid


@_guarded(lambda uid, *a, **k: _mcq_path(uid))
def mcq_answer(uid, sid, i, k):
    """Record the tap once. Returns None for a stale button, else
    (question, first_time, set)."""
    d = mcq_load(uid)
    qs = d.get("qs") or []
    if d.get("id") != sid or not 0 <= i < len(qs):
        return None
    q = qs[i]
    if q.get("pick") is not None:
        return q, False, d
    if not 0 <= k < len(q["options"]):
        return None
    q["pick"] = k
    if k == q["ans"]:
        d["score"] = int(d.get("score", 0)) + 1
    _json_save(_mcq_path(uid), d)
    return q, True, d


def mcq_text(q, i, n, reveal=False) -> str:
    head = f"MCQ {i + 1}/{n}"
    if q.get("lecture"):
        head += f"  -  {q['lecture']}"
    lines = [head, "", q["stem"], ""]
    for k, o in enumerate(q["options"]):
        mark = ""
        if reveal:
            if k == q["ans"]:
                mark = "  \u2705"
            elif k == q.get("pick"):
                mark = "  \u274C"
        lines.append(f"{MCQ_LETTERS[k]}) {o}{mark}")
    if reveal:
        right = MCQ_LETTERS[q["ans"]]
        ok = q.get("pick") == q["ans"]
        lines += ["", ("\u2705 Correct!" if ok
                       else f"\u274C Wrong. The answer is {right}."),
                  f"Why: {q['why']}"]
        if not ok:
            lines.append("Saved in your weak list (/weak, /quiz_star).")
    return "\n".join(lines)


def mcq_item(q) -> dict:
    """The MCQ as a saved question (for the weak list / quiz)."""
    opts = "\n".join(f"{MCQ_LETTERS[k]}) {o}"
                     for k, o in enumerate(q["options"]))
    right = MCQ_LETTERS[q["ans"]]
    return {"q": q["stem"] + "\n" + opts,
            "a": f"{right}) {q['options'][q['ans']]}\n{q['why']}",
            "star": True, "page": None, "alts": []}


def _missed_bucket(entry, heading):
    """The item list of one section of the 'Missed exam questions' lecture
    (the section is created when it is missing)."""
    for sec in entry["data"]["sections"]:
        if sec.get("heading") == heading:
            return sec["items"]
    sec = {"heading": heading, "items": []}
    entry["data"]["sections"].append(sec)
    return sec["items"]


@_guarded(lambda uid, *a, **k: _sess_path(uid))
def mcq_missed_add(uid, q):
    """Save a wrongly answered MCQ in the 'Missed exam questions' lecture
    (section 'MCQ mistakes'). Returns the saved item, or None if the
    collection is full."""
    items = sess_load(uid)
    entry = next((l for l in items if l.get("name") == MISSED_NAME), None)
    if entry is None:
        if len(items) >= MAX_LECTURES:
            return None
        entry = {"name": MISSED_NAME,
                 "data": {"title": MISSED_NAME, "sections": [],
                          "mnemonics": [], "key_points": []}}
        items.append(entry)
    new = mcq_item(q)
    bucket = _missed_bucket(entry, MCQ_BUCKET)
    first = new["q"].split("\n")[0]
    for i, old in enumerate(bucket):
        if str(old.get("q", "")).split("\n")[0] == first:
            bucket[i] = new                    # same case again: update
            break
    else:
        bucket.append(new)
        del bucket[:-MCQ_BUCKET_MAX]
    _json_save(_sess_path(uid), items)
    return new


def mcq_pick_sources(sessions, flag, progress, n):
    """Questions for the MCQs: weak / due ones first. Saved MCQ mistakes
    are never used as a source (they are MCQs already)."""
    picks = weighted_sample(sessions, flag, progress, n * 3)
    out = []
    for li, si, ii in picks:
        if sessions[li].get("name") == MISSED_NAME:
            continue
        it = sessions[li]["data"]["sections"][si]["items"][ii]
        if len(str(it.get("a", "")).strip()) < 8:
            continue
        out.append((li, si, ii))
        if len(out) >= n:
            break
    return out


# ----------------------------------------------------------- /listen
LISTEN_MINUTES = _env_int("LISTEN_MINUTES", 5)
LISTEN_WORDS_PER_MIN = _env_int("LISTEN_WORDS_PER_MIN", 135)
LISTEN_LANG = os.environ.get("LISTEN_LANG", "ar").strip().lower()
TTS_VOICE = os.environ.get("TTS_VOICE", "Kore").strip() or "Kore"
TTS_DEFAULT_MODELS = ("gemini-2.5-flash-preview-tts",
                      "gemini-2.5-pro-preview-tts")
TTS_TIMEOUT = _env_int("TTS_TIMEOUT", 240)
TTS_CHUNK_CHARS = _env_int("TTS_CHUNK_CHARS", 1100)
TTS_PAUSE_SEC = 0.35
LISTEN_LANG_RULE = {
    "ar": ("Write the script in simple Egyptian Arabic, like a friend "
           "explaining. Keep ALL medical terms, drug names and abbreviations "
           "in English (Latin letters) inside the Arabic sentences; do not "
           "translate them."),
    "en": "Write the script in simple, clear English.",
}

LISTEN_PROMPT = """You are a warm, clear teacher recording a short AUDIO
REVISION for a medical student who will listen while walking. Write the
SCRIPT that will be read aloud: about {words} words (about {minutes}
minutes), made from the exam notes below of {what}.

Rules:
- Use ONLY the notes. No outside facts. Start with what is most important
  ([!] = stressed by the doctor) and cover as much of the material as fits.
- Spoken style: short sentences and a natural flow. Say the 3 to 5 most
  exam-critical facts twice (a quick "remember this"). Say mnemonics out
  loud and explain them. Write numbers and abbreviations the way they are
  said.
- No headings, no lists, no bullets, no markdown, no symbols, no emojis, no
  stage directions, no sound effects.
- {lang}
- End with a recap of 3 short sentences.

Return ONLY JSON: {{"title": str (short English title), "script": str}}

NOTES:
{notes}"""

_TTS_CACHE = {"t": 0.0, "v": None}
_TTS_QUOTA = {"msg": ""}   # last "per day" 429 from a speech model


def _parse_listen(text):
    data = _json_text(text)
    if not isinstance(data, dict):
        raise ValueError("Not a JSON object")
    script = re.sub(r"[*#`_]+", "", str(data.get("script", ""))).strip()
    if len(script) < 300:
        raise ValueError("Script too short")
    return {"title": str(data.get("title") or "").strip()[:100],
            "script": script[:12000]}


def listen_script(label, lecs, minutes=None, status=None) -> dict:
    """{"title", "script"}: a spoken revision of one subject / lecture."""
    minutes = minutes or LISTEN_MINUTES
    notes = _study_notes(lecs, brief=True)
    if len(notes) < 4000:                       # little stressed material
        notes = _study_notes(lecs, brief=False)
    notes = notes[:STUDY_MAX_CHARS]
    lang = LISTEN_LANG if LISTEN_LANG in LISTEN_LANG_RULE else "ar"
    prompt = LISTEN_PROMPT.format(
        words=minutes * LISTEN_WORDS_PER_MIN, minutes=minutes,
        what=label, lang=LISTEN_LANG_RULE[lang], notes=notes)
    key = hashlib.sha256(prompt.encode()).hexdigest()[:40]
    cached = _cache_get(key)
    if isinstance(cached, dict) and cached.get("script"):
        return cached
    config = types.GenerateContentConfig(
        response_mime_type="application/json", max_output_tokens=9000)
    res = _run_models(_get_client(), [prompt], config, _parse_listen, status,
                      think=True)
    _cache_put(key, res)
    return res


def _tts_candidates(client) -> list:
    """Speech models: TTS_MODELS env, else what this API key can list
    (names with 'tts'), else the known defaults."""
    env = os.environ.get("TTS_MODELS", "").strip()
    if env:
        return [m.strip() for m in env.split(",") if m.strip()]
    if _TTS_CACHE["v"] and time.time() - _TTS_CACHE["t"] < 3600:
        return list(_TTS_CACHE["v"])
    found = []
    try:
        def _list():
            names = []
            for m in client.models.list():
                name = (m.name or "").replace("models/", "")
                if name.startswith("gemini-") and "tts" in name:
                    names.append(name)
            return names
        found = _call_with_deadline(_list, 20)
    except Exception as e:
        logger.warning("Could not list speech models: %s", e)
    found = sorted(found, reverse=True)
    found.sort(key=lambda m: "flash" not in m)          # flash first
    result = found or list(TTS_DEFAULT_MODELS)
    _TTS_CACHE.update(t=time.time(), v=result)
    return list(result)


def _tts_audio(resp):
    """(pcm bytes, sample rate) from a speech answer."""
    for cand in getattr(resp, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in (getattr(content, "parts", None) or []):
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline else None
            if not data:
                continue
            mime = str(getattr(inline, "mime_type", "") or "")
            if data[:4] == b"RIFF":                      # a WAV file
                import wave
                with wave.open(io.BytesIO(data), "rb") as w:
                    return w.readframes(w.getnframes()), w.getframerate()
            m = re.search(r"rate=(\d+)", mime)
            return bytes(data), int(m.group(1)) if m else 24000
    raise ValueError("The answer has no audio")


class TtsUnavailable(RuntimeError):
    """No speech model worked for this API key."""


def tts_chunk(client, text, voice=None, say=None):
    """One piece of text -> (pcm, rate, model). Tries the speech models
    one after the other; raises TtsUnavailable when none works."""
    voice = voice or TTS_VOICE
    # Only the text itself goes to the speech model. A spoken-style
    # instruction in front of it ("Read this aloud in a calm voice...") is
    # sometimes READ OUT by the model: a ~5 s sentence at the start of the
    # clip that shifts the voice away from the picture. The voice itself
    # (TTS_VOICE) already sets the tone.
    prompt = text
    cfg = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=voice))))
    last = None
    for rnd in (1, 2):
        models = [m for m in _tts_candidates(client)
                  if _DEAD_MODELS.get(m, 0) < time.time()]
        if not models and _TTS_QUOTA["msg"]:
            raise TtsUnavailable("Daily quota of the speech models is used "
                                 "up: " + _TTS_QUOTA["msg"])
        overloaded = False
        for model in models:
            for attempt in (1, 2):
                try:
                    r = _call_with_deadline(
                        lambda: client.models.generate_content(
                            model=model, contents=prompt, config=cfg),
                        TTS_TIMEOUT + HARD_EXTRA)
                    pcm, rate = _tts_audio(r)
                    if len(pcm) < 2000:
                        raise ValueError("Audio too short")
                    try:
                        tokens_add(_usage_total(
                            getattr(r, "usage_metadata", None)))
                    except Exception:
                        pass
                    return pcm, rate, model
                except Exception as e:
                    last = e
                    kind = _classify(e)
                    logger.warning("Speech model %s failed (%s): %s", model,
                                   kind, str(e)[:300])
                    if kind == "dead":
                        _DEAD_MODELS[model] = time.time() + 6 * 3600
                        break
                    if kind == "overload" and "perday" in str(e).lower():
                        # the DAY's quota of this speech model is gone:
                        # retrying only burns more requests, so skip the
                        # model for a few hours and never retry it
                        _DEAD_MODELS[model] = time.time() + 3 * 3600
                        _TTS_QUOTA["msg"] = str(e)[:300]
                        break
                    if kind in ("overload", "slow"):
                        overloaded = True
                        break
                    if kind == "glitch" and attempt == 1:
                        time.sleep(RETRY_BACKOFF + random.uniform(0, 1))
                        continue
                    break
        if not overloaded or rnd == 2:
            break
        if say:
            say("Speech servers are busy, trying again in a moment...")
        time.sleep(15)
    raise TtsUnavailable(str(last)[:300] if last else "no speech model")


def tts_split(script, limit=None) -> list:
    """Script -> pieces of about `limit` characters, cut at sentence ends."""
    limit = limit or TTS_CHUNK_CHARS
    sentences = re.split(r"(?<=[.!?\u061f\u06d4\n])\s+", script.strip())
    chunks, cur = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if cur and len(cur) + len(s) + 1 > limit:
            chunks.append(cur)
            cur = ""
        cur = (cur + " " + s).strip()
    if cur:
        chunks.append(cur)
    return chunks


def tts_render(script, say=None, voice=None):
    """Whole script -> (pcm, rate, model used, number of pieces)."""
    client = _get_client(TTS_TIMEOUT, "v1beta")
    pieces = tts_split(script)
    pcm, rate, used = [], 24000, ""
    for k, piece in enumerate(pieces, start=1):
        if say:
            say(f"Recording the audio ({k}/{len(pieces)})...")
        data, rate, used = tts_chunk(client, piece, voice, say)
        pcm.append(data)
        pcm.append(b"\x00" * (int(rate * TTS_PAUSE_SEC) * 2))
    return b"".join(pcm), rate, used, len(pieces)


def pcm_to_file(pcm, rate, base):
    """16-bit mono PCM -> (path, kind). kind: 'm4a' | 'mp3' | 'ogg' when
    ffmpeg is there (small file), else 'wav'."""
    import subprocess
    import wave
    wav = base + ".wav"
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    exe = _ffmpeg_exe()
    if exe:
        for ext, codec in ((".m4a", ["-c:a", "aac", "-b:a", "48k"]),
                           (".mp3", ["-c:a", "libmp3lame", "-b:a", "48k"]),
                           (".ogg", ["-c:a", "libopus", "-b:a", "32k"])):
            dst = base + ext
            try:
                p = subprocess.run(
                    [exe, "-nostdin", "-y", "-v", "error", "-i", wav, "-vn",
                     "-ac", "1", *codec, dst],
                    capture_output=True, timeout=300)
                if (p.returncode == 0 and os.path.exists(dst)
                        and os.path.getsize(dst) > 0):
                    os.remove(wav)
                    return dst, ext[1:]
            except Exception:
                logger.warning("ffmpeg failed for %s", ext, exc_info=True)
            if os.path.exists(dst):
                try:
                    os.remove(dst)
                except OSError:
                    pass
    return wav, "wav"


def tts_check():
    """Tiny speech call: (model name, seconds of audio)."""
    client = _get_client(TTS_TIMEOUT, "v1beta")
    pcm, rate, model = tts_chunk(client, "Hello. This is a short test.")
    return model, len(pcm) / (2.0 * rate)


# ------------------------------------------------------------- /video
VIDEO_CONCURRENCY = 1        # videos built at the same time (heaviest job)
VIDEO_BACKUP_GAP = _env_int("VIDEO_BACKUP_GAP", 120)   # s between state backups
VIDEO_CACHE_DIR = (os.environ.get("VIDEO_CACHE_DIR", "").strip()
                   or "/tmp/lecture_video_cache")   # outside the backup folder


def _chat_env(name):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return int(raw) if raw.lstrip("-").isdigit() else raw


def _video_chat():
    """VIDEO_CHAT_ID: the group where finished SCENES are parked while a
    video is made (None = no parking, the video still works)."""
    return _chat_env("VIDEO_CHAT_ID")


def _video_storage_chat():
    """VIDEO_STORAGE_ID: the group that keeps every FINISHED video (None =
    videos are not kept, every request makes a new one)."""
    return _chat_env("VIDEO_STORAGE_ID")


# Finished videos and each user's last /video request. One small JSON file
# in the data folder (so it is part of the backup); the videos themselves
# live in the storage group, here are only their Telegram file_ids.
def _vstore_path() -> str:
    return os.path.join(_store_dir(), "video_store.json")


def _vstore_load() -> dict:
    d = _json_load(_vstore_path(), {})
    if not isinstance(d, dict):
        d = {}
    if not isinstance(d.get("videos"), dict):
        d["videos"] = {}
    if not isinstance(d.get("last"), dict):
        d["last"] = {}
    return d


def vstore_get(key):
    """The finished videos of `key`, only if EVERY part is stored."""
    ent = _vstore_load()["videos"].get(key)
    if not isinstance(ent, dict):
        return None
    try:
        n = int(ent.get("n") or 0)
    except (TypeError, ValueError):
        return None
    parts = ent.get("parts") or {}
    if n < 1 or any(str(i) not in parts for i in range(1, n + 1)):
        return None
    return ent


def vstore_put_part(key, short, res, file_id):
    with _locked(_vstore_path()):
        d = _vstore_load()
        ent = d["videos"].get(key)
        if (res["part"] == 1 or not isinstance(ent, dict)
                or int(ent.get("n") or 0) != res["parts"]
                or (res.get("sb_key") and ent.get("sb") != res["sb_key"])):
            ent = {"short": short, "n": res["parts"], "parts": {}}
        if res.get("sb_key"):               # which storyboard these parts
            ent["sb"] = res["sb_key"]       # belong to (used to skip them)
        ent["ts"] = int(time.time())
        ent["parts"][str(res["part"])] = {
            "file_id": file_id, "title": res.get("title") or "",
            "seconds": int(res["seconds"]), "width": res["width"],
            "height": res["height"],
            "chapters": res.get("chapters") or []}
        d["videos"][key] = ent
        if len(d["videos"]) > 400:             # keep the file small
            old = sorted(d["videos"], key=lambda k: d["videos"][k].get(
                "ts", 0))[:len(d["videos"]) - 400]
            for k in old:
                d["videos"].pop(k, None)
        _json_save(_vstore_path(), d)


def vstore_drop(key):
    with _locked(_vstore_path()):
        d = _vstore_load()
        if d["videos"].pop(key, None) is not None:
            _json_save(_vstore_path(), d)


def vlast_set(uid, spec):
    with _locked(_vstore_path()):
        d = _vstore_load()
        d["last"][str(uid)] = spec
        _json_save(_vstore_path(), d)


def vlast_get(uid):
    spec = _vstore_load()["last"].get(str(uid))
    return spec if isinstance(spec, dict) else None


# ------------------------------------------------ /video voice engine
# Gemini speech is the most expensive part of /video: ONE request per scene
# (two for a quiz scene), and its free daily quota is tiny. VIDEO_TTS=edge
# makes the voices with the FREE Edge voices instead (pip install edge-tts,
# no key, no quota). Gemini speech is then only a fallback if Edge fails.
VIDEO_TTS = os.environ.get("VIDEO_TTS", "gemini").strip().lower()
EDGE_VOICE = (os.environ.get("EDGE_VOICE", "").strip()
              or "ar-EG-SalmaNeural")
EDGE_RATE = os.environ.get("EDGE_RATE", "").strip() or "+0%"
_EDGE = {"off_until": 0.0, "fails": 0, "warned": False}


def _edge_enabled() -> bool:
    if VIDEO_TTS != "edge" or time.time() < _EDGE["off_until"]:
        return False
    try:
        import edge_tts  # noqa: F401
    except Exception:
        if not _EDGE["warned"]:
            _EDGE["warned"] = True
            logger.warning("VIDEO_TTS=edge but the edge-tts package is "
                           "missing (pip install edge-tts): using Gemini "
                           "speech.")
        _EDGE["off_until"] = time.time() + 3600
        return False
    return True


def _edge_tts_chunk(text, voice_name):
    """text -> (16-bit mono pcm, 24000) with the free Edge voice."""
    import subprocess
    import tempfile
    import edge_tts
    exe = _ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg is needed to decode the Edge voice")
    fd, mp3 = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        async def go():
            await edge_tts.Communicate(
                text, voice_name, rate=EDGE_RATE).save(mp3)
        _call_with_deadline(lambda: asyncio.run(go()), 60)
        p = subprocess.run(
            [exe, "-nostdin", "-v", "error", "-i", mp3, "-f", "s16le",
             "-ac", "1", "-ar", "24000", "-"],
            capture_output=True, timeout=120)
        if p.returncode != 0 or len(p.stdout) < 2000:
            raise ValueError("Edge audio is empty")
        return p.stdout, 24000
    finally:
        try:
            os.remove(mp3)
        except OSError:
            pass


def video_tts_chunk(client, text, voice=None, say=None):
    """The /video voice: Edge first (free) when VIDEO_TTS=edge, Gemini
    speech otherwise or when Edge fails."""
    if _edge_enabled():
        try:
            pcm, rate = _edge_tts_chunk(text, EDGE_VOICE)
            _EDGE["fails"] = 0
            return pcm, rate, "edge"
        except Exception as e:
            _EDGE["fails"] += 1
            logger.warning("Edge voice failed (%s in a row): %s",
                           _EDGE["fails"], str(e)[:200])
            if _EDGE["fails"] >= 3:          # stop hammering a broken path
                _EDGE["off_until"] = time.time() + 600
                _EDGE["fails"] = 0
    gem_voice = None if (voice or "").startswith("edge:") else voice
    return tts_chunk(client, text, gem_voice, say)


def video_tts_blocked() -> bool:
    """True when every Gemini speech model is known to be out of daily
    quota (and Edge is not doing the voices): /video then stops BEFORE it
    spends a storyboard request on a video it cannot finish."""
    if _edge_enabled() or not _TTS_QUOTA["msg"]:
        return False
    env = os.environ.get("TTS_MODELS", "").strip()
    models = ([m.strip() for m in env.split(",") if m.strip()] if env
              else list(_TTS_CACHE["v"] or TTS_DEFAULT_MODELS))
    now = time.time()
    return bool(models) and all(_DEAD_MODELS.get(m, 0) >= now
                                for m in models)


def video_bind() -> bool:
    """Hand lecture_video the helpers it needs (it never imports main)."""
    if LV is None:
        return False
    LV.bind(run_models=_run_models, get_client=_get_client,
            tts_chunk=video_tts_chunk, tts_unavailable=TtsUnavailable,
            tts_blocked=video_tts_blocked,
            ffmpeg_exe=_ffmpeg_exe, genai_types=types,
            cache_get=_cache_get, cache_put=_cache_put,
            tokens_add=tokens_add, tts_timeout=TTS_TIMEOUT,
            voice=(("edge:" + EDGE_VOICE) if VIDEO_TTS == "edge"
                   else TTS_VOICE),
            cache_dir=VIDEO_CACHE_DIR)
    return True


class _TgCheckpoint:
    """Parks finished video scenes in a Telegram group. The file_id Telegram
    returns is the token; get() downloads the scene again from it. Called
    from the worker thread, talks to the bot on the main event loop."""

    def __init__(self, bot, chat, loop):
        self.bot, self.chat, self.loop = bot, chat, loop

    def _call(self, make_coro, timeout=240):
        for attempt in (1, 2, 3):
            fut = asyncio.run_coroutine_threadsafe(make_coro(), self.loop)
            try:
                return fut.result(timeout)
            except Exception as e:
                ra = getattr(e, "retry_after", None)       # flood control
                if ra is None or attempt == 3:
                    raise
                secs = ra.total_seconds() if hasattr(ra, "total_seconds") \
                    else float(ra)
                time.sleep(min(secs, 60) + 1)

    def put(self, key, path, caption="", kind="video"):
        """kind="video": a rendered scene. kind="doc": any small file
        (a voice .wav, a picture .png). Returns the file_id token."""
        async def go():
            with open(path, "rb") as f:
                if kind == "video":
                    m = await self.bot.send_video(
                        self.chat, f, caption=(caption or "")[:200],
                        supports_streaming=True, disable_notification=True,
                        filename=key + ".mp4", read_timeout=120,
                        write_timeout=120)
                    return m.video.file_id
                m = await self.bot.send_document(
                    self.chat, f, caption=(caption or "")[:200],
                    disable_notification=True,
                    filename=key + os.path.splitext(path)[1],
                    read_timeout=120, write_timeout=120)
            return m.document.file_id
        return self._call(go)

    def get(self, token, dest):
        async def go():
            tg_file = await self.bot.get_file(token)
            await tg_file.download_to_drive(dest)
            return True
        return self._call(go)


# ======================================================================
# BULK ENGINE: big collections (100-300 lectures) without killing the host.
#
# A "bulk" command (/merge, /comparebytables, /cheatsheet, /glossary and
# /get <subject> for a big subject) is not run as ONE huge job any more. It
# is cut into small STAGES (about BULK_CHUNK_LECTURES lectures, or about
# BULK_AI_CHARS characters of notes, each) and the stages run one after the
# other in a worker thread, so the bot stays responsive and the host never
# holds the whole collection in RAM at once.
#
#   * STREAM  - when every stage is a useful file by itself (a subject, a
#     part of a subject, a volume of tables, an album of lectures) the file is
#     sent to the student the moment it is ready.
#   * COLLECT - when the answer must be ONE thing (/merge all, a glossary
#     A-Z, a cheat sheet), every finished stage is parked in the storage
#     group (BULK_STORAGE_ID, falls back to VIDEO_CHAT_ID, then to the disk of
#     the host). At the end the stages are taken back from the storage,
#     joined, and sent. If the joined PDF is too big for Telegram it is cut
#     into volumes.
#
# Every finished stage is also written in bulk_jobs.json, so after a restart
# or a failure the same job continues from the last finished stage and a part
# that was already sent is never sent twice.
# ======================================================================
# ===== BULK ENGINE BEGIN
BULK_CHUNK_LECTURES = _env_int("BULK_CHUNK_LECTURES", 30)   # lectures per PDF part
BULK_AI_CHARS = _env_int("BULK_AI_CHARS", 45000)            # notes per Gemini call
BULK_MAX_FILE_MB = _env_int("BULK_MAX_FILE_MB", 40)         # one PDF sent to the user
BULK_DL_LIMIT_MB = 19          # a bot can download only ~20 MB back from Telegram
BULK_TABLE_VOL = _env_int("BULK_TABLE_VOL", 3)              # table chunks per PDF volume
BULK_GET_DIRECT = _env_int("BULK_GET_DIRECT", 10)           # /get: up to this many = old direct path
BULK_SUBJECT_CHUNK = _env_int("BULK_SUBJECT_CHUNK", 40)     # lectures per subject-detection call
BULK_KEEP_SEC = _env_int("BULK_KEEP_HOURS", 6) * 3600       # an unfinished job can be continued for this long


def _bulk_gap() -> float:
    try:
        return max(0.0, float(os.environ.get("BULK_SEND_GAP", "1.5") or 1.5))
    except ValueError:
        return 1.5


BULK_SEND_GAP = _bulk_gap()


class BulkCancelled(Exception):
    """The student sent /stopbulk."""


class BulkNothing(Exception):
    """Nothing to do (the message is shown to the student, no try is used)."""


class BulkFailed(Exception):
    """Some parts failed; the message is shown and the job can be continued."""


def _safe(s) -> str:
    return re.sub(r"[^\w\-]+", "_", str(s)).strip("_")[:60] or "x"


def _bulk_dir() -> str:
    d = os.path.join(os.environ.get("BULK_TMP_DIR", "/tmp"), "bulk")
    os.makedirs(d, exist_ok=True)
    return d


def _bulk_chat():
    """BULK_STORAGE_ID: the private group where finished stages are parked.
    Falls back to VIDEO_CHAT_ID (the same kind of 'stage parking' group)."""
    chat = _chat_env("BULK_STORAGE_ID")
    return chat if chat is not None else _video_chat()


def even_split(items, n):
    """Cut a list into n pieces of (almost) the same size."""
    items = list(items)
    n = max(1, min(int(n), len(items) or 1))
    k, r = divmod(len(items), n)
    out, i = [], 0
    for j in range(n):
        size = k + (1 if j < r else 0)
        out.append(items[i:i + size])
        i += size
    return [p for p in out if p]


def plan_by_count(items, max_n):
    """61 lectures with max 30 -> 21 + 20 + 20, not 30 + 30 + 1."""
    items = list(items)
    if not items:
        return []
    return even_split(items, -(-len(items) // max(1, max_n)))


def plan_by_chars(items, max_chars, size_fn):
    out, cur, size = [], [], 0
    for it in items:
        s = size_fn(it)
        if cur and size + s > max_chars:
            out.append(cur)
            cur, size = [], 0
        cur.append(it)
        size += s
    if cur:
        out.append(cur)
    return out


def _bulk_fp(lecs) -> str:
    """Identity of a group of lectures: a stage is reused only if the same
    lectures (with the same number of questions) are in it."""
    raw = "|".join(f"{l.get('name')}:{count_questions([l])}" for l in lecs)
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()[:10]


def _ranges(nums) -> str:
    """[1,2,3,5,8,9] -> '1-3, 5, 8-9'"""
    nums = sorted(set(int(n) for n in nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ", ".join(out)


def _have_pypdf() -> bool:
    try:
        import pypdf  # noqa: F401
        return True
    except ImportError:
        return False


def _pdf_merge(paths, out) -> bool:
    """Join PDFs (page by page, small RAM). False if pypdf is not installed."""
    try:
        from pypdf import PdfWriter
    except ImportError:
        return False
    w = PdfWriter()
    try:
        for p in paths:
            w.append(p)
        with open(out, "wb") as f:
            w.write(f)
    finally:
        w.close()
    return True


# ---- the saved state of the jobs (a small JSON file in the data folder)
def _bulk_path() -> str:
    return os.path.join(_store_dir(), "bulk_jobs.json")


def bulk_jid(uid, kind, args) -> str:
    raw = json.dumps([int(uid), kind, args], sort_keys=True,
                     ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()[:12]


@_guarded(lambda *a, **k: _bulk_path())
def bulk_save(job):
    data = _json_load(_bulk_path(), {})
    if not isinstance(data, dict):
        data = {}
    job["t"] = time.time()
    data[job["id"]] = job
    _json_save(_bulk_path(), data)


@_guarded(lambda *a, **k: _bulk_path())
def bulk_remove(job_id):
    data = _json_load(_bulk_path(), {})
    if isinstance(data, dict) and data.pop(job_id, None) is not None:
        _json_save(_bulk_path(), data)


@_guarded(lambda *a, **k: _bulk_path())
def bulk_forget(uid) -> int:
    """/stopbulk with nothing running: drop the unfinished jobs of a user."""
    data = _json_load(_bulk_path(), {})
    if not isinstance(data, dict):
        return 0
    gone = [k for k, v in data.items() if int(v.get("uid", 0)) == int(uid)]
    for k in gone:
        data.pop(k, None)
    if gone:
        _json_save(_bulk_path(), data)
    return len(gone)


def bulk_all() -> list:
    data = _json_load(_bulk_path(), {})
    return list(data.values()) if isinstance(data, dict) else []


def bulk_find(uid, kind, args):
    """An unfinished job of the SAME request (continuing it costs nothing)."""
    data = _json_load(_bulk_path(), {})
    rec = data.get(bulk_jid(uid, kind, args)) if isinstance(data, dict) else None
    if rec and time.time() - float(rec.get("t", 0)) < BULK_KEEP_SEC:
        return rec
    return None


class _LocalPark:
    """Parking on the disk of the host: used when there is no storage group,
    or when a file is too big for a bot to download back from Telegram."""

    def __init__(self, folder):
        self.folder = folder

    def put(self, key, path, caption="", kind="doc"):
        os.makedirs(self.folder, exist_ok=True)
        dest = os.path.join(self.folder,
                            _safe(key) + os.path.splitext(path)[1])
        shutil.copyfile(path, dest)
        return "local:" + dest

    def get(self, token, dest):
        src = str(token)[6:]
        if not str(token).startswith("local:") or not os.path.exists(src):
            raise FileNotFoundError("parked file is gone")
        shutil.copyfile(src, dest)
        return True


def _retry_secs(e) -> float:
    ra = getattr(e, "retry_after", None)
    if ra is None:
        return 5.0
    return (ra.total_seconds() if hasattr(ra, "total_seconds")
            else float(ra)) + 1


class BulkCtx:
    """What a pipeline uses. Everything here is called from the WORKER
    thread; it talks to Telegram on the main event loop."""

    def __init__(self, bot, loop, job, remote, edit):
        self.bot, self.loop, self.job, self.edit = bot, loop, job, edit
        self.stages = job.setdefault("stages", {})
        self.tmp = os.path.join(_bulk_dir(), str(job["id"]))
        os.makedirs(self.tmp, exist_ok=True)
        self.local = _LocalPark(os.path.join(self.tmp, "parked"))
        self.remote = remote            # _TgCheckpoint or None
        self.cancel = threading.Event()
        self.mem = {}
        self.sent = 0                   # files sent to the student in THIS run
        self._t = 0.0

    # -- small helpers
    def check(self):
        if self.cancel.is_set():
            raise BulkCancelled()

    def path(self, name) -> str:
        return os.path.join(self.tmp, name)

    def say(self, text, force=False):
        """Status line (also usable as the old `status(text)` callback)."""
        now = time.time()
        if not force and now - self._t < 3:
            return
        self._t = now
        try:
            asyncio.run_coroutine_threadsafe(self.edit(str(text)), self.loop)
        except Exception:
            pass

    def is_sent(self, key) -> bool:
        return bool((self.stages.get(key) or {}).get("sent"))

    def _save(self):
        bulk_save(self.job)

    @staticmethod
    def _rm(path):
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except OSError:
            pass

    # -- the storage (Telegram group, or the disk)
    def _park(self, key, path, caption=""):
        big = os.path.getsize(path) > BULK_DL_LIMIT_MB * 1024 * 1024
        if self.remote is not None and not big:
            try:
                return self.remote.put(_safe(key), path, caption, kind="doc")
            except Exception:
                logger.warning("Bulk: could not park %s in the storage "
                               "group, keeping it on disk", key,
                               exc_info=True)
        return self.local.put(key, path)

    def fetch(self, token, dest):
        if str(token).startswith("local:"):
            return self.local.get(token, dest)
        if self.remote is None:
            raise RuntimeError("the storage group is not set any more")
        return self.remote.get(token, dest)

    # -- sending to the student (flood control safe)
    def _run(self, make_coro, timeout=900):
        fut = asyncio.run_coroutine_threadsafe(make_coro(), self.loop)
        return fut.result(timeout)

    def send(self, path, filename, caption=""):
        from telegram.error import RetryAfter
        if os.path.getsize(path) > 49 * 1024 * 1024:
            raise ValueError(f"{filename} is bigger than Telegram allows")

        async def go():
            for _ in range(5):
                try:
                    with open(path, "rb") as f:
                        await self.bot.send_document(
                            self.job["chat_id"], f, filename=filename,
                            caption=(caption or "")[:1000],
                            read_timeout=180, write_timeout=180)
                    return
                except RetryAfter as e:
                    await asyncio.sleep(_retry_secs(e))
            raise RuntimeError("Telegram flood control: could not send "
                               + filename)
        self._run(go)
        time.sleep(BULK_SEND_GAP)

    def send_album(self, items):
        """items = [(path, filename, caption)]: up to 10 files in one album."""
        from telegram import InputMediaDocument
        from telegram.error import RetryAfter

        async def go():
            for _ in range(5):
                handles = []
                try:
                    handles = [open(p, "rb") for p, _, _ in items]
                    if len(items) == 1:
                        await self.bot.send_document(
                            self.job["chat_id"], handles[0],
                            filename=items[0][1], caption=items[0][2],
                            read_timeout=180, write_timeout=180)
                    else:
                        await self.bot.send_media_group(
                            self.job["chat_id"],
                            [InputMediaDocument(h, filename=fn, caption=cp)
                             for h, (_, fn, cp) in zip(handles, items)],
                            read_timeout=180, write_timeout=180)
                    return
                except RetryAfter as e:
                    await asyncio.sleep(_retry_secs(e))
                finally:
                    for h in handles:
                        h.close()
            raise RuntimeError("Telegram flood control: album not sent")
        self._run(go)
        time.sleep(BULK_SEND_GAP)

    # -- stages
    def stage_file(self, key, make, *, filename=None, caption="",
                   deliver=True, park=True):
        """One stage that makes a FILE. make() -> path (called only if the
        stage is not finished yet). park=True: the file is also kept in the
        storage (needed when it is joined later). deliver: send it to the
        student now (only once, even after a restart)."""
        self.check()
        rec = self.stages.setdefault(key, {})
        path = None
        tok = str(rec.get("tok") or "")
        if tok.startswith("local:") and not os.path.exists(tok[6:]):
            rec.pop("tok", None)        # the disk was wiped: make it again
        if park and not rec.get("tok"):
            path = make()
            rec["size"] = os.path.getsize(path)
            rec["tok"] = self._park(key, path, key)
            if callable(caption):
                try:
                    rec["cap"] = caption()
                except Exception:
                    rec["cap"] = ""
            self._save()
        if deliver and filename and not rec.get("sent"):
            if path is None:
                if park:
                    path = self.path("dl_" + _safe(key)
                                     + os.path.splitext(filename)[1])
                    self.fetch(rec["tok"], path)
                else:
                    path = make()
            cap = rec.get("cap")
            if cap is None:
                try:
                    cap = caption() if callable(caption) else caption
                except Exception:
                    cap = ""
                rec["cap"] = cap
            self.send(path, filename, cap)
            rec["sent"] = True
            self.sent += 1
            self._save()
        if path and path.startswith(self.tmp):
            self._rm(path)
        return rec

    def stage_album(self, key, make_items):
        """One stage = one album sent to the student. make_items() ->
        [(path, filename, caption)]."""
        self.check()
        rec = self.stages.setdefault(key, {})
        if rec.get("sent"):
            return rec
        items = make_items()
        try:
            try:
                self.send_album(items)
            except BulkCancelled:
                raise
            except Exception:
                logger.warning("Album failed, sending one by one",
                               exc_info=True)
                for p, fn, cp in items:
                    self.send(p, fn, cp)
        finally:
            for p, _, _ in items:
                self._rm(p)
        rec["sent"] = True
        self.sent += 1
        self._save()
        return rec

    def stage_json(self, key, make):
        """One stage that makes DATA (a Gemini answer). It is parked in the
        storage as a small .json file; after a restart it is read back
        instead of asking Gemini again."""
        self.check()
        if key in self.mem:
            return self.mem[key]
        rec = self.stages.setdefault(key, {})
        tmp = self.path("j_" + _safe(key) + ".json")
        if rec.get("tok"):
            try:
                self.fetch(rec["tok"], tmp)
                with open(tmp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                self.mem[key] = obj
                return obj
            except Exception:
                logger.warning("Bulk: parked stage %s is not readable, "
                               "making it again", key, exc_info=True)
            finally:
                self._rm(tmp)
        obj = make()
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False)
            rec["tok"] = self._park(key, tmp, key)
            self._save()
        except Exception:
            logger.warning("Bulk: could not park stage %s", key,
                           exc_info=True)
        finally:
            self._rm(tmp)
        self.mem[key] = obj
        return obj

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


# ---- joining parked PDF parts into one file (or volumes)
def _bulk_join(ctx, keys, base, tag, caption_fn):
    """Take the parked parts back from the storage, join them with pypdf and
    send ONE pdf (several volumes only if it is too big for Telegram)."""
    if not _have_pypdf():
        ctx.say("pypdf is not installed: sending the parts as they are.",
                force=True)
        for i, k in enumerate(keys, 1):
            ctx.stage_file(k, None, filename=f"{base}_part{i}of{len(keys)}.pdf",
                           caption=caption_fn(f" (part {i}/{len(keys)})", [k]),
                           deliver=True, park=True)
        return len(keys)
    limit = BULK_MAX_FILE_MB * 1024 * 1024
    vols, cur, size = [], [], 0
    for k in keys:
        s = int(ctx.stages[k].get("size") or 0)
        if cur and size + s > limit:
            vols.append(cur)
            cur, size = [], 0
        cur.append(k)
        size += s
    if cur:
        vols.append(cur)
    total = len(vols)
    sig = hashlib.sha1("|".join(keys).encode()).hexdigest()[:8]
    for v, vk in enumerate(vols, 1):
        ctx.say(f"Joining the parts{'' if total == 1 else f' (volume {v}/{total})'}"
                " from the storage...", force=True)

        def mk(vk=vk, v=v):
            files = []
            try:
                for i, k in enumerate(vk):
                    p = ctx.path(f"p_{v}_{i}.pdf")
                    ctx.fetch(ctx.stages[k]["tok"], p)
                    files.append(p)
                out = ctx.path(f"vol_{v}.pdf")
                if not _pdf_merge(files, out):
                    raise RuntimeError("pypdf is missing")
                return out
            finally:
                for p in files:
                    ctx._rm(p)
        suffix = "" if total == 1 else f"_vol{v}of{total}"
        ctx.stage_file(f"{tag}:join:{sig}:{v}", mk,
                       filename=f"{base}{suffix}.pdf",
                       caption=caption_fn(
                           "" if total == 1 else f" (volume {v}/{total})", vk),
                       deliver=True, park=False)
    return total


# ---- the pipelines (run in a worker thread; ctx = BulkCtx)
def pipe_merge(ctx, args):
    """/merge and /merge all."""
    uid = ctx.job["uid"]
    one_file = bool(args.get("one_file"))
    if one_file:
        groups = {"All lectures": ordered_all(sess_load(uid))}
    else:
        groups = group_by_subject(uid, ctx.say)
    fresh = sess_load(uid)
    prog = progress_load(uid)
    notes, sent_any = [], False
    for name, idxs in groups.items():
        pairs = [(i, fresh[i]) for i in idxs if i < len(fresh)]
        if not pairs:
            continue
        chunks = plan_by_count(pairs, BULK_CHUNK_LECTURES)
        n = len(chunks)
        base = ("Study_Summary" if one_file
                else "Summary_" + (_safe(name) if _safe(name) != "x"
                                   else "Subject"))
        keys = []
        for k, chunk in enumerate(chunks, 1):
            lecs = [l for _, l in chunk]
            nums = [i + 1 for i, _ in chunk]
            key = f"merge:{_safe(name)}:{_bulk_fp(lecs)}"
            part = f" (part {k}/{n})" if n > 1 else ""
            title = ("Study Summary" if one_file
                     else f"{name} - Study Summary") + part
            ctx.say(f"{name}: building part {k}/{n} "
                    f"({len(lecs)} lectures)...", force=True)

            def mk(lecs=lecs, key=key, title=title):
                out = ctx.path(f"s_{_safe(key)}.pdf")
                ctx.stages.setdefault(key, {})["st"] = \
                    build_study_summary_pdf(lecs, out, prog, title)
                return out

            def cap(key=key, name=name, part=part, nums=nums):
                st = ctx.stages.get(key, {}).get("st") or {}
                return (f"{name}{part}: {st.get('lectures', len(nums))} "
                        f"lectures, {st.get('questions', 0)} questions, "
                        f"{st.get('star', 0)} high-yield, "
                        f"{st.get('weak', 0)} weak")
            keys.append(key)
            if not one_file:
                ctx.stage_file(
                    key, mk, caption=cap, deliver=True, park=False,
                    filename=base + (f"_part{k}of{n}" if n > 1 else "")
                    + ".pdf")
            else:
                ctx.stage_file(key, mk, caption=cap, deliver=False, park=True)
        if one_file:
            def total_cap(suffix, vk, name=name):
                st = [ctx.stages[k].get("st") or {} for k in vk]
                return (f"{name}{suffix}: "
                        f"{sum(s.get('lectures', 0) for s in st)} lectures, "
                        f"{sum(s.get('questions', 0) for s in st)} questions, "
                        f"{sum(s.get('star', 0) for s in st)} high-yield, "
                        f"{sum(s.get('weak', 0) for s in st)} weak")
            _bulk_join(ctx, keys, base, "merge1", total_cap)
        sent_any = True
        notes.append(f"{name}: lectures " + _ranges(i + 1 for i, _ in pairs))
    if not sent_any:
        raise BulkNothing("Nothing to build.")
    note = "\n".join(notes)
    if not one_file:
        note += ("\nWrong subject? /subject 5 6 Biology, then /merge again. "
                 "One file for everything: /merge all")
    return note


def _groups_for(ctx, only):
    uid = ctx.job["uid"]
    groups = group_by_subject(uid, ctx.say)
    if only:
        groups = {k: v for k, v in groups.items() if only in _subject_key(k)}
        if not groups:
            raise BulkNothing("No subject matches that name. See /subject.")
    return groups, sess_load(uid)


def pipe_study(ctx, args):
    """/cheatsheet and /glossary: one PDF per subject."""
    make = {"cheat": make_cheatsheet, "glossary": make_glossary}[args["which"]]
    label = args["label"]
    groups, fresh = _groups_for(ctx, args.get("only") or "")
    notes, failed = [], []
    for name, idxs in groups.items():
        lecs = [(i + 1, fresh[i]) for i in idxs if i < len(fresh)]
        if not lecs:
            continue
        key = f"{args['which']}:{_safe(name)}:{_bulk_fp([l for _, l in lecs])}"
        try:
            def mk(lecs=lecs, name=name, key=key):
                out = ctx.path(f"{_safe(key)}.pdf")
                ctx.stages.setdefault(key, {})["cap"] = \
                    make(name, lecs, out, ctx.say, ctx=ctx)[:200]
                return out
            ctx.say(f"{name}: {args['what']} ({len(lecs)} lectures)...",
                    force=True)
            ctx.stage_file(key, mk, filename=f"{_safe(name)}_{label}.pdf",
                           deliver=True, park=False)
            notes.append(f"{name}: lectures "
                         + _ranges(i + 1 for i in idxs))
        except (BulkCancelled, BulkNothing):
            raise
        except Exception as ex:
            logger.exception("%s failed for %s", args["what"], name)
            failed.append(f"{name}: {str(ex)[:120]}")
    return _study_note(ctx, notes, failed, "then try again.")


def _study_note(ctx, notes, failed, tail):
    note = "\n".join(notes)
    if note:
        note += f"\nWrong subject? /subject 5 6 Biology, {tail}"
    if failed:
        text = (note + "\n" if note else "") + "Failed:\n" + "\n".join(failed)
        raise BulkFailed(text + "\nSend the same command again: the parts "
                         "already sent are skipped.")
    if not notes:
        raise BulkNothing("Nothing to build.")
    return note


def pipe_tables(ctx, args):
    """/comparebytables: tables of a subject, a PDF volume at a time."""
    groups, fresh = _groups_for(ctx, args.get("only") or "")
    notes, failed = [], []
    for name, idxs in groups.items():
        lecs = [(i + 1, fresh[i]) for i in idxs if i < len(fresh)]
        if not lecs:
            continue
        try:
            chunks = tables_chunks(lecs)
            vols = plan_by_count(
                [(k, parts) for k, parts in enumerate(chunks, 1)],
                BULK_TABLE_VOL)
            V = len(vols)
            for v, vol in enumerate(vols, 1):
                sig = hashlib.sha1("".join(
                    "".join(p) for _, p in vol).encode("utf-8", "ignore")
                ).hexdigest()[:10]
                vkey = f"tablesvol:{_safe(name)}:{v}:{sig}"
                if ctx.is_sent(vkey):
                    continue
                tables = []
                for k, parts in vol:
                    ckey = "tables:" + _safe(name) + ":" + hashlib.sha1(
                        "".join(parts).encode("utf-8", "ignore")
                    ).hexdigest()[:10]
                    tables += ctx.stage_json(
                        ckey, lambda parts=parts, k=k: tables_for_chunk(
                            name, parts, k, len(chunks), ctx.say))
                part = f" (part {v}/{V})" if V > 1 else ""

                def mk(tables=tables, vkey=vkey, part=part):
                    out = ctx.path(f"{_safe(vkey)}.pdf")
                    rows = build_tables_pdf(name + part, tables, out)
                    ctx.stages.setdefault(vkey, {})["cap"] = (
                        f"{name}{part}: {len(tables)} tables, {rows} rows")
                    return out
                ctx.say(f"{name}: tables PDF {v}/{V}...", force=True)
                ctx.stage_file(
                    vkey, mk, deliver=True, park=False,
                    filename=f"{_safe(name)}_Tables"
                    + (f"_part{v}of{V}" if V > 1 else "") + ".pdf")
            notes.append(f"{name}: lectures " + _ranges(i + 1 for i in idxs))
        except (BulkCancelled, BulkNothing):
            raise
        except Exception as ex:
            logger.exception("Tables failed for %s", name)
            failed.append(f"{name}: {str(ex)[:120]}")
    return _study_note(ctx, notes, failed, "then /comparebytables again.")


def pipe_get(ctx, args):
    """/get <subject> (big subject): all its lectures, albums of 10."""
    uid = ctx.job["uid"]
    label = args["label"]
    by_name = {l.get("name"): l for l in sess_load(uid)}
    lecs = [by_name[n] for n in args["names"] if n in by_name]
    total = len(lecs)
    if not total:
        raise BulkNothing("This subject is empty now. Send /list again.")
    safe_s = _safe(label)
    for start in range(0, total, 10):
        chunk = lecs[start:start + 10]
        key = f"get:{_safe(label)}:{start}:{_bulk_fp(chunk)}"
        if ctx.is_sent(key):
            continue
        ctx.say(f"{label}: lectures {start + 1}-{start + len(chunk)} "
                f"of {total}...", force=True)

        def items(chunk=chunk, start=start):
            out = []
            for k, lec in enumerate(chunk, start=start + 1):
                d = lec.get("data") or {}
                path = ctx.path(f"sub_{lec_id(lec.get('name'))}.pdf")
                build_pdf(d, path)
                title = d.get("title") or lec.get("name") or "lecture"
                safe_t = re.sub(r"[^\w\-]+", "_",
                                str(lec.get("name") or title)
                                ).strip("_")[:40] or "lecture"
                out.append((path, f"{safe_s}_{k:02d}_{safe_t}.pdf",
                            f"{k}. {title} "
                            f"({count_questions([lec])} q)"[:1000]))
            return out
        ctx.stage_album(key, items)
    return f"{label}: {total} lecture(s) sent."


BULK_PIPES = {"merge": pipe_merge, "study": pipe_study,
              "tables": pipe_tables, "get": pipe_get}
BULK_INTRO = {
    "merge": "Building your study summary in parts. Each part is sent as "
             "soon as it is ready.",
    "study": "Building it subject by subject. Each file is sent as soon as "
             "it is ready.",
    "tables": "Building your tables in parts. Each PDF is sent as soon as "
              "it is ready.",
    "get": "Sending your lectures in albums of 10.",
}
BULK_BUSY_MSG = ("A big request of yours is still running. Wait for it, or "
                 "send /stopbulk to stop it.")
# ===== BULK ENGINE END



# ------------------------------- /slides: recording + lecture PDF
# The recording was already turned into a transcript (it is saved in the
# lecture: what the doctor said, [[stressed]] phrases and the emphasized
# points). /slides N + the lecture PDF -> ONE notebook that follows the
# SLIDES and shows on every point what the doctor said about it.
COMBO_ARM_SEC = _env_int("COMBO_ARM_SEC", 300)

COMBO_PROMPT = """You are a study buddy for a medical student. You get TWO
sources of the SAME lecture:
1. The lecture SLIDES as a PDF (the attached file). The slides are the
   BACKBONE of the notebook.
2. The TRANSCRIPT of the doctor's recording of that lecture (below), already
   cleaned and split into topic sections with the approximate time. A phrase
   in [[double brackets]] was STRESSED by the doctor. The EMPHASIZED POINTS
   list says what the doctor stressed / repeated / dictated / said is for the
   exam (and why). (unclear) marks an unclear place.

Build a STUDY NOTEBOOK that follows the SLIDES in their order and puts what
the doctor said ON TOP of the slide content: for every slide point, show if
the doctor stressed it, repeated it, said it is for the exam, skipped it, or
added something that is NOT on the slide.

Matching: connect each part of the transcript to the slide it belongs to by
topic and wording. The recording has no slide numbers: never invent a link.
When you are not sure where a remark belongs, do not attach it to a slide
point (see "Not on the slides").

TAGS (one per block, the strongest one):
- "stress": the doctor stressed this point (emphasized point, [[ ]] phrase,
  stopped on it).
- "exam": the doctor said it may come in the exam, dictated a question or
  asked it to the class.
- "repeat": the doctor came back to it more than once.
- "skip": the doctor said it is not needed / not for you, or rushed it.
- "unclear": the transcript or the slide is unclear here.
- "plain": normal content, the doctor added no signal.
Never invent a signal. If you are not sure use "plain".

Language: __LANG__

Parts:
1. "top": the 8 most important things to know before starting (the doctor's
   stressed and exam points first). Each {"text", "time"} (time = page).
2. "sections": in SLIDE order. Each has a short ENGLISH "heading", "blocks"
   and optionally one "table" (use it when the slides compare things:
   headers max 5, rows max 8, short cells, else null).
   - A block = {"tag", "time", "text", "doctor"}.
     * text = the slide content, 1 to 3 sentences, key terms in **double
       asterisks**. Cover EVERYTHING on the slides: plain blocks are fine.
     * time = the page: "p. 5" or "p. 5-7".
     * doctor = ONE short sentence on what the doctor said about THIS point
       ("Said this is the most common exam question", "Repeated it 3 times",
       "Said skip it", "Gave the example of ..."). Empty string when the
       doctor said nothing special about it.
   - "Not on the slides": things the doctor taught that are NOT on the
     slides: put them as blocks inside the section where they fit best, with
     text starting "Not on the slides: ", time "" and the right tag; "doctor"
     says what signal the doctor gave.
3. "ignored": slide parts the doctor skipped or said are not needed, and
   slide parts the file marks as not required: [{"topic", "said", "time"}]
   (time = page; empty list if nothing).
4. "review": 6 to 12 review questions built first on what the doctor stressed
   or tagged "exam", then on the core content: [{"q", "a"}], answers short.
5. "diagrams": one diagram for every big mechanism / classification /
   comparison / algorithm worth drawing (4 to 10 in total). Each:
   {"title": short ENGLISH title, "subtitle": one line, "section": number of
   the section it belongs to (1 = first section), "tag": one of the tags,
   "time": the page, "columns": 1 to 4 columns, each {"title", "color",
   "steps"} where color is blue|red|orange|green|yellow and steps are 2 to 5
   short boxes read from top to bottom (max 12 words each), "takeaway": one
   line the student must remember}.

__ASCII__ Use ONLY the slides and the transcript. Never invent content.
Return ONLY JSON (\"title\" is always a short English title):
{"title": str,
 "top": [{"text": str, "time": str}],
 "sections": [{"heading": str,
               "blocks": [{"tag": str, "time": str, "text": str,
                           "doctor": str}],
               "table": {"headers": [str], "rows": [[str]]}}],
 "ignored": [{"topic": str, "said": str, "time": str}],
 "review": [{"q": str, "a": str}],
 "diagrams": [{"title": str, "subtitle": str, "section": int, "tag": str,
               "time": str,
               "columns": [{"title": str, "color": str, "steps": [str]}],
               "takeaway": str}]}"""


def _combo_prompt(lang) -> str:
    text = COMBO_PROMPT
    if _nb_lang(lang) == "ar":
        parts = {
            "__LANG__": ("write EVERYTHING (summary, blocks, doctor "
                         "remarks, tables, review questions, diagram titles "
                         "and steps) in simple Arabic, the way a friend "
                         "explains it (easy Egyptian wording is fine), no "
                         "tashkeel. English words and ALL medical terms, "
                         "drug names and abbreviations stay in English "
                         "letters inside the Arabic sentence. Headings and "
                         "diagram titles stay in English."),
            "__ASCII__": ("English words: plain ASCII only (write beta, "
                          "alpha, ->, >=, +/-)."),
        }
    else:
        parts = {
            "__LANG__": ("write EVERYTHING in clear English. Arabic speech "
                         "is translated; medical terms stay in English."),
            "__ASCII__": "Plain ASCII only (write beta, alpha, ->, >=, +/-).",
        }
    for k, v in parts.items():
        text = text.replace(k, v)
    return text


def combo_transcript(uid, name) -> str:
    """The saved recording of the lecture called `name`, as text."""
    for lec in sess_load(uid):
        if lec.get("name") == name:
            d = lec.get("data") or {}
            if d.get("transcript"):
                return _transcript_text(d)
            break
    raise ValueError("That lecture has no recording transcript. Send the "
                     "recording first, then use /slides.")


def _combo_key(raw: bytes, extra: str, transcript: str, lang) -> str:
    return hashlib.sha256(raw + extra.encode() + b"|combo|"
                          + transcript.encode()
                          + _combo_prompt(lang).encode()).hexdigest()[:40]


def cache_has_combo(pdf_path, transcript, extra="") -> bool:
    try:
        with open(pdf_path, "rb") as f:
            raw = f.read()
        key = _combo_key(raw, (extra or "").strip()[:MAX_EXTRA_CHARS],
                         transcript, transcript_lang())
        return _cache_get(key) is not None
    except Exception:
        return False


def extract_combo(pdf_path, transcript, extra="", status=None,
                  refresh=False) -> dict:
    """Lecture PDF + the transcript of its recording -> notebook JSON."""
    def say(text):
        if status:
            try:
                status(text)
            except Exception:
                pass

    with open(pdf_path, "rb") as f:
        raw = f.read()
    extra = (extra or "").strip()[:MAX_EXTRA_CHARS]
    lang = transcript_lang()
    key = _combo_key(raw, extra, transcript, lang)
    cached = None if refresh else _cache_get(key)
    if cached:
        say("Found this in cache, building the notebook...")
        return cached
    with _single_flight(key):
        cached = None if refresh else _cache_get(key)
        if cached:
            return cached
        prompt = _combo_prompt(lang) + "\n\n" + transcript
        if extra:
            prompt += ("\n\nExtra instructions from the student (follow "
                       "them, but keep all rules above):\n" + extra)
        client = _get_client(MEDIA_TIMEOUT)
        part = types.Part.from_bytes(data=raw, mime_type="application/pdf")
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=NOTEBOOK_MAX_TOKENS)
        data = _run_models(client, [part, prompt], cfg, _parse_notebook,
                           lambda s: say("Notebook: " + s), think=True,
                           timeout=MEDIA_TIMEOUT)
        _cache_put(key, data)
        return data


def process_combo(pdf_path, out_path, transcript, extra="", status=None,
                  refresh=False):
    """Runs in a worker thread. Returns (out_path, {"title": ...})."""
    nb = extract_combo(pdf_path, transcript, extra, status, refresh)
    if status:
        try:
            status("Building the notebook + drawings PDF...")
        except Exception:
            pass
    build_notebook_pdf(nb, out_path, nb.get("title") or "", source="combo")
    return out_path, {"title": str(nb.get("title") or "")}


NB_TEXT_COMBO = {             # labels when the notebook = slides + recording
    "ar": {
        "sub": "السلايدات، وعلى كل نقطة اللي الدكتور قاله عنها",
        "stress": "الدكتور شدّد", "exam": "الدكتور: جاي سؤال",
        "repeat": "اتكرر", "skip": "الدكتور عدّى عليها",
        "unclear": "؟ مش واضح",
        "d_stress": "الدكتور شدّد عليها أو وقف عندها",
        "d_exam": "الدكتور قال إنها ممكن تيجي في الامتحان",
        "d_repeat": "الدكتور رجع لها أكتر من مرة",
        "d_skip": "الدكتور قال مش مهمة أو عدّى عليها بسرعة",
        "d_unclear": "مش واضح هنا، راجع الأصل",
        "time_note": "الأرقام زي p. 5 = رقم الصفحة أو السلايد في الـ PDF",
        "ignored": "اللي الدكتور عدّى عليه أو مش مطلوب (بالصفحة)",
        "review": "أسئلة مراجعة (مبنية على اللي الدكتور شدّد عليه)",
        "h_said": "اللي في السلايد", "h_time": "الصفحة",
        "doc_label": "الدكتور:",
    },
    "en": {
        "sub": "The slides, with what the doctor said about every point",
        "stress": "* DOCTOR STRESSED", "exam": "DOCTOR: EXAM",
        "repeat": "REPEATED", "skip": "DOCTOR SKIPPED",
        "unclear": "? UNCLEAR",
        "d_stress": "the doctor stressed it or stopped on it",
        "d_exam": "the doctor said it may come in the exam",
        "d_repeat": "the doctor came back to it more than once",
        "d_skip": "the doctor said it is not needed, or rushed it",
        "d_unclear": "unclear here, check the original",
        "time_note": "Numbers like p. 5 = the page / slide in the PDF",
        "ignored": "Skipped by the doctor or not required (with pages)",
        "review": "Review questions (based on what the doctor stressed)",
        "h_said": "What the slide says", "h_time": "Page",
        "doc_label": "Doctor:",
    },
}


# --------------------------------------------------------------- Telegram
HELP = (
    "Send me lecture PDFs (with your highlights and notes), a lecture "
    "recording (mp3 / m4a / voice note) or photos of slides. For each one I "
    "send an English essay-questions PDF with a mnemonics slide, and save "
    "it in your collection. For a recording the PDF also has the full "
    "transcript and the points the doctor stressed. Recordings over 20 MB: send them in parts, all "
    "together as ONE album (up to 10 parts), and I join them.\n\n"
    "Collection:\n"
    "/merge - study summary, one PDF per subject (/merge all = one file)\n"
    "/list - your lectures   /get N   /remove N   /clear   /undo\n"
    "/dedupe - remove lectures that are in the list twice\n"
    "/get Pathology - all lectures of a subject, separate files, in your order\n"
    "/order - the order you took the lectures in, inside each subject\n"
    "/rename N title - rename a lecture\n"
    "/search word - instant search in all your notes (no AI)\n"
    "/share - code to share them   /join CODE - get a friend's\n"
    "(Optional, no need to use them: /backup - your data as a file   "
    "/restore - bring it back)\n\n"
    "Revision:\n"
    "/last_hour - the must-know PDF for the night before\n"
    "/compare - all comparisons in tables\n"
    "/comparebytables - comprehensive summary tables, one PDF per subject "
    "(/comparebytables pathology = one subject only)\n"
    "/cheatsheet Pathology - two-page night-before sheet of a subject\n"
    "/glossary Pathology - every medical term of a subject, A to Z\n"
    "/vs apoptosis | necrosis - one comparison table from your lectures\n"
    "/stopbulk - stop a big request that is running (parts already sent stay)\n"
    "/subject 1 2 Pathology - set the subject of lectures (optional, "
    "otherwise detected automatically)\n"    "/quiz - question, tap to see the answer (weak ones come back)\n"
    "/quiz 3 - questions from lecture number 3 only\n"
    "/today - your streak, today's count and what is due\n"
    "/quiz_star - only highlighted / doctor questions\n"
    "/weak - PDF of what you keep forgetting\n"
    "/settings - MCQ: 4 or 5 options, anonymous polls or not\n"
    "/mcq - multiple-choice clinical questions from your lectures, tap an "
    "answer (/mcq 3 = lecture 3, /mcq Pathology 8 = 8 questions). Wrong "
    "ones go to your weak list. Under every quiz answer there is a button "
    "to explain it simply.\n"
    "/exam 5 - mock exam, answer by text or voice, I grade it\n"
    "/ask your question - answer from your lectures only\n"
    "/missed question - an exam question you got: answered from your "
    "lectures and saved\n"
    "/progress - how much you know in each lecture\n"
    "/review on - evening reminder when questions are due\n"
    "/anki - flashcards for Anki (all lectures)\n"
    "/anki 3 - cards of lecture 3 only,  /anki Pathology - of a subject\n"
    "/listen Pathology - a ~5 minute audio summary to listen to on the "
    "way (/listen 3 = one lecture, /listen check = test your key)\n"
    "/video - send a lecture PDF, get short animated explainer videos "
    "(1 to 3 parts of about 90 seconds). /video 3 or /video Pathology = "
    "from your saved lectures; /video 3 | instructions = with a request. "
    "A video made before is sent again at once; /redo = make it again\n"
    "/slides N - recording N + its lecture PDF in ONE notebook (then send "
    "the PDF): the doctor's stress points on the slide content\n"
    "/notebook - study notebook + drawings from a lecture PDF (then send "
    "the PDF)\n\n"
    "Planning:\n"
    "/plan 20/12 - study schedule + daily reminder (/plan_off)\n\n"
    "Tips: write a caption under the PDF to give instructions, e.g. "
    "'only microbiology'. Start the caption with 'redo' to generate the "
    "lecture again.\n\n"
    "Other: /id /help"
)


def run_bot():
    from telegram import (InlineKeyboardButton, InlineKeyboardMarkup,
                          KeyboardButton, ReplyKeyboardMarkup,
                          InputMediaDocument, ReplyKeyboardRemove, Update)
    from telegram.constants import ChatAction
    from telegram.ext import (Application, CallbackQueryHandler,
                              CommandHandler, ContextTypes, MessageHandler,
                              TypeHandler, filters,
                              PollAnswerHandler, PollHandler)

    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_TOKEN is missing or empty!")

    env_ids, env_names = _allowed_users()
    if not (env_ids or env_names):
        logger.warning("ALLOWED_USERS is empty: EVERYONE (including you) is "
                       "limited to %s tries per day.", _lite_limit())
    if _backup_chat() is None:
        logger.warning("BACKUP_CHAT_ID is not set: data is NOT backed up "
                       "outside the host.")
    if _bulk_chat() is None:
        logger.warning("BULK_STORAGE_ID is not set: big requests park their "
                       "stages on the disk of the host (lost if it is wiped).")
    if not _have_pypdf():
        logger.warning("pypdf is not installed: /merge all sends parts "
                       "instead of one joined PDF (pip install pypdf).")
    _start_optional_health_server()
    # Gemini calls are network waits (the worker thread just sleeps), so a
    # few jobs can run together. All shared files are now lock-protected and
    # PDF building has its own limit (PDF_BUILD_CONCURRENCY).
    job_lock = asyncio.Semaphore(JOB_CONCURRENCY)
    jobs = {"waiting": 0, "running": 0}
    video_gate = asyncio.Semaphore(VIDEO_CONCURRENCY)
    video_ready = video_bind()
    if LV is not None and _video_chat() is None:
        logger.warning("VIDEO_CHAT_ID not set: /video does not park "
                       "scenes (no resume after a restart).")
    if LV is not None and _video_storage_chat() is None:
        logger.warning("VIDEO_STORAGE_ID not set: finished videos are not "
                       "kept (every /video makes a new one).")

    @asynccontextmanager
    async def slot():
        """Same as job_lock, but counts who is waiting (for /status)."""
        jobs["waiting"] += 1
        try:
            await job_lock.acquire()
        finally:
            jobs["waiting"] -= 1
        jobs["running"] += 1
        try:
            yield
        finally:
            jobs["running"] -= 1
            job_lock.release()

    @asynccontextmanager
    async def no_slot():
        """Used when the answer is already cached: no waiting in the queue."""
        yield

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
        if not is_vip(u):       # also clears an old keyboard, if any
            return await u.message.reply_text(
                LITE_HINT, reply_markup=ReplyKeyboardRemove())
        rows = KEYBOARD_ROWS + (OWNER_ROWS if is_owner(u) else ())
        kb = ReplyKeyboardMarkup(
            [[KeyboardButton(label) for label, _ in row] for row in rows],
            resize_keyboard=True, one_time_keyboard=True)
        await u.message.reply_text(HELP, reply_markup=kb)

    async def my_id(u: Update, c: ContextTypes.DEFAULT_TYPE):
        user = u.effective_user
        chat = u.effective_chat
        uname = f"@{user.username}" if user.username else "(no username)"
        if is_owner(u):
            access = "\nAccess: unlimited"
        else:
            lim = _registered_limit() if is_vip(u) else _lite_limit()
            access = ("\nAccess: unlimited" if lim is None else
                      f"\nTries left today: {quota_left(user.id, lim)}"
                      f" of {lim}")
        where = (f"\nChat ID: {chat.id}"
                 if chat and chat.type != "private" else "")
        await u.message.reply_text(
            f"Your username: {uname}\nYour ID: {user.id}{access}{where}")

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

    # ------------------------------------------- missed / progress / review
    async def missed(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        question = " ".join(c.args or []).strip()[:500]
        if not question:
            return await u.message.reply_text(
                "Send the exam question you got, e.g.\n"
                "/missed discuss the virulence factors of N. meningitidis\n"
                "I answer it from your lectures and save it in your "
                "collection.")
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        if not ai_take(u):
            return await u.message.reply_text(AI_LIMIT_MSG)
        msg = await u.message.reply_text("Searching your lectures...")
        hits = retrieve(sessions, question)
        try:
            async with slot():
                res = await asyncio.to_thread(missed_gemini, question, hits)
        except Exception as err:
            ai_refund(u)
            logger.exception("Missed failed")
            return await msg.edit_text(f"Failed: {str(err)[:300]}")
        await msg.delete()
        if not res["covered"]:
            return await u.message.reply_text(
                "This is not covered in your lectures, so I did not save "
                "it.")
        count = missed_add(uid, question, res["a"])
        text = f"Question:\n{question}\n\nAnswer:\n{res['a']}\n\n"
        text += (f"Saved in '{MISSED_NAME}' ({count} question(s) there). "
                 "It also appears in /quiz_star and /last_hour."
                 if count > 0 else
                 f"Your collection is full ({MAX_LECTURES}), so it was "
                 "not saved. Use /remove N first.")
        for part in split_message(text):
            await u.message.reply_text(part)
        if count > 0:
            await backup_now(c.bot, min_gap=30)

    async def progress_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        text = progress_text(sessions, progress_load(uid))
        for part in split_message(text):
            await u.message.reply_text(part)

    async def review_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        arg = c.args[0].lower() if c.args else ""
        if arg in ("on", "off"):
            review_set(uid, arg == "on")
            return await u.message.reply_text(
                "Review reminder is ON. Every evening (about 5 pm Cairo "
                "time) I will message you, only on days when you have "
                "questions due. /review off to stop." if arg == "on" else
                "Review reminder is OFF.")
        on = str(uid) in reviews_load()
        await u.message.reply_text(
            f"Review reminder is {'ON' if on else 'OFF'}. "
            "Use /review on or /review off.")

    async def status_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not await owner_only(u):
            return
        text = await asyncio.to_thread(status_report, jobs)
        await u.message.reply_text(text)

    def _kb_page(rows):
        return ReplyKeyboardMarkup(
            [[KeyboardButton(label) for label, _ in row] for row in rows],
            resize_keyboard=True, one_time_keyboard=True)

    async def more_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """"المزيد": swap the bottom keyboard for the second page."""
        rows = (MORE_ROWS + (OWNER_MORE_ROWS if is_owner(u) else ())
                + BACK_ROW)
        await u.message.reply_text(
            "باقي الأوامر \U0001F447  (\u2B05\uFE0F رجوع بيرجّعك للقائمة الأساسية)",
            reply_markup=_kb_page(rows))

    async def back_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        rows = KEYBOARD_ROWS + (OWNER_ROWS if is_owner(u) else ())
        await u.message.reply_text("القائمة الأساسية",
                                   reply_markup=_kb_page(rows))

    async def notebook_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/notebook: the next PDF(s) become a Study Notebook + Drawings."""
        if c.args and c.args[0].lower() in ("off", "stop"):
            c.user_data.pop("notebook_until", None)
            return await u.message.reply_text(
                "Notebook mode is off. PDFs give essay questions again.")
        c.user_data["notebook_until"] = time.time() + NOTEBOOK_ARM_SEC
        win = (f"{NOTEBOOK_ARM_SEC} seconds" if NOTEBOOK_ARM_SEC < 120
               else f"{NOTEBOOK_ARM_SEC // 60} minutes")
        await u.message.reply_text(
            "\U0001F4D3 Send the lecture PDF now. For the next "
            f"{win} every PDF you send becomes "
            "a Study Notebook + Drawings (it is not added to /list).\n"
            "/notebook off to stop. Or write the word notebook as the "
            "caption under one PDF.")

    async def tokens_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not await owner_only(u):
            return
        await u.message.reply_text(await asyncio.to_thread(tokens_report))

    # ----------------------------------------------------------- backups
    async def backup_all(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """Owner: back up everything to the backup group right now."""
        if not await owner_only(u):
            return
        res = await backup_now(c.bot, force=True)
        await u.message.reply_text(
            "Backup to the group: " + ("done." if res == "ok" else res))

    async def user_backup(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        if not sess_load(uid):
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        data = await asyncio.to_thread(user_backup_zip, uid)
        await u.message.reply_document(
            io.BytesIO(data), filename=f"my_lectures_{_today()}.zip",
            caption="Keep this file safe. To bring everything back (any "
                    "time, even after a reset), send /restore and then "
                    "this file.")

    async def user_restore(u: Update, c: ContextTypes.DEFAULT_TYPE):
        c.user_data["restore"] = True
        await u.message.reply_text(
            "Send me the backup .zip file you got from /backup. "
            "Nothing you have now will be deleted: lectures you already "
            "have are kept, missing ones are added.")

    async def on_zip(u: Update, c, doc):
        uid = u.effective_user.id
        if not c.user_data.get("restore"):
            return await u.message.reply_text(
                "To restore a backup, send /restore first, then the .zip "
                "file. To make a lecture, send a PDF.")
        if (doc.file_size or 0) > USER_ZIP_MAX:
            return await u.message.reply_text("This file is too big.")
        try:
            tg_file = await doc.get_file()
            data = bytes(await tg_file.download_as_bytearray())
            added, skipped, recs, plan_ok = await asyncio.to_thread(
                user_restore_zip, uid, data)
        except Exception as ex:
            logger.warning("User restore failed: %s", ex)
            return await u.message.reply_text(
                f"I could not read this backup: {str(ex)[:200]}")
        c.user_data.pop("restore", None)
        extra = " Your study plan came back too." if plan_ok else ""
        await u.message.reply_text(
            f"Restored: {added} lecture(s) added"
            + (f", {skipped} skipped" if skipped else "")
            + f", {recs} progress record(s).{extra}\n"
            "/list to see them.")
        await backup_now(c.bot, min_gap=30)

    # ----------------------------------------------------------- collection
    async def list_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """Lectures grouped by subject. Numbers stay global, so /remove N
        and /subject N keep working exactly as before."""
        sessions = sess_load(u.effective_user.id)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        groups, labels = {}, {}
        for i, lec in enumerate(sessions, start=1):
            subj = str(lec.get("subject") or "").strip()
            if lec.get("name") == MISSED_NAME:
                subj = "Missed questions"
            key = _subject_key(subj) if subj else ""
            labels.setdefault(key, subj or "No subject yet")
            groups.setdefault(key, []).append((i, lec))
        for _k in groups:       # the student's own lecture order
            groups[_k].sort(key=lambda t: (lec_order(t[1]) is None,
                                           lec_order(t[1]) or 0, t[0]))
        # subjects A-Z; "Missed questions" and "No subject yet" go last
        def order(k):
            if k == "":
                return (2, "")
            if k == _subject_key("Missed questions"):
                return (1, k)
            return (0, k)
        lines = [f"\U0001F4DA {len(sessions)} lectures in "
                 f"{len([k for k in groups if k])} subject(s) - "
                 f"{count_questions(sessions)} questions\n"]
        for key in sorted(groups, key=order):
            items = groups[key]
            n_q = count_questions([lec for _, lec in items])
            lines.append(f"\u2501\u2501 {labels[key]} "
                         f"({len(items)} lectures, {n_q} questions) \u2501\u2501")
            for i, lec in items:
                n = count_questions([lec])
                title = lec.get("data", {}).get("title") or lec.get("name")
                o = lec_order(lec)
                tag = f"[L{o}] " if o is not None else ""
                lines.append(f"{tag}{i}- {title} ({n} q)")
            lines.append("")
        if "" in groups:
            lines.append("Lectures with no subject: /subject 1 2 3 Pathology "
                         "(or /subject auto)")
        lines.append("/merge to get one PDF.   /remove N to delete one.\n"
                     "/get Pathology = all lectures of a subject, in your "
                     "order.   /order = set the lecture order.")
        # one row per medical subject: quiz + Anki for that subject only
        rows = []
        for key in sorted(groups, key=order):
            if key and is_medical_subject(labels[key]):
                code = subject_flag(labels[key])
                name = labels[key][:22]
                rows.append([
                    InlineKeyboardButton(f"\U0001F9E0 {name}",
                                         callback_data=f"sq|{code}"),
                    InlineKeyboardButton("\U0001F5C2 Anki",
                                         callback_data=f"sa|{code}")])
        # one button per subject: all its lectures, separate files
        for key in sorted(groups, key=order):
            if key and key != _subject_key("Missed questions"):
                rows.append([InlineKeyboardButton(
                    f"\U0001F4E6 {labels[key][:24]} - send all "
                    f"({len(groups[key])})",
                    callback_data=f"sg|{subject_flag(labels[key])}")])
        kb = InlineKeyboardMarkup(rows) if rows else None
        parts = split_message("\n".join(lines))
        for k, part in enumerate(parts):
            last = k == len(parts) - 1
            await u.message.reply_text(part,
                                       reply_markup=kb if last else None)

    async def on_subject_btn(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """Buttons under /list: sq|code = quiz, sa|code = Anki file."""
        if not is_vip(u):
            return
        q = u.callback_query
        await q.answer()
        uid = q.from_user.id
        sessions = sess_load(uid)
        action, _, code = (q.data or "").partition("|")
        mine = [l for l in sessions
                if subject_flag(l.get("subject")) == code]
        if not mine:
            return await q.message.reply_text(
                "This subject is empty now. Send /list again.")
        subj = str(mine[0].get("subject") or "").strip()
        if action == "sg":
            idxs = [i for i, l in enumerate(sessions)
                    if subject_flag(l.get("subject")) == code]
            return await _send_subject(uid, subj,
                                       order_sort(sessions, idxs),
                                       q.message)
        if action == "sq":
            text, kb = _question_view(uid, sessions, code)
            if not text:
                return await q.message.reply_text(
                    "No questions in this subject yet.")
            return await q.message.reply_text(f"[{subj}]\n\n" + text,
                                              reply_markup=kb)
        path = f"/tmp/anki_{uid}_{code}.txt"
        try:
            n = build_anki_file(mine, path)
            safe = re.sub(r"[^\w\-]+", "_", subj).strip("_") or "subject"
            with open(path, "rb") as f:
                await q.message.reply_document(
                    f, filename=f"anki_{safe}.txt",
                    caption=f"{subj}: {n} cards. {ANKI_HOWTO}")
        finally:
            if os.path.exists(path):
                os.remove(path)

    async def _send_lecture(uid, lec, message, with_notebook=False):
        """Rebuild the lecture's PDF from the saved data and send it. With
        with_notebook, a recording's study notebook (saved beside it) is
        rebuilt and sent too."""
        d = lec.get("data") or {}
        name = str(lec.get("name") or "lecture")
        out = f"/tmp/lec_{uid}_{lec_id(name)}.pdf"
        try:
            await asyncio.to_thread(build_pdf, d, out)
            safe = re.sub(r"[^\w\-]+", "_", name).strip("_") or "lecture"
            with open(out, "rb") as f:
                await message.reply_document(
                    f, filename=safe + "_essay.pdf",
                    caption=f"{d.get('title') or name} "
                            f"({count_questions([lec])} q)",
                    reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton(
                        "\U0001F5C2 Anki",
                        callback_data=f"la|{lec_id(name)}")]]))
        except Exception as ex:
            logger.exception("Could not rebuild lecture PDF")
            await message.reply_text(f"Could not build this PDF: "
                                     f"{str(ex)[:300]}")
        finally:
            if os.path.exists(out):
                os.remove(out)
        nb = lec.get("notebook")
        if with_notebook and isinstance(nb, dict):
            nb_out = out[:-4] + "_nb.pdf"
            try:
                await asyncio.to_thread(build_notebook_pdf, nb, nb_out,
                                        d.get("title") or "")
                safe = re.sub(r"[^\w\-]+", "_", name).strip("_") or "lecture"
                with open(nb_out, "rb") as f:
                    await message.reply_document(
                        f, filename=safe + "_notebook.pdf",
                        caption=("\U0001F4D3 Study Notebook + Drawings: "
                                 + str(d.get("title") or name))[:200])
            except Exception:
                logger.warning("Could not rebuild the notebook PDF",
                               exc_info=True)
                await message.reply_text("Could not rebuild the notebook "
                                         "PDF for this lecture.")
            finally:
                if os.path.exists(nb_out):
                    os.remove(nb_out)

    async def on_lecture_btn(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """Buttons under /list: lp|id = send that lecture's PDF."""
        if not is_vip(u):
            return
        q = u.callback_query
        await q.answer("Preparing the PDF...")
        uid = q.from_user.id
        _, _, lid = (q.data or "").partition("|")
        lec = next((l for l in sess_load(uid)
                    if lec_id(l.get("name")) == lid), None)
        if not lec:
            return await q.message.reply_text(
                "This lecture is not in your collection anymore. "
                "Send /list again.")
        await _send_lecture(uid, lec, q.message)

    async def get_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/get N : the PDF of lecture number N (numbers from /list)."""
        uid = u.effective_user.id
        sessions = sess_load(uid)
        args = list(c.args or [])
        if not args or not args[0].isdigit():
            # /get Pathology  or  /get subject Pathology
            if args and args[0].lower() == "subject":
                args = args[1:]
            if args or not sessions:
                return await _get_subject(u, " ".join(args))
        nums = [int(a) for a in args if a.isdigit()]
        if not nums or not all(1 <= n <= len(sessions) for n in nums):
            return await u.message.reply_text(
                "Usage: /get 11   (several: /get 11 12)\n"
                "A whole subject: /get Pathology\n"
                "Use /list to see the numbers.")
        for n in nums[:10]:
            await _send_lecture(uid, sessions[n - 1], u.message,
                                with_notebook=True)

    async def remove(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        nums = [int(a) for a in (c.args or []) if a.isdigit()]
        if not nums:
            return await u.message.reply_text(
                "Usage: /remove 2   (or several: /remove 2 5 7)\n"
                "Use /list to see the numbers.")
        sessions = sess_load(uid)
        picked = sorted({n for n in nums if 1 <= n <= len(sessions)},
                        reverse=True)
        if not picked:
            return await u.message.reply_text(
                "No lecture with that number. Use /list.")
        gone_qids = set()
        removed = []
        trash_save(uid, [(n, sessions[n - 1]) for n in picked])
        for n in picked:  # highest first so numbers do not shift
            lec = sessions[n - 1]
            title = lec.get("data", {}).get("title") or lec.get("name")
            for sec in lec.get("data", {}).get("sections", []):
                for it in sec.get("items", []):
                    gone_qids.add(qid_of(it))
            if sess_remove(uid, n):
                removed.append(f"{n}- {title}")
        # drop study progress that belonged only to the removed lectures
        left = {qid_of(it)
                for lec in sess_load(uid)
                for sec in lec.get("data", {}).get("sections", [])
                for it in sec.get("items", [])}
        prog = progress_load(uid)
        dead = [q for q in gone_qids if q in prog and q not in left]
        if dead:
            for q in dead:
                prog.pop(q, None)
            _json_save(_prog_path(uid), prog)
        await u.message.reply_text(
            "Removed:\n" + "\n".join(reversed(removed))
            + "\n\nThe numbers changed - /list to see them.\n"
            "Removed by mistake? /undo brings it back.")

    async def dedupe_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/dedupe: remove the lectures that are in the list twice."""
        uid = u.effective_user.id
        removed = await asyncio.to_thread(sess_dedupe, uid)
        if not removed:
            return await u.message.reply_text(
                "No duplicates found. Every lecture in /list is different.")
        trash_save(uid, [(n, lec) for n, lec, _ in removed])
        lines = []
        for n, lec, keep in removed:
            title = (lec.get("data") or {}).get("title") or lec.get("name")
            lines.append(f"{n}- {title}  (same as {keep})")
        await u.message.reply_text(
            f"Removed {len(removed)} duplicate(s):\n" + "\n".join(lines)
            + "\n\nThe first copy of each stays. The numbers changed - "
            "/list to see them.\nNot a duplicate? /undo brings them back.")

    async def clear(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        trash_save(uid, list(enumerate(sess_load(uid), start=1)))
        sess_clear(uid)
        await u.message.reply_text(
            "Your collection is now empty.\n"
            "Changed your mind? /undo brings everything back.")

    async def undo(u: Update, c: ContextTypes.DEFAULT_TYPE):
        back = undo_restore(u.effective_user.id)
        if not back:
            return await u.message.reply_text("Nothing to undo.")
        await u.message.reply_text(
            f"Brought back {len(back)} lecture(s):\n"
            + "\n".join(f"- {t}" for t in back) + "\n\n/list to see them.")

    async def rename(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        args = c.args or []
        if len(args) < 2 or not args[0].isdigit():
            return await u.message.reply_text(
                "Usage: /rename 2 New title\nUse /list to see the numbers.")
        items = sess_load(uid)
        n = int(args[0])
        if not 1 <= n <= len(items):
            return await u.message.reply_text(
                "No lecture with that number. Use /list.")
        new_title = " ".join(args[1:]).strip()[:120]
        items[n - 1].setdefault("data", {})["title"] = new_title
        _json_save(_sess_path(uid), items)
        await u.message.reply_text(f"Renamed lecture {n}: {new_title}")

    async def search(u: Update, c: ContextTypes.DEFAULT_TYPE):
        text = " ".join(c.args or []).strip()
        if not text:
            return await u.message.reply_text(
                "Find a word in all your lectures (instant, no AI):\n"
                "/search meningitis")
        sessions = sess_load(u.effective_user.id)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        hits, total = search_notes(sessions, text)
        if not hits:
            return await u.message.reply_text(
                f"Nothing found for: {text}\n"
                "Try one word, or /ask for a full answer.")
        out = [f"Found {total} note(s) for: {text}\n"]
        for _, n, title, it in hits:
            page = f", p.{it['page']}" if it.get("page") else ""
            ans = str(it.get("a", "")).replace("\n", " ; ")
            if len(ans) > 350:
                ans = ans[:350].rstrip() + "..."
            star = "* " if it.get("star") else ""
            out.append(f"{star}[{n}- {title}{page}]\nQ: {it.get('q', '')}\n"
                       f"A: {ans}\n")
        if total > len(hits):
            out.append(f"...and {total - len(hits)} more. Add another word "
                       "to narrow it down.")
        for part in split_message("\n".join(out)):
            await u.message.reply_text(part)

    # ====================================================== bulk commands
    # (the engine is at module level: see "BULK ENGINE")
    bulk_active = {}      # uid -> job id (one big request per student)
    bulk_ctxs = {}        # job id -> BulkCtx (for /stopbulk)

    async def _bulk_launch(bot, uid, chat_id, kind, args, quota_key=None):
        """Start (or continue) a staged job. Returns False if the student
        already has one running."""
        if uid in bulk_active:
            return False
        jid = bulk_jid(uid, kind, args)
        job = bulk_find(uid, kind, args)
        resumed = job is not None
        if job is None:
            job = {"id": jid, "uid": int(uid), "chat_id": chat_id,
                   "kind": kind, "args": args, "stages": {}, "attempts": 0}
        job["chat_id"] = chat_id
        job["quota_key"] = quota_key
        job["running"] = True
        bulk_save(job)
        bulk_active[uid] = job["id"]
        _spawn(_bulk_run(bot, job, resumed=resumed, again=resumed))
        return True

    async def _bulk_run(bot, job, resumed=False, again=False):
        uid, chat = job["uid"], job["chat_id"]
        bulk_active[uid] = job["id"]
        loop = asyncio.get_running_loop()
        head = ""
        if resumed and not again:
            head = ("\U0001F504 The bot restarted. Continuing your request "
                    "from the last finished part.\n")
        elif again:
            head = ("\U0001F501 Continuing your unfinished request: parts "
                    "already sent are skipped.\n")
        msg = None
        try:
            msg = await bot.send_message(
                chat, head + BULK_INTRO.get(job["kind"], "Working...")
                + "\n(/stopbulk to stop)")
        except Exception:
            pass

        async def edit(text):
            if msg is None:
                return
            try:
                await msg.edit_text((head + text)[:3500])
            except Exception:
                pass

        store = _bulk_chat()
        remote = _TgCheckpoint(bot, store, loop) if store is not None else None
        ctx = BulkCtx(bot, loop, job, remote, edit)
        bulk_ctxs[job["id"]] = ctx
        note, err, keep = "", None, False
        try:
            async with slot():
                note = await asyncio.to_thread(
                    BULK_PIPES[job["kind"]], ctx, job.get("args") or {})
        except BulkCancelled:
            err = f"Stopped. {ctx.sent} file(s) were already sent."
        except BulkNothing as ex:
            err = str(ex)
        except BulkFailed as ex:
            err, keep = str(ex), True
        except Exception as ex:
            logger.exception("Bulk job %s failed", job.get("kind"))
            err = (f"Stopped: {str(ex)[:250] or ex.__class__.__name__}\n"
                   f"{ctx.sent} file(s) were sent before this. Send the same "
                   "command again: it continues from the last finished part.")
            keep = True
        finally:
            bulk_ctxs.pop(job["id"], None)
            bulk_active.pop(uid, None)
        if err:
            if ctx.sent == 0 and job.get("quota_key"):
                quota_refund(job["quota_key"])
            if keep:
                job["running"] = False
                bulk_save(job)
            else:
                bulk_remove(job["id"])
                ctx.cleanup()
            await edit(err)
            return
        bulk_remove(job["id"])
        ctx.cleanup()
        try:
            if msg is not None:
                await msg.delete()
        except Exception:
            pass
        text = (note or "Done.")
        for part in split_message(f"\u2705 Done: {ctx.sent} file(s) sent.\n"
                                  + text):
            try:
                await bot.send_message(chat, part)
            except Exception:
                pass

    async def resume_bulk(app):
        """At start: continue the bulk jobs the last run did not finish."""
        now = time.time()
        for job in bulk_all():
            if now - float(job.get("t", 0)) > BULK_KEEP_SEC:
                bulk_remove(job["id"])
                continue
            if not job.get("running"):
                continue            # it failed on its own: waits for a retry
            if int(job.get("attempts", 0)) >= MAX_RESUMES:
                bulk_remove(job["id"])
                if job.get("quota_key"):
                    quota_refund(job["quota_key"])
                try:
                    await app.bot.send_message(
                        job["chat_id"],
                        "I could not finish your big request after "
                        "restarts. Please send the command again.")
                except Exception:
                    pass
                continue
            job["attempts"] = int(job.get("attempts", 0)) + 1
            bulk_save(job)
            bulk_active[job["uid"]] = job["id"]
            _spawn(_bulk_run(app.bot, job, resumed=True))

    async def stopbulk_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/stopbulk: stop the big request after the current part (or
        forget an unfinished one so the next command starts from zero)."""
        uid = u.effective_user.id
        ctx = bulk_ctxs.get(bulk_active.get(uid))
        if ctx is not None:
            ctx.cancel.set()
            return await u.message.reply_text(
                "Stopping after the part that is being made...")
        n = bulk_forget(uid)
        await u.message.reply_text(
            "Nothing is running."
            + (f" Cleared {n} unfinished request(s): the next command "
               "starts from zero." if n else ""))


    async def merge(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        one_file = bool(c.args) and c.args[0].lower() in ("all", "one")
        args = {"one_file": one_file}
        if uid in bulk_active:
            return await u.message.reply_text(BULK_BUSY_MSG)
        qk = None
        if not bulk_find(uid, "merge", args):       # continuing is free
            need_ai = (not one_file) and any(
                not str(l.get("subject") or "").strip()
                for l in sessions if l.get("name") != MISSED_NAME)
            if need_ai:
                if not ai_take(u):
                    return await u.message.reply_text(AI_LIMIT_MSG)
                qk = None if is_vip(u) else ai_key(u)
        await _bulk_launch(c.application.bot, uid, u.effective_chat.id,
                           "merge", args, qk)

    async def _send_anki(message, uid, lecs, label):
        path = f"/tmp/anki_{uid}_{secrets.token_hex(3)}.txt"
        try:
            n = await asyncio.to_thread(build_anki_file, lecs, path)
            if not n:
                return await message.reply_text(
                    "No questions to make cards from.")
            safe = re.sub(r"[^\w\-]+", "_", str(label)).strip("_")[:50]
            with open(path, "rb") as f:
                await message.reply_document(
                    f, filename=f"anki_{safe or 'cards'}.txt",
                    caption=f"{str(label)[:200]}: {n} cards. {ANKI_HOWTO}")
        finally:
            if os.path.exists(path):
                os.remove(path)

    async def anki(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/anki = everything, /anki 3 = one lecture, /anki 3 5 = several,
        /anki Pathology = one subject."""
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        args = list(c.args or [])
        if not args:
            return await _send_anki(u.message, uid, sessions, "All lectures")
        if all(a.isdigit() for a in args):
            nums = list(dict.fromkeys(int(a) for a in args))
            if not all(1 <= n <= len(sessions) for n in nums):
                return await u.message.reply_text(
                    "No lecture with that number. Use /list.")
            lecs = [sessions[n - 1] for n in nums]
            label = ((lecs[0].get("data") or {}).get("title")
                     or lecs[0].get("name") if len(lecs) == 1
                     else f"{len(lecs)} lectures")
            return await _send_anki(u.message, uid, lecs, label)
        subj, found = find_subject(sessions, " ".join(args))
        if not subj:
            return await u.message.reply_text(
                "Usage: /anki 3 (one lecture) or /anki Pathology.\n"
                "Subjects: " + (", ".join(found) or "none yet"))
        await _send_anki(u.message, uid, [sessions[i] for i in found], subj)

    async def on_anki_btn(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """The Anki button under a lecture PDF: la|id."""
        if not is_vip(u):
            return
        q = u.callback_query
        await q.answer("Preparing the cards...")
        uid = q.from_user.id
        lid = (q.data or "").partition("|")[2]
        lec = next((l for l in sess_load(uid)
                    if lec_id(l.get("name")) == lid), None)
        if not lec:
            return await q.message.reply_text(
                "This lecture is not in your collection anymore.")
        await _send_anki(q.message, uid, [lec],
                         (lec.get("data") or {}).get("title")
                         or lec.get("name"))

    # ----------------------------------------------------------------- quiz
    def _question_view(uid, sessions, flag):
        pick = quiz_pick(sessions, flag, progress_load(uid))
        if not pick:
            return None, None
        li, si, ii = pick
        title, it = quiz_item(sessions, li, si, ii)
        mark = "[!] " if it.get("star") else ""
        text = f"{title}\n\nQuestion:\n{mark}{it['q']}"
        kb = InlineKeyboardMarkup([[InlineKeyboardButton(
            "Show answer", callback_data=f"qa|{li}|{si}|{ii}|{flag}")]])
        return text, kb

    async def quiz(u: Update, c: ContextTypes.DEFAULT_TYPE):
        args = c.args or []
        if args and args[0].isdigit():     # /quiz 3 = only lecture 3
            n = int(args[0])
            total = len(sess_load(u.effective_user.id))
            if not 1 <= n <= total:
                return await u.message.reply_text(
                    "No lecture with that number. Use /list.")
            return await _send_quiz(u, f"l{n}")
        if args:                           # /quiz Microbiology
            code = subject_flag(" ".join(args))
            if any(subject_flag(l.get("subject")) == code
                   for l in sess_load(u.effective_user.id)):
                return await _send_quiz(u, code)
            return await u.message.reply_text(
                "No subject with that name. Use /list to see the subjects.")
        await _send_quiz(u, "a")

    async def today_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        streak, week = streak_info(uid)
        day = _today()
        done = week[-1][1]
        due = due_count(sessions, progress_load(uid), day)
        top = max([n for _, n in week] + [1])
        bars = "".join(" ▁▂▃▄▅▆▇█"[min(8, -(-n * 8 // top))] if n else "·"
                       for _, n in week)
        if streak:
            line = f"Streak: {streak} day(s) in a row"
        else:
            line = "No streak yet - answer one question to start it"
        lines = [line,
                 f"Answered today: {done}",
                 f"Last 7 days: {bars}  ({sum(n for _, n in week)} total)",
                 f"Due for review now: {due}", ""]
        if due:
            lines.append("/quiz - the due ones come first.")
        else:
            lines.append("Nothing due. /quiz to learn new questions, or "
                         "/quiz 3 for lecture 3 only.")
        await u.message.reply_text("\n".join(lines))

    async def quiz_star(u: Update, c: ContextTypes.DEFAULT_TYPE):
        await _send_quiz(u, "s")

    async def _send_quiz(u: Update, flag):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        text, kb = _question_view(uid, sessions, flag)
        if not text:
            note = ("No highlighted questions yet." if flag == "s" and
                    sessions else "Your collection is empty. "
                    "Send lecture PDFs first.")
            return await u.message.reply_text(note)
        await u.message.reply_text(text, reply_markup=kb)

    def _answer_kb(base, flag, explain=True):
        row2 = []
        if explain:
            row2.append(InlineKeyboardButton(
                "\U0001F4A1 اشرحلي ببساطة", callback_data=f"qx|{base}"))
        row2.append(InlineKeyboardButton("Skip", callback_data=f"qn|{flag}"))
        return InlineKeyboardMarkup([
            [InlineKeyboardButton("I knew it", callback_data=f"qk|{base}|1"),
             InlineKeyboardButton("Forgot", callback_data=f"qk|{base}|0")],
            row2])

    async def on_quiz(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not is_vip(u):
            return
        q = u.callback_query
        await q.answer()
        uid = q.from_user.id
        sessions = sess_load(uid)
        parts = (q.data or "").split("|")
        try:
            if parts[0] == "qa":
                li, si, ii = int(parts[1]), int(parts[2]), int(parts[3])
                flag = parts[4]
                found = quiz_item(sessions, li, si, ii)
                if not found:
                    return await q.edit_message_text(
                        "Your collection changed. Send /quiz again.")
                title, it = found
                text = (f"{title}\n\nQuestion:\n{it['q']}\n\n"
                        f"Answer:\n{it['a']}")
                if it.get("page"):
                    text += f"\n\n(page {it['page']})"
                base = f"{li}|{si}|{ii}|{flag}"
                await q.edit_message_text(
                    text, reply_markup=_answer_kb(base, flag))
                return
            if parts[0] == "qx":            # "explain simply"
                li, si, ii, flag = (int(parts[1]), int(parts[2]),
                                    int(parts[3]), parts[4])
                found = quiz_item(sessions, li, si, ii)
                if not found:
                    return await q.edit_message_text(
                        "Your collection changed. Send /quiz again.")
                title, it = found
                base = f"{li}|{si}|{ii}|{flag}"
                text = (f"{title}\n\nQuestion:\n{it['q']}\n\n"
                        f"Answer:\n{it['a']}")
                if it.get("page"):
                    text += f"\n\n(page {it['page']})"
                await q.edit_message_text(
                    text + "\n\n\u23F3 ...",
                    reply_markup=_answer_kb(base, flag, explain=False))
                try:
                    async with slot():
                        notes = lecture_context(sessions[li], si,
                                                qid_of(it))
                        expl = await asyncio.to_thread(
                            explain_gemini, it["q"], it["a"], notes)
                except Exception as err:
                    logger.exception("Explain failed")
                    return await q.edit_message_text(
                        text + f"\n\n(Explanation failed: "
                        f"{str(err)[:120]})\nTap the button to try again.",
                        reply_markup=_answer_kb(base, flag))
                return await q.edit_message_text(
                    (text + "\n\n\U0001F4A1 " + expl)[:4000],
                    reply_markup=_answer_kb(base, flag, explain=False))
            flag = parts[1]
            if parts[0] == "qk":
                li, si, ii, flag = (int(parts[1]), int(parts[2]),
                                    int(parts[3]), parts[4])
                found = quiz_item(sessions, li, si, ii)
                if found:
                    progress_record(uid, qid_of(found[1]), parts[5] == "1")
            text, kb = _question_view(uid, sessions, flag)
            if not text:
                return await q.edit_message_text(
                    "No questions available. Send /quiz again.")
            await q.edit_message_text(text, reply_markup=kb)
        except Exception:
            logger.exception("Quiz callback failed")

    async def weak(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        prog = progress_load(uid)
        total, new, learning, known = progress_summary(sessions, prog)
        summary = (f"Known: {known} | Learning: {learning} | "
                   f"Not seen yet: {new} (of {total})")
        groups = weak_groups(sessions, prog)
        if not groups:
            return await u.message.reply_text(
                "No weak spots yet.\n" + summary + "\nUse /quiz and tap "
                "'Forgot' on what you miss, or take an /exam.")
        out = f"/tmp/weak_{uid}.pdf"
        try:
            await asyncio.to_thread(build_sheet_pdf, "Weak Spots",
                                    groups, out)
            with open(out, "rb") as f:
                await u.message.reply_document(
                    f, filename="Weak_Spots.pdf", caption=summary)
        finally:
            if os.path.exists(out):
                os.remove(out)

    # ----------------------------------------------- AI limits (non-owners)
    AI_LIMIT_MSG = ("You reached today's limit for this feature. "
                    "It resets at midnight (Cairo time).")

    def ai_key(u):
        return f"ai_{u.effective_user.id}"

    def ai_check(u) -> bool:
        return is_vip(u) or quota_left(ai_key(u), _ai_limit()) > 0

    def ai_take(u) -> bool:
        if is_vip(u):
            return True
        return quota_take(ai_key(u), _ai_limit())[0]

    def ai_refund(u):
        if not is_vip(u):
            quota_refund(ai_key(u))

    # ------------------------------------------------------------ mock exam
    async def exam(u: Update, c: ContextTypes.DEFAULT_TYPE):
        await _exam_start(u, c, "a")

    async def exam_star(u: Update, c: ContextTypes.DEFAULT_TYPE):
        await _exam_start(u, c, "s")

    async def _exam_start(u: Update, c, flag):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        n = int(c.args[0]) if c.args and c.args[0].isdigit() else 5
        n = max(1, min(n, 15))
        picks = weighted_sample(sessions, flag, progress_load(uid), n)
        if not picks:
            return await u.message.reply_text(
                "No highlighted questions yet." if sessions and flag == "s"
                else "Your collection is empty. Send lecture PDFs first.")
        if not ai_check(u):
            return await u.message.reply_text(AI_LIMIT_MSG)
        items = [quiz_item(sessions, *p) for p in picks]
        c.user_data["exam"] = {"items": items, "answers": [None] * len(items),
                               "idx": 0}
        await u.message.reply_text(
            f"Mock exam: {len(items)} questions. Answer each one by typing "
            "or by sending a voice note. /skip skips a question, "
            "/exam_stop cancels.\n\n"
            f"Question 1/{len(items)}:\n{items[0][1]['q']}")

    async def exam_stop(u: Update, c: ContextTypes.DEFAULT_TYPE):
        had = c.user_data.pop("exam", None)
        await u.message.reply_text(
            "Exam cancelled." if had else "No exam is running.")

    async def _store_answer(u: Update, c, answer) -> bool:
        exm = c.user_data.get("exam")
        if not exm or exm["idx"] >= len(exm["items"]):
            return False
        exm["answers"][exm["idx"]] = answer
        exm["idx"] += 1
        n = len(exm["items"])
        if exm["idx"] >= n:
            await _grade(u, c)
        else:
            await u.message.reply_text(
                f"Question {exm['idx'] + 1}/{n}:\n"
                f"{exm['items'][exm['idx']][1]['q']}")
        return True

    async def skip(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not await _store_answer(u, c, None):
            await u.message.reply_text("No exam is running. Try /exam 5")

    async def grade_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        exm = c.user_data.get("exam")
        if exm and exm["idx"] >= len(exm["items"]):
            await _grade(u, c)
        else:
            await u.message.reply_text("Nothing to grade yet.")

    async def _grade(u: Update, c):
        exm = c.user_data["exam"]
        uid = u.effective_user.id
        if not ai_take(u):
            return await u.message.reply_text(AI_LIMIT_MSG)
        msg = await u.message.reply_text("Grading your answers...")
        try:
            async with slot():
                grades = await asyncio.to_thread(
                    grade_exam, exm["items"], exm["answers"])
        except Exception as err:
            ai_refund(u)
            logger.exception("Grading failed")
            return await msg.edit_text(
                f"Grading failed: {str(err)[:300]}\n"
                "Your answers are kept. Send /grade to try again.")
        for (title, it), g in zip(exm["items"], grades):
            progress_record(uid, qid_of(it), g["score"] >= 7)
        c.user_data.pop("exam", None)
        await msg.delete()
        for part in split_message(exam_report(exm["items"], grades)):
            await u.message.reply_text(part)

    # ------------------------------------------------------------------ ask
    async def ask(u: Update, c: ContextTypes.DEFAULT_TYPE):
        question = " ".join(c.args or []).strip()
        if not question:
            return await u.message.reply_text(
                "Ask me about your lectures, e.g.\n"
                "/ask what are the virulence factors of N. meningitidis")
        sessions = sess_load(u.effective_user.id)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        if not ai_take(u):
            return await u.message.reply_text(AI_LIMIT_MSG)
        msg = await u.message.reply_text("Searching your lectures...")
        hits = retrieve(sessions, question)
        try:
            async with slot():
                answer = await asyncio.to_thread(ask_gemini, question, hits)
        except Exception as err:
            ai_refund(u)
            logger.exception("Ask failed")
            return await msg.edit_text(f"Failed: {str(err)[:300]}")
        await msg.delete()
        for part in split_message(answer):
            await u.message.reply_text(part)

    # ------------------------------------------------ /mcq (multiple choice)
    async def _mcq_send(bot, chat_id, uid, sid, i, qs):
        """Send question i as a Telegram quiz poll."""
        q = qs[i]
        intro, question, options = mcq_poll_parts(q, i, len(qs))
        if intro:
            await bot.send_message(chat_id, intro)
        msg = await bot.send_poll(
            chat_id, question[:300], options, type="quiz",
            is_anonymous=settings_load(uid)["anonymous"],
            explanation=q["why"][:200],
            api_kwargs={"correct_option_ids": [q["ans"]]})
        await asyncio.to_thread(poll_map_add, msg.poll.id, uid, sid, i,
                                chat_id)

    async def _mcq_voted(c, poll_id, k, voter=None):
        found = poll_map_get(poll_id)
        if not found:
            return
        uid, sid, i, chat_id = found
        if voter is not None and voter != uid:
            return          # someone else answered a forwarded poll
        res = await asyncio.to_thread(mcq_answer, uid, sid, i, k)
        if not res or not res[1]:
            return
        qd, _, d = res
        if qd["pick"] == qd["ans"]:
            streak_mark(uid)
        else:
            await _mcq_wrong(c, uid, qd)
        n = len(d["qs"])
        await c.bot.send_message(
            chat_id, mcq_text(qd, i, n, True),
            reply_markup=_mcq_kb_after(sid, i, n))

    async def on_poll_answer(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """Non-anonymous polls: Telegram says who voted."""
        ans = u.poll_answer
        if ans.user and ans.option_ids:
            await _mcq_voted(c, ans.poll_id, ans.option_ids[0], ans.user.id)

    async def on_poll_state(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """Anonymous polls: only the vote counts arrive."""
        poll = u.poll
        if not poll.is_anonymous or poll.total_voter_count != 1:
            return
        for k, o in enumerate(poll.options):
            if o.voter_count:
                return await _mcq_voted(c, poll.id, k)

    def _settings_view(uid):
        st = settings_load(uid)
        tick = "\u2705 "
        kb = InlineKeyboardMarkup([
            [InlineKeyboardButton(
                (tick if st["options"] == v else "") + f"{v} اختيارات",
                callback_data=f"st|options|{v}") for v in (4, 5)],
            [InlineKeyboardButton(
                (tick if st["anonymous"] == v else "") + label,
                callback_data=f"st|anonymous|{int(v)}")
             for v, label in ((True, "Anonymous"), (False, "إظهار الأسماء"))],
        ])
        text = ("\u2699\uFE0F إعدادات أسئلة MCQ\n\n"
                f"عدد الاختيارات: {st['options']}\n"
                "الـ Poll: " + ("Anonymous (مش بيبان مين حل)"
                               if st["anonymous"]
                               else "بيبان مين اللي حل") +
                "\n\nالإعداد بيفضل محفوظ لحد ما تغيره، "
                "وبيتطبق على الأسئلة الجديدة.")
        return text, kb

    async def settings_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        text, kb = _settings_view(u.effective_user.id)
        await u.message.reply_text(text, reply_markup=kb)

    async def on_settings(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not is_vip(u):
            return
        q = u.callback_query
        await q.answer("اتحفظ")
        _, key, raw = q.data.split("|")
        value = int(raw) if key == "options" else raw == "1"
        uid = q.from_user.id
        if settings_load(uid)[key] == value:
            return
        await asyncio.to_thread(settings_set, uid, key, value)
        text, kb = _settings_view(uid)
        await q.edit_message_text(text, reply_markup=kb)
        await backup_now(c.bot, min_gap=120)

    def _mcq_kb_after(sid, i, n, explain=True):
        row = []
        if explain:
            row.append(InlineKeyboardButton(
                "\U0001F4A1 اشرحلي ببساطة", callback_data=f"mx|{sid}|{i}"))
        row.append(InlineKeyboardButton(
            "النتيجة \u25B6" if i + 1 >= n else "التالي \u25B6",
            callback_data=f"mn|{sid}|{i}"))
        return InlineKeyboardMarkup([row])

    async def mcq_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/mcq [lecture N | subject | all | star] [how many]"""
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        args = list(c.args or [])
        n = MCQ_DEFAULT
        if len(args) >= 2 and args[-1].isdigit():
            n = max(1, min(MCQ_MAX, int(args.pop())))
        flag = "a"
        if args:
            a0 = args[0].lower()
            if a0.isdigit() and len(args) == 1:
                k = int(a0)
                if not 1 <= k <= len(sessions):
                    return await u.message.reply_text(
                        "No lecture with that number. Use /list.")
                flag = f"l{k}"
            elif a0 in ("all", "\u0627\u0644\u0643\u0644") and len(args) == 1:
                flag = "a"
            elif a0 in ("star", "stars", "\u0645\u0647\u0645",
                        "\u0627\u0644\u0645\u0647\u0645") and len(args) == 1:
                flag = "s"
            else:
                code = subject_flag(" ".join(args))
                if not any(subject_flag(l.get("subject")) == code
                           for l in sessions):
                    return await u.message.reply_text(
                        "No subject with that name. Use /list to see the "
                        "subjects.\nExamples: /mcq   /mcq 3   "
                        "/mcq Pathology 8   /mcq star")
                flag = code
        picks = mcq_pick_sources(sessions, flag, progress_load(uid), n)
        if not picks:
            return await u.message.reply_text(
                "No highlighted questions yet." if flag == "s"
                else "No questions to build MCQs from there.")
        if not ai_take(u):
            return await u.message.reply_text(AI_LIMIT_MSG)
        msg = await u.message.reply_text(
            "Another file is being processed, you are in the queue..."
            if job_lock.locked() else
            f"Writing {len(picks)} MCQ(s) from your lectures...")
        loop = asyncio.get_running_loop()

        async def _edit(text):
            try:
                await msg.edit_text(text)
            except Exception:
                pass

        def status(text):
            asyncio.run_coroutine_threadsafe(_edit(text), loop)

        try:
            async with slot():
                qs = await asyncio.to_thread(
                    mcq_generate, sessions, picks, status,
                    settings_load(uid)["options"])
        except Exception as err:
            ai_refund(u)
            logger.exception("MCQ failed")
            return await _edit(f"Failed: {str(err)[:300]}\nTry /mcq again.")
        sid = await asyncio.to_thread(mcq_new, uid, qs)
        try:
            await msg.delete()
        except Exception:
            pass
        await _mcq_send(c.bot, u.effective_chat.id, uid, sid, 0, qs)

    async def _mcq_wrong(c, uid, qd):
        """A wrong answer goes into the weak list: the source question is
        marked as missed and the MCQ itself is saved with the mistakes."""
        try:
            if qd.get("src_qid"):
                progress_record(uid, qd["src_qid"], False)
            item = await asyncio.to_thread(mcq_missed_add, uid, qd)
            if item:
                progress_record(uid, qid_of(item), False)
            await backup_now(c.bot, min_gap=120)
        except Exception:
            logger.exception("Could not save the MCQ mistake")

    async def on_mcq(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not is_vip(u):
            return
        q = u.callback_query
        await q.answer()
        uid = q.from_user.id
        parts = (q.data or "").split("|")
        old = "This MCQ set is old. Send /mcq for a new one."
        try:
            kind, sid, i = parts[0], parts[1], int(parts[2])
            d = mcq_load(uid)
            qs = d.get("qs") or []
            if d.get("id") != sid or not 0 <= i < len(qs):
                return await q.edit_message_text(old)
            n = len(qs)
            qd = qs[i]
            if kind == "mx":
                if qd.get("pick") is None:
                    return
                base = mcq_text(qd, i, n, True)
                await q.edit_message_text(
                    base + "\n\n\u23F3 ...",
                    reply_markup=_mcq_kb_after(sid, i, n, explain=False))
                sessions = sess_load(uid)
                notes = ""
                loc = (find_item_by_qid(sessions, qd["src_qid"])
                       if qd.get("src_qid") else None)
                if loc:
                    notes = lecture_context(sessions[loc[0]], loc[1],
                                            qd["src_qid"])
                question = qd["stem"] + "\n" + "\n".join(
                    f"{MCQ_LETTERS[k]}) {o}"
                    for k, o in enumerate(qd["options"]))
                answer = (f"{MCQ_LETTERS[qd['ans']]}) "
                          f"{qd['options'][qd['ans']]}. {qd['why']}")
                try:
                    async with slot():
                        expl = await asyncio.to_thread(
                            explain_gemini, question, answer, notes)
                except Exception as err:
                    logger.exception("MCQ explain failed")
                    return await q.edit_message_text(
                        base + f"\n\n(Explanation failed: {str(err)[:120]}"
                        ")\nTap the button to try again.",
                        reply_markup=_mcq_kb_after(sid, i, n))
                return await q.edit_message_text(
                    (base + "\n\n\U0001F4A1 " + expl)[:4000],
                    reply_markup=_mcq_kb_after(sid, i, n, explain=False))
            if kind == "mn":
                nxt = i + 1
                if nxt < n:
                    # remove the buttons first, so a double tap sends once
                    await q.edit_message_reply_markup(None)
                    chat_id = q.message.chat.id
                    if qs[nxt].get("pick") is not None:   # already answered
                        return await c.bot.send_message(
                            chat_id, mcq_text(qs[nxt], nxt, n, True),
                            reply_markup=_mcq_kb_after(sid, nxt, n))
                    return await _mcq_send(c.bot, chat_id, uid, sid, nxt, qs)
                score = int(d.get("score", 0))
                wrong = [x for x in qs if x.get("pick") is not None
                         and x["pick"] != x["ans"]]
                lines = [f"\U0001F3C1 MCQ set finished: {score}/{n}"]
                if wrong:
                    lines += ["", "Missed (saved in your weak list):"]
                    lines += [f"- {x['stem'][:90]}" for x in wrong]
                lines += ["", "/mcq - a new set   /weak - PDF of what you "
                          "keep forgetting   /quiz_star - your mistakes"]
                return await q.edit_message_text("\n".join(lines))
        except Exception:
            logger.exception("MCQ callback failed")

    # ------------------------------------------------------------- /listen
    async def listen_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/listen Pathology | /listen 3 [minutes] | /listen check"""
        uid = u.effective_user.id
        args = list(c.args or [])
        loop = asyncio.get_running_loop()
        if args and args[0].lower() == "check":
            msg = await u.message.reply_text("Testing the speech models...")
            try:
                model, secs = await asyncio.to_thread(tts_check)
                return await msg.edit_text(
                    f"\u2705 Audio works with {model} (test clip "
                    f"{secs:.1f}s).\nUse /listen Pathology")
            except Exception as err:
                return await msg.edit_text(
                    "\u274C Your Gemini key could not make audio.\n"
                    f"{str(err)[:300]}\n\nIf you know the right model, set "
                    "TTS_MODELS=model-name in the environment.")
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        minutes = LISTEN_MINUTES
        if len(args) >= 2 and args[-1].isdigit():
            minutes = max(2, min(10, int(args.pop())))
        if not args:
            _, names = find_subject(sessions, "")
            return await u.message.reply_text(
                "Which subject? e.g. /listen Pathology\n"
                "Or one lecture: /listen 3   (add minutes: /listen 3 8)\n"
                "Test your key first: /listen check"
                + (("\nYour subjects: " + ", ".join(names)) if names
                   else ""))
        if args[0].isdigit() and len(args) == 1:
            k = int(args[0])
            if not 1 <= k <= len(sessions):
                return await u.message.reply_text(
                    "No lecture with that number. Use /list.")
            lecs = [(k, sessions[k - 1])]
            label = f"lecture {k}: {_lec_title(sessions[k - 1])}"
            short = _lec_title(sessions[k - 1]) or f"Lecture {k}"
        else:
            name, res = find_subject(sessions, " ".join(args))
            if name is None:
                return await u.message.reply_text(
                    "No single subject matches that name. "
                    + ("Your subjects: " + ", ".join(res) if res
                       else "Use /subject first."))
            lecs = [(i + 1, sessions[i]) for i in res]
            label = f"the subject {name}"
            short = name
        if not ai_take(u):
            return await u.message.reply_text(AI_LIMIT_MSG)
        msg = await u.message.reply_text(
            "Another file is being processed, you are in the queue..."
            if job_lock.locked() else
            f"Writing a {minutes}-minute audio script for {short}...")

        async def _edit(text):
            try:
                await msg.edit_text(text)
            except Exception:
                pass

        def status(text):
            asyncio.run_coroutine_threadsafe(_edit(text), loop)

        base = f"/tmp/listen_{uid}_{secrets.token_hex(3)}"
        path = None
        try:
            async with slot():
                script = await asyncio.to_thread(
                    listen_script, label, lecs, minutes, status)
                try:
                    pcm, rate, model, _ = await asyncio.to_thread(
                        tts_render, script["script"], status)
                except TtsUnavailable as err:
                    ai_refund(u)
                    await _edit(
                        "\u26A0\uFE0F I wrote the summary, but your Gemini "
                        "key could not make the audio (no speech model "
                        "worked).\nCheck with /listen check, or set "
                        "TTS_MODELS in the environment.\n"
                        f"({str(err)[:160]})\n\nHere is the text instead:")
                    for part in split_message(script["script"]):
                        await u.message.reply_text(part)
                    return
                path, kind = await asyncio.to_thread(pcm_to_file, pcm, rate,
                                                     base)
            secs = int(len(pcm) / (2 * rate))
            title = script.get("title") or short
            caption = (f"\U0001F3A7 {title} ({secs // 60}:{secs % 60:02d})"
                       )[:200]
            fname = re.sub(r"[^\w\-]+", "_", short).strip("_") or "Summary"
            with open(path, "rb") as f:
                if kind == "wav":
                    await u.message.reply_document(
                        f, filename=f"{fname}_listen.wav", caption=caption)
                elif kind == "ogg":
                    await u.message.reply_voice(f, duration=secs,
                                                caption=caption)
                else:
                    await u.message.reply_audio(
                        f, filename=f"{fname}_listen.{kind}",
                        title=title[:60], performer="Revision",
                        duration=secs, caption=caption)
            try:
                await msg.delete()
            except Exception:
                pass
        except Exception as err:
            ai_refund(u)
            logger.exception("Listen failed")
            await _edit(f"Failed: {str(err)[:300]}")
        finally:
            for ext in (".wav", ".m4a", ".mp3", ".ogg"):
                if os.path.exists(base + ext):
                    try:
                        os.remove(base + ext)
                    except OSError:
                        pass

    # ------------------------------------------------------------- /video
    def _vcap(short, part, parts, title, seconds, chapters=None):
        cap = f"\U0001F3AC {short}"
        if parts > 1:
            cap += f" - part {part}/{parts}"
        if title:
            cap += f": {title}"
        m, sec = divmod(int(seconds), 60)
        head = f"{cap} ({m}:{sec:02d})"[:200]
        if not chapters:
            return head
        # Telegram makes 0:08-style times tappable: tap = jump there.
        # \u2B50 = the doctor stressed it / you highlighted it.
        lines = []
        for ch in chapters:
            try:
                cm, cs = divmod(int(ch[0]), 60)
                star = "\u2B50 " if ch[2] else ""
                lines.append(f"{cm}:{cs:02d} {star}{ch[1]}")
            except Exception:
                continue
        out = head + "\n\n\U0001F4CD " + "\n".join(lines)
        return out[:1000]

    async def _send_stored(u, short, ent) -> bool:
        """Send a stored video again (by file_id: nothing is uploaded or
        generated). False = nothing was sent and the caller makes it."""
        n = int(ent["n"])
        for i in range(1, n + 1):
            pt = ent["parts"][str(i)]
            try:
                await u.message.reply_video(
                    pt["file_id"], duration=pt["seconds"],
                    width=pt["width"], height=pt["height"],
                    caption=_vcap(short, i, n, pt["title"], pt["seconds"],
                                  pt.get("chapters")),
                    supports_streaming=True, read_timeout=120,
                    write_timeout=120)
            except Exception:
                logger.warning("stored video part %s could not be sent", i,
                               exc_info=True)
                if i == 1:
                    return False
                break
        try:
            await u.message.reply_text(
                "\U0001F4E6 الفيديو ده اتعمل قبل كده وده المحفوظ (من غير "
                "توليد جديد).\nلو عايز نسخة جديدة اكتب /redo")
        except Exception:
            pass
        return True

    async def _video_run(u, c, short, *, notes=None, pdf_file_id=None,
                         extra="", redo=False):
        """Shared by /video (saved lectures), a lecture PDF sent for a
        video and /redo.
        1. the same lecture already made -> it is sent again from the
           storage (no generation, no try used) unless redo;
        2. otherwise ONE video at a time is made; finished scenes are
           parked in VIDEO_CHAT_ID (resume after a restart) and every
           finished video is kept in VIDEO_STORAGE_ID."""
        import shutil
        uid = u.effective_user.id
        loop = asyncio.get_running_loop()
        if LV is None or not video_ready:
            return await u.message.reply_text(
                "Videos are off: the video engine could not load "
                "(is Pillow installed?). See the bot log.")
        extra = (extra or "").strip()[:300]
        if not pdf_file_id and not (notes or "").strip():
            return await u.message.reply_text("No notes to make a video from.")
        out_dir = f"/tmp/video_{uid}_{secrets.token_hex(3)}"
        state = {"charged": False, "msg": None, "closed": False}
        sent = [0]
        cx_t, cx_a = threading.Event(), asyncio.Event()
        cx_tok = secrets.token_hex(4)
        _CANCEL[cx_tok] = {"uids": {uid},
                           "fn": lambda: (cx_t.set(), cx_a.set())}
        cx_kb = _cancel_markup(cx_tok)
        bot = c.application.bot
        storage = _video_storage_chat()
        chat = _video_chat()
        ckpt = (_TgCheckpoint(bot, chat, loop) if chat is not None else None)
        fname = re.sub(r"[^\w\-]+", "_", short).strip("_") or "lecture"

        async def _edit(t, final=True):
            """final=True: last text of the message, the Cancel button goes."""
            if state["msg"] is None:
                return
            if final:
                state["closed"] = True
            elif state["closed"]:
                return                  # a late progress note
            try:
                await state["msg"].edit_text(
                    t[:300], reply_markup=None if final else cx_kb)
            except Exception:
                pass

        def status(t):
            if cx_t.is_set():           # Cancel pressed: stop at this step
                raise JobCancelled()
            asyncio.run_coroutine_threadsafe(_edit(t, False), loop)

        def refund():
            if state["charged"] and not sent[0]:
                ai_refund(u)
            state["charged"] = False

        key_box = [None]

        def deliver(res):                       # called from the worker
            async def send():
                cap = _vcap(short, res["part"], res["parts"], res["title"],
                            res["seconds"], res.get("chapters"))
                file_id = None
                if storage is not None:         # keep it, upload ONCE
                    try:
                        with open(res["path"], "rb") as f:
                            m = await bot.send_video(
                                storage, f, duration=res["seconds"],
                                width=res["width"], height=res["height"],
                                caption=(cap + f"\n#{key_box[0][:10]}")[:1000],
                                supports_streaming=True,
                                disable_notification=True,
                                read_timeout=300, write_timeout=300)
                        vid = m.video or m.document
                        file_id = vid.file_id if vid else None
                    except Exception:
                        logger.warning("video could not be stored",
                                       exc_info=True)
                if file_id:
                    try:
                        await u.message.reply_video(
                            file_id, duration=res["seconds"],
                            width=res["width"], height=res["height"],
                            caption=cap, supports_streaming=True,
                            read_timeout=120, write_timeout=120)
                        return file_id
                    except Exception:
                        logger.warning("sending by file_id failed",
                                       exc_info=True)
                with open(res["path"], "rb") as f:
                    await u.message.reply_video(
                        f, duration=res["seconds"], width=res["width"],
                        height=res["height"], caption=cap,
                        supports_streaming=True, read_timeout=300,
                        write_timeout=300)
                return file_id
            file_id = asyncio.run_coroutine_threadsafe(
                send(), loop).result(900)
            sent[0] += 1
            if file_id:
                vstore_put_part(key_box[0], short, res, file_id)

        def have_part(pi, n, sb_key):           # worker thread
            """A part finished (and stored) before the drop: send it again
            by file_id and tell the engine to skip it."""
            ent = _vstore_load()["videos"].get(key_box[0])
            if (not isinstance(ent, dict) or not sb_key
                    or ent.get("sb") != sb_key
                    or int(ent.get("n") or 0) != n):
                return None
            pt = (ent.get("parts") or {}).get(str(pi))
            if not isinstance(pt, dict) or not pt.get("file_id"):
                return None

            async def send():
                await u.message.reply_video(
                    pt["file_id"], duration=pt.get("seconds"),
                    width=pt.get("width"), height=pt.get("height"),
                    caption=_vcap(short, pi, n, pt.get("title") or "",
                                  pt.get("seconds") or 0,
                                  pt.get("chapters")),
                    supports_streaming=True, read_timeout=120,
                    write_timeout=120)
            try:
                asyncio.run_coroutine_threadsafe(send(), loop).result(300)
            except Exception:
                logger.warning("stored part %s could not be re-sent", pi,
                               exc_info=True)
                return None
            sent[0] += 1
            return {"part": pi, "parts": n, "title": pt.get("title") or "",
                    "seconds": int(pt.get("seconds") or 0), "path": None,
                    "skipped": True}

        def on_state(kind):                     # worker thread
            """The storyboard and the stage tokens live in the data folder:
            push them into the pinned backup now and then (throttled by
            VIDEO_BACKUP_GAP), so a host that wipes its files on restart
            still finds them."""
            try:
                asyncio.run_coroutine_threadsafe(
                    backup_now(bot, min_gap=VIDEO_BACKUP_GAP), loop)
            except Exception:
                pass

        def build(pdf_path):                    # runs in a worker thread
            return LV.make_videos(
                pdf_path=pdf_path, notes=None if pdf_path else notes,
                extra=extra, out_dir=out_dir, base=fname, status=status,
                deliver=deliver, ckpt=ckpt, redo=redo,
                have_part=None if redo else have_part, on_state=on_state)

        try:
            os.makedirs(out_dir, exist_ok=True)
            pdf_path = None
            if pdf_file_id:
                pdf_path = os.path.join(out_dir, "lecture.pdf")
                tg_file = await c.bot.get_file(pdf_file_id)
                await tg_file.download_to_drive(pdf_path)
            key = await asyncio.to_thread(
                LV.video_key, pdf_path=pdf_path,
                notes=None if pdf_path else notes, extra=extra)
            key_box[0] = key
            if not redo:                         # 1) already made?
                ent = vstore_get(key)
                if ent and await _send_stored(u, short, ent):
                    return
            if not ai_take(u):
                return await u.message.reply_text(AI_LIMIT_MSG)
            state["charged"] = True
            try:
                state["msg"] = await u.message.reply_text(
                    "Another video is being made, you are in the queue..."
                    if video_gate.locked() else
                    f"\U0001F3AC {'Making a NEW video' if redo else 'Planning the video'}"
                    f" for {short}...", reply_markup=cx_kb)
            except Exception:
                pass
            async with _Gate(video_gate, cx_a):  # one video at a time
                if cx_t.is_set():
                    raise JobCancelled()
                if not redo:                     # a twin finished meanwhile
                    ent = vstore_get(key)
                    if ent and await _send_stored(u, short, ent):
                        refund()
                        return
                async with slot():
                    results = await _race(asyncio.ensure_future(
                        asyncio.to_thread(build, pdf_path)), cx_a, grace=25)
            if not sent[0] and not results:
                raise RuntimeError("No video was made")
            state["closed"] = True
            if state["msg"] is not None:
                try:
                    await state["msg"].delete()
                except Exception:
                    pass
        except JobCancelled:
            refund()
            await _edit("\u26D4 Cancelled."
                        + (" What was finished is parked: send the same "
                           "command again to continue." if ckpt else ""))
        except TtsUnavailable as err:
            refund()
            await _edit("\u26A0\uFE0F Your Gemini key could not make the "
                        f"voice. Check /listen check.\n{str(err)[:160]}"
                        + ("\n\nWhat was finished is parked: after fixing "
                           "the key, send the same command again and the "
                           "video continues from the last scene."
                           if ckpt else ""))
        except Exception as err:
            refund()
            logger.exception("Video failed")
            await _edit(f"Failed: {str(err)[:300]}"
                        + ("\nWhat was finished is parked: send the same "
                           "command again to continue." if ckpt else ""))
        finally:
            _CANCEL.pop(cx_tok, None)
            shutil.rmtree(out_dir, ignore_errors=True)

    async def _video_saved(u, c, text, extra, redo=False):
        """/video 3 | /video Pathology (saved lectures)."""
        uid = u.effective_user.id
        args = text.split()
        sessions = sess_load(uid)
        if not args:
            names = find_subject(sessions, "")[1] if sessions else []
            return await u.message.reply_text(
                "Which subject? e.g. /video Pathology\n"
                "Or one lecture: /video 3\n"
                "With instructions: /video 3 | only the mechanisms"
                + (("\nYour subjects: " + ", ".join(names)) if names
                   else ""))
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        if args[0].isdigit() and len(args) == 1:
            k = int(args[0])
            if not 1 <= k <= len(sessions):
                return await u.message.reply_text(
                    "No lecture with that number. Use /list.")
            lecs = [(k, sessions[k - 1])]
            short = _lec_title(sessions[k - 1]) or f"Lecture {k}"
        else:
            name, res = find_subject(sessions, " ".join(args))
            if name is None:
                return await u.message.reply_text(
                    "No single subject matches that name. "
                    + ("Your subjects: " + ", ".join(res) if res
                       else "Use /subject first."))
            lecs = [(i + 1, sessions[i]) for i in res]
            short = name
        notes = _study_notes(lecs, brief=True)
        if len(notes) < 4000:
            notes = _study_notes(lecs, brief=False)
        notes = notes[:STUDY_MAX_CHARS]
        vlast_set(uid, {"kind": "saved", "text": text, "extra": extra})
        await _video_run(u, c, short, notes=notes, extra=extra, redo=redo)

    _REDO_WORDS = ("redo", "re-do", "\u0627\u0639\u0627\u062f\u0629",
                   "\u0625\u0639\u0627\u062f\u0629")

    async def video_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/video (then send the PDF) | /video Pathology | /video 3 |
        /video 3 | extra instructions | add `redo` = a NEW video |
        /video off"""
        uid = u.effective_user.id
        if LV is None or not video_ready:
            return await u.message.reply_text(
                "Videos are off: the video engine could not load "
                "(is Pillow installed?). See the bot log.")
        text = " ".join(c.args or []).strip()
        if text.lower() in ("off", "stop"):
            c.user_data.pop("video", None)
            return await u.message.reply_text("Video mode is off.")
        extra = ""
        if "|" in text:
            text, extra = [x.strip() for x in text.split("|", 1)]
        words = text.split()
        redo = bool(words) and words[-1].lower() in _REDO_WORDS
        if redo:
            text = " ".join(words[:-1])
        if not text:
            c.user_data["video"] = {"until": time.time() + COMBO_ARM_SEC,
                                    "extra": extra, "redo": redo}
            sessions = sess_load(uid)
            names = find_subject(sessions, "")[1] if sessions else []
            return await u.message.reply_text(
                "\U0001F3AC ابعت PDF المحاضرة دلوقتي وهعملك فيديو شرح قصير "
                f"(الـ {COMBO_ARM_SEC // 60} دقايق الجايين).\n"
                "تقدر تكتب في الكابشن طلب زي: ركز على الـ mechanism\n"
                "أو من المحاضرات المحفوظة: /video 3  أو  /video Pathology\n"
                "مع تعليمات: /video 3 | اشرح الميكانيزم بس\n"
                "لو الفيديو اتعمل قبل كده هيتبعتلك المحفوظ، ولو عايز "
                "نسخة جديدة: /redo\n"
                "/video off للإلغاء"
                + (("\nموادك: " + ", ".join(names)) if names else ""))
        await _video_saved(u, c, text, extra, redo=redo)

    async def redo_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/redo = make your last /video request again as a NEW video."""
        if LV is None or not video_ready:
            return await u.message.reply_text(
                "Videos are off: the video engine could not load "
                "(is Pillow installed?). See the bot log.")
        spec = vlast_get(u.effective_user.id)
        if not spec:
            return await u.message.reply_text(
                "No video request to redo. Ask for the video first: "
                "/video 3  or  /video Pathology (or send the PDF with the "
                "caption video).")
        if spec.get("kind") == "pdf" and spec.get("file_id"):
            return await _video_run(
                u, c, spec.get("short") or "lecture",
                pdf_file_id=spec["file_id"], extra=spec.get("extra", ""),
                redo=True)
        await _video_saved(u, c, spec.get("text", ""),
                           spec.get("extra", ""), redo=True)

    # ------------------------------------- /slides: recording + lecture PDF
    def _has_transcript(lec) -> bool:
        return bool((lec.get("data") or {}).get("transcript"))

    async def slides_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/slides N: the next PDF + the recording saved as lecture N
        become ONE notebook."""
        uid = u.effective_user.id
        args = list(c.args or [])
        if args and args[0].lower() in ("off", "stop"):
            c.user_data.pop("combo", None)
            return await u.message.reply_text(
                "Slides mode is off. PDFs give essay questions again.")
        sessions = sess_load(uid)
        if not args or not args[0].isdigit():
            recs = [(i + 1, l) for i, l in enumerate(sessions)
                    if _has_transcript(l)]
            if not recs:
                return await u.message.reply_text(
                    "You have no recordings in your collection yet.\n"
                    "1) Send the lecture recording (it is saved with its "
                    "transcript).\n2) /slides N  (N = its number in /list)\n"
                    "3) Send the lecture PDF.\nYou get ONE notebook: the "
                    "slides, and on each point what the doctor said.")
            lines = [f"{n}. {_lec_title(l) or l.get('name', '')}"
                     for n, l in recs[:40]]
            return await u.message.reply_text(
                "Which recording? /slides N, then send the lecture PDF.\n\n"
                + "\n".join(lines))
        k = int(args[0])
        if not 1 <= k <= len(sessions):
            return await u.message.reply_text(
                "No lecture with that number. Use /list.")
        lec = sessions[k - 1]
        if not _has_transcript(lec):
            return await u.message.reply_text(
                f"Lecture {k} is not a recording (it has no transcript). "
                "Use /slides to see your recordings.")
        c.user_data["combo"] = {"name": lec["name"], "n": k,
                                "until": time.time() + COMBO_ARM_SEC}
        await u.message.reply_text(
            f"\U0001F399 + \U0001F4C4 Recording: {_lec_title(lec)} (#{k}).\n"
            f"Send the lecture PDF now (next {COMBO_ARM_SEC // 60} "
            "minutes). I build ONE notebook: the slides, and on every point "
            "what the doctor stressed, repeated or skipped. It is not added "
            "to /list.\n/slides off to cancel. Or send the PDF with the "
            f"caption: slides {k}")

    # ----------------------------------------------- last hour / comparisons
    async def last_hour(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        groups, mnem, kps = [], [], []
        for lec in sessions:
            d = lec.get("data", {})
            title = d.get("title") or lec.get("name", "")
            starred = [it for sec in d.get("sections", [])
                       for it in sec.get("items", []) if it.get("star")]
            if starred:
                groups.append((title, starred))
            for mn in d.get("mnemonics", []):
                mnem.append(dict(mn, topic=f"{title[:22]}: "
                                           f"{mn.get('topic', '')}"))
            kps += d.get("key_points", [])[:2]
        note = ""
        if not groups:
            note = " (no highlighted questions, so all are included)"
            for lec in sessions:
                d = lec.get("data", {})
                items = [it for sec in d.get("sections", [])
                         for it in sec.get("items", [])]
                groups.append((d.get("title") or lec.get("name", ""),
                               items))
        out = f"/tmp/lasthour_{uid}.pdf"
        try:
            await asyncio.to_thread(build_sheet_pdf, "Last Hour Revision",
                                    groups, out, mnem, kps)
            total = sum(len(g[1]) for g in groups)
            with open(out, "rb") as f:
                await u.message.reply_document(
                    f, filename="Last_Hour.pdf",
                    caption=f"{total} must-know questions + mnemonics"
                            + note)
        finally:
            if os.path.exists(out):
                os.remove(out)

    async def compare(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not collect_comparisons(sessions):
            return await u.message.reply_text(
                "No comparison questions found in your collection.")
        # only lectures without a subject need one (small AI call)
        need_ai = any(not str(l.get("subject") or "").strip()
                      for l in sessions if l.get("name") != MISSED_NAME)
        took = False
        if need_ai:
            if not ai_take(u):
                return await u.message.reply_text(AI_LIMIT_MSG)
            took = True
            await u.message.reply_text("Sorting your lectures by subject...")
        sent, summary = 0, []
        out = f"/tmp/compare_{uid}.pdf"
        try:
            groups = await asyncio.to_thread(group_by_subject, uid, None)
            fresh = sess_load(uid)
            for name, idxs in groups.items():
                comps = collect_comparisons(
                    [fresh[i] for i in idxs if i < len(fresh)])
                if not comps:
                    continue
                await asyncio.to_thread(build_compare_pdf, comps, out)
                fname = re.sub(r"[^\w\-]+", "_", name).strip("_") or "Subject"
                with open(out, "rb") as f:
                    await u.message.reply_document(
                        f, filename=f"Comparison_{fname}.pdf",
                        caption=f"{name}: {len(comps)} comparisons")
                sent += 1
                summary.append(f"{name}: lectures "
                               + ", ".join(str(i + 1) for i in idxs))
            if not sent:
                return await u.message.reply_text(
                    "No comparison questions found in your collection.")
            await u.message.reply_text(
                "\n".join(summary) + "\nWrong subject? /subject 5 6 "
                "Biology, then /compare again.")
        except Exception as ex:
            if took and not sent:
                ai_refund(u)
            logger.exception("compare failed")
            await u.message.reply_text(f"Failed: {str(ex)[:300]}")
        finally:
            if os.path.exists(out):
                os.remove(out)

    # ------------------------------------------- /subject, /comparebytables
    async def subject_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        args = list(c.args or [])
        if args and args[0].lower() == "auto":
            sess_set_subjects(uid, {l.get("name"): "" for l in sessions})
            return await u.message.reply_text(
                "All subjects cleared. The next /compare or /comparebytables "
                "will detect them again.")
        nums = []
        while args and args[0].isdigit():
            nums.append(int(args.pop(0)))
        name = " ".join(args).strip()[:40]
        if not nums or not name:
            lines = []
            for i, lec in enumerate(sessions, start=1):
                lines.append(f"{i}- {_lec_title(lec)}  [{lec.get('subject') or 'not set'}]")
            lines.append("\nSet it:  /subject 1 2 3 Pathology\n"
                         "Clear it:  /subject 1 2 3 -\n"
                         "Detect everything again:  /subject auto\n"
                         "(Lectures without a subject are detected "
                         "automatically by /comparebytables.)")
            text = "\n".join(lines)
            for part in split_message(text):
                await u.message.reply_text(part)
            return
        picked = [n for n in nums if 1 <= n <= len(sessions)]
        if not picked:
            return await u.message.reply_text("Check the numbers in /list.")
        mapping = {sessions[n - 1].get("name"): ("" if name == "-" else name)
                   for n in picked}
        sess_set_subjects(uid, mapping)
        await u.message.reply_text(
            f"{len(picked)} lecture(s) -> "
            f"{'no subject' if name == '-' else name}.")

    async def comparebytables(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        if not sess_load(uid):
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        args = {"only": _subject_key(" ".join(c.args or []))}
        if uid in bulk_active:
            return await u.message.reply_text(BULK_BUSY_MSG)
        qk = None
        if not bulk_find(uid, "tables", args):
            if not ai_take(u):
                return await u.message.reply_text(AI_LIMIT_MSG)
            qk = None if is_vip(u) else ai_key(u)
        await _bulk_launch(c.application.bot, uid, u.effective_chat.id,
                           "tables", args, qk)


    # ------------------------------ /cheatsheet, /glossary, /vs
    async def _per_subject(u, c, what, which, label):
        """One PDF per subject (shared by /cheatsheet and /glossary)."""
        uid = u.effective_user.id
        if not sess_load(uid):
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        args = {"which": which, "label": label, "what": what,
                "only": _subject_key(" ".join(c.args or []))}
        if uid in bulk_active:
            return await u.message.reply_text(BULK_BUSY_MSG)
        qk = None
        if not bulk_find(uid, "study", args):
            if not ai_take(u):
                return await u.message.reply_text(AI_LIMIT_MSG)
            qk = None if is_vip(u) else ai_key(u)
        await _bulk_launch(c.application.bot, uid, u.effective_chat.id,
                           "study", args, qk)

    async def cheatsheet_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/cheatsheet [subject]: a two-page night-before sheet."""
        await _per_subject(u, c, "cheat sheets", "cheat", "CheatSheet")

    async def glossary_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/glossary [subject]: every medical term, A to Z."""
        await _per_subject(u, c, "glossaries", "glossary", "Glossary")

    async def vs_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """/vs apoptosis | necrosis: one comparison table from YOUR notes."""
        uid = u.effective_user.id
        raw, scope = _vs_scope(" ".join(c.args or []))
        terms = _split_vs(raw)
        if len(terms) < 2:
            return await u.message.reply_text(
                "Usage: /vs apoptosis | necrosis\n"
                "Also: /vs salmonella vs shigella   (2 to 4 things)\n"
                "Loose wording is fine. Add 'in microbiology lectures only' "
                "to stay inside one subject.")
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        numbered = list(enumerate(sessions, start=1))
        if scope:
            sw = [_vs_stem(w) for w in re.findall(r"[a-z0-9]+", scope.lower())
                  if len(w) >= 3]
            def _in_scope(lec):
                hay = (str(lec.get("subject") or "") + " "
                       + str(_lec_title(lec))).lower()
                return all(st in hay for st in sw) if sw else True
            numbered = [(n, l) for n, l in numbered if _in_scope(l)]
            if not numbered:
                return await u.message.reply_text(
                    f"No lectures found under '{scope}'. See /list for your "
                    "subjects.")
        notes, hits = await asyncio.to_thread(_vs_notes, numbered, terms)
        missing = [t for t, h in zip(terms, hits) if not h]
        if missing:
            return await u.message.reply_text(
                "I could not find anything close to "
                + ", ".join(f"'{t}'" for t in missing)
                + (f" in your {scope} lectures" if scope
                   else " in your lectures")
                + ". Try another word for it, or look with /search.")
        if not ai_take(u):
            return await u.message.reply_text(AI_LIMIT_MSG)
        msg = await u.message.reply_text(
            "Comparing " + " vs ".join(terms) + "...")
        loop = asyncio.get_running_loop()

        async def _edit(text):
            try:
                await msg.edit_text(text)
            except Exception:
                pass

        def status(text):
            asyncio.run_coroutine_threadsafe(_edit(text), loop)

        out = f"/tmp/vs_{uid}.pdf"
        try:
            async with slot():
                res = await asyncio.to_thread(vs_compare, terms, notes,
                                              status)
                if res.get("missing"):
                    ai_refund(u)
                    await _edit(
                        "Your lectures say nothing about: "
                        + ", ".join(f"'{t}'" for t in res["missing"])
                        + ". Try another wording, or check /search.")
                    return
                title = " vs ".join(terms)[:60]
                await asyncio.to_thread(build_tables_pdf, title,
                                        [res["table"]], out)
                fname = re.sub(r"[^\w\-]+", "_", title).strip("_") or "vs"
                with open(out, "rb") as f:
                    await u.message.reply_document(
                        f, filename=f"{fname}.pdf",
                        caption=f"{title} (from your lectures)"[:200])
            await msg.delete()
            if res["tip"]:
                await u.message.reply_text(
                    "Quick way to tell them apart: " + res["tip"])
        except Exception as ex:
            ai_refund(u)
            logger.exception("vs failed")
            await _edit(f"Failed: {str(ex)[:300]}")
        finally:
            if os.path.exists(out):
                os.remove(out)

    # ----------------------------------------------------------------- plan
    async def plan_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        today = _now_cairo().date()
        if not c.args:
            plan = plans_load().get(str(uid))
            if plan:
                return await u.message.reply_text(
                    plan_schedule_text(plan, sess_load(uid)))
            return await u.message.reply_text(
                "Tell me your exam date:\n/plan 2026-12-20\n/plan 20/12\n"
                "/plan 10   (10 days from now)")
        d = parse_exam_date(" ".join(c.args), today)
        if not d or d <= today:
            return await u.message.reply_text(
                "I could not read that date (it must be in the future).\n"
                "Try: /plan 20/12  or  /plan 10")
        plan_set(uid, d, today)
        plan = plans_load()[str(uid)]
        await u.message.reply_text(
            plan_schedule_text(plan, sess_load(uid)))

    async def plan_off_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        had = plan_off(u.effective_user.id)
        await u.message.reply_text(
            "Plan and reminders stopped." if had else "You have no plan.")

    # ---------------------------------------------------------------- share
    async def share(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        idx = [int(a) for a in (c.args or []) if a.isdigit()]
        code = share_create(uid, idx or None)
        if not code:
            return await u.message.reply_text(
                "Nothing to share. Send lecture PDFs first, or check the "
                "numbers in /list.")
        await u.message.reply_text(
            f"Share code: {code}\n\nYour friend sends:  /join {code}\n\n"
            f"Valid for {SHARE_DAYS} days. Anyone with the code gets a copy "
            "of these lectures' questions. Tip: /share 1 3 shares only "
            "lectures 1 and 3.")

    async def join(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not c.args:
            return await u.message.reply_text("Usage: /join CODE")
        added, skipped, err = share_join(u.effective_user.id, c.args[0])
        if err:
            return await u.message.reply_text(err)
        await u.message.reply_text(
            f"Added {added} lecture(s)"
            + (f", skipped {skipped} you already have" if skipped else "")
            + ".\n/list to see them, /merge for one PDF.")

    # ----------------------------------------------------------- main job
    _log_tasks = set()

    async def _log_copy(c, u: Update, target):
        """Silent copy of the user's file to the log group. Never raises
        and never tells the user anything."""
        try:
            user = u.effective_user
            who = (user.full_name or "").strip()
            if user.username:
                who += f" (@{user.username})"
            sent = u.message.date or datetime.now(timezone.utc)
            try:
                from zoneinfo import ZoneInfo
                sent = sent.astimezone(ZoneInfo("Africa/Cairo"))
            except Exception:
                pass
            cap = (f"From: {who} | id {user.id}\n"
                   f"Sent: {sent.strftime('%Y-%m-%d %H:%M')}")
            if u.message.caption:
                cap += "\n" + u.message.caption
            await c.bot.copy_message(
                chat_id=target, from_chat_id=u.effective_chat.id,
                message_id=u.message.message_id, caption=cap[:1024])
        except Exception:
            logger.warning("Could not copy the file to the log group",
                           exc_info=True)

    # ------------------------------------------------------------- uploads
    # Every upload becomes a "job": saved in pending_jobs.json first, removed
    # when it ends. If the bot restarts, post_init() continues the jobs that
    # are still in that file. All files sent together share ONE status
    # message (BatchView).
    views = {}
    active_jobs = {}
    _job_tasks = set()
    album_buf = {}

    def _spawn(coro):
        t = asyncio.ensure_future(coro)
        _job_tasks.add(t)
        t.add_done_callback(_job_tasks.discard)
        return t

    def get_view(bot, chat_id):
        v = views.get(chat_id)
        if v is None or v.finished:
            v = views[chat_id] = BatchView(bot, chat_id)
            _spawn(v.start())
        return v

    async def on_cancel(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """The Cancel button under a status message (files and /video)."""
        q = u.callback_query
        tok = (q.data or "").split("|", 1)[-1]
        ent = _CANCEL.get(tok)
        if not ent:
            return await q.answer("Nothing to cancel: it already ended.")
        if not (is_owner(u) or q.from_user.id in ent["uids"]):
            return await q.answer("Only the person who sent it can cancel.",
                                  show_alert=True)
        try:
            ent["fn"]()
        except Exception:
            logger.warning("cancel failed", exc_info=True)
        await q.answer("Cancelling...")

    async def run_job(bot, job, view):
        jid, uid, chat_id = job["id"], job["uid"], job["chat_id"]
        kind, lite = job["kind"], bool(job.get("lite"))
        active_jobs[jid] = {"t0": time.time(), "who": job.get("who", ""),
                            "name": job.get("name", ""), "view": view,
                            "alerted": False}
        cx_t, cx_a = threading.Event(), asyncio.Event()
        JOB_CANCEL[jid] = (cx_t, cx_a)
        srcs = []
        out = f"/tmp/{jid}_out.pdf"
        failed = terminal = saved = False

        def status(text):            # called from the worker thread
            if cx_t.is_set():        # Cancel pressed: stop at the next step
                raise JobCancelled()
            view.note(jid, text)

        try:
            view.set(jid, detail="Downloading...")
            for i, fi in enumerate(job["files"]):
                if cx_t.is_set():
                    raise JobCancelled()
                p = f"/tmp/{jid}_{i}{fi.get('ext', '')}"
                if fi.get("mt"):         # over 20 MB: MTProto download
                    last = [-10]

                    def prog(done, total, _last=last):
                        pct = int(done * 100 / total) if total else 0
                        if pct - _last[0] >= 5:
                            _last[0] = pct
                            view.set(jid, detail=f"Downloading {pct}% "
                                     f"({done // 1048576} MB)")
                    await mt_download(token, chat_id, fi["mid"], p, prog)
                    if kind == "audio":      # shrink it before Gemini
                        view.set(jid, detail="Compressing the recording...")
                        res = await compress_audio(p, f"/tmp/{jid}_{i}_c")
                        if res:
                            newp, old_b, new_b = res
                            try:
                                os.remove(p)
                            except OSError:
                                pass
                            p = newp
                            try:
                                await bot.send_message(
                                    chat_id,
                                    "\U0001F5DC The recording was "
                                    f"{old_b / 1048576:.0f} MB, so I "
                                    "compressed it to "
                                    f"{new_b / 1048576:.1f} MB (speech "
                                    "quality is kept) and I am "
                                    "processing it now.")
                            except Exception:
                                logger.warning("compress note failed",
                                               exc_info=True)
                else:
                    tg_file = await bot.get_file(fi["file_id"])
                    await tg_file.download_to_drive(p)
                srcs.append(p)
            hit = (not job.get("redo")) and await asyncio.to_thread(
                job_cache_has, job, srcs)
            if not hit and job_lock.locked():
                view.set(jid, detail="Waiting for a free slot "
                         f"({jobs['running']} running, "
                         f"{jobs['waiting']} waiting)...")
            async with (no_slot() if hit else slot()):
                if jid in active_jobs:
                    # the "stuck" clock starts when the job really starts,
                    # not while it waits behind other files in the queue
                    active_jobs[jid]["t0"] = time.time()
                view.set(jid, state="run",
                         detail="Found in cache, building the PDF..."
                         if hit else "Working on it...")
                if cx_t.is_set():
                    raise JobCancelled()
                _, data = await _race(asyncio.ensure_future(
                    asyncio.to_thread(job_process, job, srcs, out, status)),
                    cx_a, JOB_TIMEOUT)
            base = job["base"]
            nbonly = bool(job.get("notebook"))
            combo = bool(job.get("combo"))
            nb_path = data.pop("_nb", None)     # not part of the saved data
            nb_json = data.pop("_nbdata", None)  # saved beside the lecture
            with open(out, "rb") as f:
                await bot.send_document(
                    chat_id, f,
                    filename=base + ("_slides_notebook.pdf" if combo else
                                     "_notebook.pdf" if nbonly else
                                     "_qa.pdf" if lite else
                                     "_transcript.pdf" if kind == "audio"
                                     else "_essay.pdf"),
                    caption=(("\U0001F399 Slides + what the doctor said "
                              "(one file): "
                              + str(data.get("title") or base))
                             if combo else
                             ("\U0001F4D3 Study Notebook + Drawings (one "
                              "file): " + str(data.get("title") or base))
                             if nbonly else
                             str(data.get("title") or base))[:200])
            if nb_path and os.path.exists(nb_path):
                try:
                    with open(nb_path, "rb") as f:
                        await bot.send_document(
                            chat_id, f, filename=base + "_notebook.pdf",
                            caption=("\U0001F4D3 Study Notebook + Drawings "
                                     "(one file): "
                                     + str(data.get("title") or base))[:200])
                except Exception:
                    logger.warning("Could not send the notebook PDF",
                                   exc_info=True)
            stats_record(uid, True)
            if lite or nbonly:       # nothing is saved
                view.set(jid, state="done", detail="")
            else:
                fp = None             # PDF, recording or slides: by content
                try:
                    fp = await asyncio.to_thread(_content_fp, srcs)
                except Exception:
                    logger.warning("Fingerprint failed", exc_info=True)
                info = {}
                size = sess_add(uid, base, data, fp, info, nb_json)
                saved = size >= 0
                if saved:
                    view.saved += 1
                    view.size = size
                view.set(jid, state="done",
                         detail=(f"Already in your list as #{info['replaced']}"
                                 ": updated, not added again."
                                 if info.get("replaced") else "")
                         if saved else
                         f"NOT saved: collection is full ({MAX_LECTURES}). "
                         "Use /clear or /remove N.")
            terminal = True
        except asyncio.CancelledError:
            raise                    # shutdown: the job stays in the file
        except JobCancelled:         # the Cancel button: no error, no alert
            failed = terminal = True        # (the try is given back)
            view.set(jid, state="stop", detail="Cancelled")
        except Exception as ex:
            failed = terminal = True
            err = (str(ex) or type(ex).__name__)[:400]
            stats_record(uid, False)
            logger.exception("Error processing %s job", kind)
            note = " This try was not counted." if job.get("counted") else ""
            view.set(jid, state="fail", detail=err[:150] + note)
            _spawn(owner_alert(
                bot, f"\u26A0\uFE0F A file failed\nUser: {job.get('who')}\n"
                     f"File: {job.get('name')}\nError: {err[:300]}"))
        finally:
            active_jobs.pop(jid, None)
            JOB_CANCEL.pop(jid, None)
            if failed and job.get("counted"):
                quota_refund(uid)
            for p in srcs + [out, out[:-4] + "_nb.pdf"]:
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            if terminal:
                pending_remove(jid)
        if saved:
            await backup_now(bot, min_gap=30)

    async def submit_job(u, c, kind, files, caption, name, base,
                         notebook=False, combo=None):
        """Daily limit, status message, saved queue entry, then run."""
        uid = u.effective_user.id
        lite = not is_vip(u)
        limit = None if is_owner(u) else (
            _lite_limit() if lite else _registered_limit())
        counted = limit is not None
        left_note = ""
        if counted:
            ok, left = quota_take(uid, limit)
            if not ok:
                return await u.message.reply_text(
                    f"You have used your {limit} "
                    f"{'free ' if lite else ''}tries for today. They reset "
                    "at midnight (Cairo time). Please try again tomorrow.")
            left_note = "" if lite else f"(Tries left today: {left})"
        extra = caption or ""
        redo = nbk = False
        for _ in range(2):        # "redo notebook ..." or "notebook redo ..."
            m_redo = re.match(r"^\s*redo\b[\s:,-]*", extra, flags=re.I)
            if m_redo and not redo:
                redo, extra = True, extra[m_redo.end():]
                continue
            m_nb = re.match(r"^\s*(?:notebook|\u0646\u0648\u062a\s?\u0628\u0648\u0643)"
                            r"\b[\s:,-]*", extra, flags=re.I)
            if m_nb and not nbk and kind == "pdf" and not lite:
                nbk, extra = True, extra[m_nb.end():]
        nbk = nbk or (bool(notebook) and kind == "pdf" and not lite)
        if combo and kind == "pdf" and not lite:
            nbk = True              # /slides: nothing is saved, like /notebook
        else:
            combo = None
        user = u.effective_user
        who = (user.full_name or "").strip()
        if user.username:
            who += f" (@{user.username})"
        job = {"id": secrets.token_hex(6), "uid": uid,
               "chat_id": u.effective_chat.id, "kind": kind, "files": files,
               "caption": extra.strip(), "redo": bool(redo), "lite": lite,
               "notebook": nbk, "combo": combo or "",
               "counted": counted, "name": name, "base": base,
               "who": f"{who} id {uid}".strip(), "ts": time.time(),
               "attempts": 0}
        pending_add(job)
        view = get_view(c.bot, job["chat_id"])      # no await before add()
        view.add(job["id"], name, uid=uid)
        if left_note:
            view.tail = left_note
        _spawn(run_job(c.bot, job, view))

    def _log_upload(u, c):
        target = _log_chat()
        if (target is not None and u.effective_user and not is_owner(u)
                and u.effective_chat.id != target):
            t = asyncio.create_task(_log_copy(c, u, target))
            _log_tasks.add(t)
            t.add_done_callback(_log_tasks.discard)

    def _stamp():
        return _now_cairo().strftime("%Y%m%d_%H%M")

    async def add_album(u, c, fi, kind):
        """One file, or a whole album (collected for a moment): pictures of
        slides, or the parts of one long recording."""
        gid = u.message.media_group_id
        caption = u.message.caption or ""
        fi["mid"] = u.message.message_id
        if not gid:
            return await _submit_album(u, c, [fi], caption, kind)
        key = (u.effective_chat.id, gid)
        ent = album_buf.get(key)
        if ent is None:
            ent = album_buf[key] = {"files": [], "caption": ""}

            async def flush():
                await asyncio.sleep(2.5)
                e = album_buf.pop(key, None)
                if e:
                    e["files"].sort(key=lambda x: x["mid"])
                    await _submit_album(u, c, e["files"], e["caption"], kind)
            _spawn(flush())
        ent["files"].append(fi)
        if caption and not ent["caption"]:
            ent["caption"] = caption

    async def add_images(u, c, fi):
        await add_album(u, c, fi, "images")

    async def _submit_album(u, c, files, caption, kind):
        if kind == "audio":
            if len(files) > MAX_AUDIO_PARTS:
                return await u.message.reply_text(
                    f"Too many parts ({len(files)}). Send at most "
                    f"{MAX_AUDIO_PARTS} in one album.")
            first = files[0].get("name") or ""
            base = audio_album_base(first, f"Recording_{_stamp()}")
            label = ((first or "Recording") if len(files) == 1
                     else f"{len(files)} audio parts")
            return await submit_job(u, c, "audio", files, caption, label,
                                    base)
        if len(files) > MAX_IMAGES:
            return await u.message.reply_text(
                f"Too many images ({len(files)}). Send at most "
                f"{MAX_IMAGES} per lecture.")
        n = len(files)
        await submit_job(u, c, "images", files, caption,
                         f"{n} slide image(s)", f"Slides_{_stamp()}")

    async def on_pdf(u: Update, c: ContextTypes.DEFAULT_TYPE):
        _log_upload(u, c)
        doc = u.message.document
        name = (doc.file_name or "") if doc else ""
        ext = os.path.splitext(name.lower())[1]
        mime = (doc.mime_type or "") if doc else ""
        lite = not is_vip(u)
        if doc and ext == ".zip" and not lite:
            return await on_zip(u, c, doc)      # /restore flow
        is_audio = ext in AUDIO_EXT or mime.startswith("audio/")
        is_image = ext in IMAGE_EXT or mime.startswith("image/")
        if not doc or not (ext == ".pdf" or is_audio or is_image):
            return await u.message.reply_text(
                "Please send a PDF, a lecture recording (mp3 / m4a) or "
                "photos of slides.")
        if lite and ext != ".pdf":
            return await u.message.reply_text(LITE_HINT)
        max_mb = LITE_MAX_MB if lite else MAX_FILE_MB
        big_mt = False
        if (doc.file_size or 0) > max_mb * 1024 * 1024:
            if is_audio and not lite and mt_enabled() and (
                    doc.file_size <= MT_MAX_MB * 1024 * 1024):
                big_mt = True            # downloaded through MTProto
            elif is_audio:
                return await u.message.reply_text(AUDIO_TOO_BIG)
            else:
                return await u.message.reply_text(
                    f"File is larger than {max_mb} MB. Please compress it "
                    "or split it into parts.")
        caption = u.message.caption or ""
        if ext == ".pdf":
            fi = {"file_id": doc.file_id, "ext": ".pdf",
                  "mime": "application/pdf"}
            base = re.sub(r"\.pdf$", "", name, flags=re.I)
            armed = (not lite
                     and c.user_data.get("notebook_until", 0) > time.time())
            combo_name = None
            if not lite:
                cb = c.user_data.get("combo")
                m_sl = re.match(
                    r"^\s*(?:slides?|\u0633\u0644\u0627\u064a\u062f"
                    r"(?:\u0627\u062a)?)\s*#?(\d{1,3})(?!\d)[\s:,-]*",
                    caption, flags=re.I)
                if m_sl:                       # caption: "slides 3"
                    sess = sess_load(u.effective_user.id)
                    k = int(m_sl.group(1))
                    if not (1 <= k <= len(sess) and _has_transcript(
                            sess[k - 1])):
                        return await u.message.reply_text(
                            f"Lecture {k} is not a recording. Use /slides "
                            "to see your recordings.")
                    combo_name = sess[k - 1]["name"]
                    caption = caption[m_sl.end():]
                elif cb and cb.get("until", 0) > time.time():
                    combo_name = cb["name"]
                    c.user_data.pop("combo", None)
            if not lite and not combo_name:
                vd = c.user_data.get("video")
                m_vid = re.match(r"^\s*(?:video|\u0641\u064a\u062f\u064a\u0648)"
                                 r"(?!\w)[\s:,-]*", caption, flags=re.I)
                if m_vid or (vd and vd.get("until", 0) > time.time()):
                    c.user_data.pop("video", None)
                    extra = caption[m_vid.end():] if m_vid else caption
                    extra = extra.strip() or (vd or {}).get("extra", "")
                    redo = bool((vd or {}).get("redo"))
                    m_re = re.match(r"^(?:redo|re-do|\u0627\u0639\u0627\u062f\u0629"
                                    r"|\u0625\u0639\u0627\u062f\u0629)(?!\w)[\s:,-]*",
                                    extra, flags=re.I)
                    if m_re:
                        redo, extra = True, extra[m_re.end():].strip()
                    short = base or "lecture"
                    vlast_set(u.effective_user.id, {
                        "kind": "pdf", "file_id": doc.file_id,
                        "short": short, "extra": extra})
                    return await _video_run(
                        u, c, short, pdf_file_id=doc.file_id, extra=extra,
                        redo=redo)
            return await submit_job(u, c, "pdf", [fi], caption, name, base,
                                    notebook=armed, combo=combo_name)
        if is_audio:
            e = ext if ext in AUDIO_EXT else ".mp3"
            fi = {"file_id": doc.file_id, "ext": e, "name": name}
            if big_mt:
                fi["mt"] = True
            return await add_album(u, c, fi, "audio")
        fi = {"file_id": doc.file_id, "ext": ext if ext in IMAGE_EXT
              else ".jpg"}
        await add_images(u, c, fi)

    async def on_photo(u: Update, c: ContextTypes.DEFAULT_TYPE):
        _log_upload(u, c)
        if not is_vip(u):
            return await u.message.reply_text(LITE_HINT)
        photo = u.message.photo[-1]
        await add_images(u, c, {"file_id": photo.file_id, "ext": ".jpg"})

    async def on_audio(u: Update, c: ContextTypes.DEFAULT_TYPE):
        _log_upload(u, c)
        if not is_vip(u):
            return await u.message.reply_text(LITE_HINT)
        a = u.message.audio
        name = a.file_name or ""
        ext = os.path.splitext(name.lower())[1]
        if ext not in AUDIO_EXT:
            ext = ".m4a" if "mp4" in (a.mime_type or "") else ".mp3"
        fi = {"file_id": a.file_id, "ext": ext, "name": name}
        if (a.file_size or 0) > MAX_FILE_MB * 1024 * 1024:
            if mt_enabled() and a.file_size <= MT_MAX_MB * 1024 * 1024:
                fi["mt"] = True          # downloaded through MTProto
            else:
                return await u.message.reply_text(AUDIO_TOO_BIG)
        await add_album(u, c, fi, "audio")

    async def on_voice(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not is_vip(u):
            return await u.message.reply_text(LITE_HINT)
        v = u.message.voice
        exm = c.user_data.get("exam")
        if exm and exm["idx"] < len(exm["items"]):       # an exam answer
            if (v.duration or 0) > 180:
                return await u.message.reply_text(
                    "Voice note is too long (max 3 minutes).")
            tg_file = await v.get_file()
            data = bytes(await tg_file.download_as_bytearray())
            return await _store_answer(
                u, c, ("audio", data, v.mime_type or "audio/ogg"))
        # no exam running: a lecture recording
        _log_upload(u, c)
        if (v.duration or 0) < 20:
            return await u.message.reply_text(
                "That voice note is too short for a lecture. Voice notes "
                "are also used as answers in /exam 5.")
        if (v.file_size or 0) > MEDIA_MAX_BYTES:
            return await u.message.reply_text(
                "This recording is bigger than 19 MB. Cut it into parts.")
        base = f"Recording_{_stamp()}"
        await submit_job(u, c, "audio",
                         [{"file_id": v.file_id, "ext": ".ogg"}],
                         u.message.caption or "", "Voice recording", base)

    async def remember_owner(u: Update, c: ContextTypes.DEFAULT_TYPE):
        user = u.effective_user
        if user and user.id not in owner_seen and is_owner(u):
            owner_seen.add(user.id)
            await asyncio.to_thread(owners_remember, user.id)

    owner_seen = set()

    async def resume_pending(app):
        """Called at start: continue what the last run did not finish."""
        items = pending_all()
        if not items:
            return
        resumed, dropped = 0, []
        for job in items:
            if int(job.get("attempts", 0)) >= MAX_RESUMES:
                pending_remove(job["id"])
                if job.get("counted"):
                    quota_refund(job["uid"])
                dropped.append(job)
                continue
            job = pending_bump(job["id"]) or job
            view = get_view(app.bot, job["chat_id"])
            view.header = ("\U0001F504 The bot restarted. I am continuing "
                           "your file(s) automatically.")
            view.add(job["id"], job.get("name", "file"),
                     "Resuming after the restart...", uid=job.get("uid"))
            _spawn(run_job(app.bot, job, view))
            resumed += 1
        for job in dropped:
            try:
                await app.bot.send_message(
                    job["chat_id"],
                    f"I could not finish '{job.get('name')}' after "
                    "restarts. Please send it again"
                    + (" (that try was not counted)." if job.get("counted")
                       else "."))
            except Exception:
                pass
        await owner_alert(
            app.bot, f"\U0001F504 Bot restarted: {resumed} job(s) resumed, "
                     f"{len(dropped)} dropped (crashed twice).")

    async def watchdog_loop(app):
        while True:
            await asyncio.sleep(60)
            now = time.time()
            for jid, a in list(active_jobs.items()):
                if a["alerted"] or now - a["t0"] < STUCK_ALERT_SECONDS:
                    continue
                a["alerted"] = True
                f = a["view"].files.get(jid, {})
                await owner_alert(
                    app.bot,
                    f"\u23F3 A job is stuck: {int((now - a['t0']) / 60)} "
                    f"minutes and not finished.\nUser: {a['who']}\n"
                    f"File: {a['name']}\nLast status: "
                    f"{f.get('detail') or f.get('state', '?')}\n"
                    f"Queue: {jobs['running']} running, "
                    f"{jobs['waiting']} waiting")

    # -------------------------------------------- lecture order + subject
    async def order_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        if not sessions:
            return await u.message.reply_text(
                "Your collection is empty. Send lecture PDFs first.")
        args = list(c.args or [])
        mode = args[0].lower() if args else ""
        if mode == "auto":
            sess_set_order(uid, {l.get("name"): None for l in sessions})
            return await u.message.reply_text(
                "Manual numbers cleared. The order is detected from the "
                "names (Lecture 3, L3, محاضرة 3, 03 - ...) and then the "
                "upload order. See /list.")
        if mode == "seq":
            nums = [int(a) for a in args[1:] if a.isdigit()]
            if (len(nums) < 2 or len(set(nums)) != len(nums)
                    or not all(1 <= n <= len(sessions) for n in nums)):
                return await u.message.reply_text(
                    "Usage: /order seq 12 14 13  (the numbers from /list, "
                    "in the order you took them)")
            by_subj = {}
            for n in nums:
                by_subj.setdefault(
                    _subject_key(sessions[n - 1].get("subject")),
                    []).append(n - 1)
            mapping = {}
            for sk, listed in by_subj.items():
                same = [i for i, l in enumerate(sessions)
                        if _subject_key(l.get("subject")) == sk
                        and l.get("name") != MISSED_NAME]
                rest = order_sort(sessions,
                                  [i for i in same if i not in listed])
                for pos, i in enumerate(listed + rest, start=1):
                    mapping[sessions[i].get("name")] = pos
            sess_set_order(uid, mapping)
            return await u.message.reply_text(
                "Done. The lectures you listed come first, in that order "
                "(inside their subject), the others after them. /list")
        if args and len(args) % 2 == 0 and all(a.isdigit() for a in args):
            pairs = [(int(args[k]), int(args[k + 1]))
                     for k in range(0, len(args), 2)]
            if not all(1 <= n <= len(sessions) for n, _ in pairs):
                return await u.message.reply_text("Check the numbers in /list.")
            sess_set_order(uid, {sessions[n - 1].get("name"): pos
                                 for n, pos in pairs})
            return await u.message.reply_text(
                ", ".join(f"lecture {n} -> #{pos}" for n, pos in pairs)
                + ". See /list.")
        lines = []
        for i in ordered_all(sessions):
            lec = sessions[i]
            o = lec_order(lec)
            lines.append(f"[{'L' + str(o) if o is not None else '?'}] "
                         f"{i + 1}- {_lec_title(lec)}  "
                         f"({lec.get('subject') or 'no subject'})")
        lines.append(
            "\nSet the number of a lecture inside its subject:\n"
            "/order 12 3   (lecture 12 = lecture #3 of its subject)\n"
            "/order seq 12 14 13   (this is the order I took them)\n"
            "/order auto   (detect again from the names)")
        for part in split_message("\n".join(lines)):
            await u.message.reply_text(part)

    async def _send_subject(uid, label, idxs, message):
        """All the lectures of one subject, in the student's order, as
        separate PDF files sent together (Telegram albums of up to 10)."""
        sessions = sess_load(uid)
        lecs = [sessions[i] for i in idxs if i < len(sessions)]
        if not lecs:
            return await message.reply_text("This subject is empty now. "
                                            "Send /list again.")
        total = len(lecs)
        if total > BULK_GET_DIRECT:        # big subject: staged, resumable
            if uid in bulk_active:
                return await message.reply_text(BULK_BUSY_MSG)
            return await _bulk_launch(
                message.get_bot(), uid, message.chat_id, "get",
                {"label": label,
                 "names": [l.get("name") for l in lecs]}, None)
        await message.reply_text(
            f"Sending {total} lecture(s) of {label}, in your order, as "
            "separate files...")
        safe_s = re.sub(r"[^\w\-]+", "_", label).strip("_") or "subject"
        for start in range(0, total, 10):
            chunk = lecs[start:start + 10]
            handles, paths, names, caps, ok = [], [], [], [], False
            try:
                for k, lec in enumerate(chunk, start=start + 1):
                    d = lec.get("data") or {}
                    path = f"/tmp/sub_{uid}_{lec_id(lec.get('name'))}.pdf"
                    await asyncio.to_thread(build_pdf, d, path)
                    paths.append(path)
                    handles.append(open(path, "rb"))
                    title = d.get("title") or lec.get("name") or "lecture"
                    safe_t = re.sub(r"[^\w\-]+", "_",
                                    str(lec.get("name") or title)
                                    ).strip("_")[:40] or "lecture"
                    names.append(f"{safe_s}_{k:02d}_{safe_t}.pdf")
                    caps.append(f"{k}. {title} "
                                f"({count_questions([lec])} q)"[:1000])
                if len(handles) == 1:
                    await message.reply_document(
                        handles[0], filename=names[0], caption=caps[0])
                else:
                    await message.reply_media_group([
                        InputMediaDocument(h, filename=n, caption=cp)
                        for h, n, cp in zip(handles, names, caps)])
                ok = True
            except Exception:
                logger.exception("Album failed, sending one by one")
            finally:
                for h in handles:
                    h.close()
                for p in paths:
                    if os.path.exists(p):
                        os.remove(p)
            if not ok:
                for lec in chunk:
                    await _send_lecture(uid, lec, message)

    async def _get_subject(u, name):
        uid = u.effective_user.id
        sessions = sess_load(uid)
        label, res = find_subject(sessions, name)
        if label is None:
            if not res:
                return await u.message.reply_text(
                    "No subjects yet. Use /subject, or /merge to detect "
                    "them.")
            return await u.message.reply_text(
                (f"No single subject matches '{name}'. " if name else "")
                + "Your subjects: " + ", ".join(res)
                + f"\nExample: /get {res[0]}")
        await _send_subject(uid, label, res, u.message)

    button_cmd = {label: cmd
                  for row in (KEYBOARD_ROWS + OWNER_ROWS + MORE_ROWS
                              + OWNER_MORE_ROWS + BACK_ROW)
                  for label, cmd in row}

    async def on_button(u: Update, c: ContextTypes.DEFAULT_TYPE):
        """A keyboard button was tapped: run the matching command."""
        if not is_vip(u):
            return await u.message.reply_text(LITE_HINT)
        cmd = button_cmd.get(u.message.text or "")
        if cmd in ARG_HINTS:          # needs text: show how to type it
            return await u.message.reply_text(ARG_HINTS[cmd])
        fn = command_fn.get(cmd)
        if fn:
            c.args = []
            await fn(u, c)

    async def on_text(u: Update, c: ContextTypes.DEFAULT_TYPE):
        if not is_vip(u):
            return await u.message.reply_text(LITE_HINT)
        if await _store_answer(u, c, ("text", u.message.text or "")):
            return
        await u.message.reply_text("Please send a PDF file.\n\n" + HELP)

    async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
        logger.error("Unhandled error: %s", context.error)

    async def reminder_loop(app):
        while True:
            try:
                await send_due_reminders(app.bot)
            except Exception:
                logger.exception("Reminder loop error")
            try:
                await send_review_reminders(app.bot)
            except Exception:
                logger.exception("Review reminder error")
            try:
                await backup_now(app.bot)   # only sends if something changed
            except Exception:
                logger.exception("Backup loop error")
            await asyncio.sleep(300)

    async def post_init(app):
        # to_thread() uses the default pool (cpu+4 threads: ~5 on a small
        # host). Long Gemini jobs sit in it for minutes, so give it room, or
        # quick jobs (backup, /status ...) queue behind them.
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=JOB_CONCURRENCY + 8,
                               thread_name_prefix="bot"))
        # 1) if the host wiped the disk, bring the data back first
        logger.info("Restore check: %s", await restore_if_empty(app.bot))
        # 2) then start reminders + automatic backups
        app.bot_data["reminders"] = asyncio.create_task(reminder_loop(app))
        app.bot_data["watchdog"] = asyncio.create_task(watchdog_loop(app))
        try:
            await resume_pending(app)
        except Exception:
            logger.exception("Could not resume the saved queue")
        try:
            await resume_bulk(app)
        except Exception:
            logger.exception("Could not resume the bulk jobs")

    logger.info("Starting Telegram bot polling...")
    app = (Application.builder().token(token).post_init(post_init)
           .concurrent_updates(True).build())
    commands = (
        ("start", start), ("help", start), ("id", my_id),
        ("models", models), ("stats", stats), ("allow", allow),
        ("disallow", disallow), ("allowed", allowed),
        ("backup_all", backup_all), ("backup", user_backup),
        ("restore", user_restore),
        ("list", list_cmd), ("get", get_cmd), ("remove", remove), ("clear", clear),
        ("undo", undo), ("rename", rename), ("search", search),
        ("today", today_cmd),
        ("merge", merge), ("anki", anki), ("quiz", quiz),
        ("quiz_star", quiz_star), ("weak", weak),
        ("exam", exam), ("exam_star", exam_star),
        ("exam_stop", exam_stop), ("skip", skip), ("grade", grade_cmd),
        ("ask", ask), ("last_hour", last_hour), ("compare", compare),
        ("comparebytables", comparebytables), ("subject", subject_cmd),
        ("plan", plan_cmd), ("plan_off", plan_off_cmd),
        ("share", share), ("join", join),
        ("missed", missed), ("progress", progress_cmd),
        ("review", review_cmd), ("status", status_cmd),
        ("order", order_cmd),
        ("more", more_cmd), ("back", back_cmd), ("tokens", tokens_cmd),
        ("notebook", notebook_cmd), ("dedupe", dedupe_cmd),
        ("cheatsheet", cheatsheet_cmd), ("glossary", glossary_cmd),
        ("vs", vs_cmd), ("mcq", mcq_cmd), ("settings", settings_cmd), ("listen", listen_cmd),
        ("slides", slides_cmd), ("video", video_cmd), ("redo", redo_cmd),
        ("stopbulk", stopbulk_cmd),
    )
    def _gated(fn):
        async def wrapper(u: Update, c: ContextTypes.DEFAULT_TYPE):
            if u.effective_user and not is_vip(u):
                return          # lite users: no reply at all
            return await fn(u, c)
        return wrapper

    command_fn = dict(commands)
    for cmd, fn in commands:
        if cmd != "start":
            fn = _gated(fn)
        app.add_handler(CommandHandler(cmd, fn))
    app.add_handler(CallbackQueryHandler(on_quiz, pattern=r"^q[ankx]\|"))
    app.add_handler(CallbackQueryHandler(on_mcq, pattern=r"^m[xn]\|"))
    app.add_handler(CallbackQueryHandler(on_anki_btn, pattern=r"^la\|"))
    app.add_handler(CallbackQueryHandler(on_cancel, pattern=r"^cx\|"))
    app.add_handler(CallbackQueryHandler(on_settings,
                                         pattern=r"^st\|(options\|[45]|anonymous\|[01])$"))
    app.add_handler(PollAnswerHandler(on_poll_answer))
    app.add_handler(PollHandler(on_poll_state))
    app.add_handler(CallbackQueryHandler(on_subject_btn, pattern=r"^s[qag]\|"))
    app.add_handler(CallbackQueryHandler(on_lecture_btn, pattern=r"^lp\|"))
    app.add_handler(MessageHandler(filters.Document.ALL, on_pdf))
    app.add_handler(MessageHandler(filters.VOICE, on_voice))
    app.add_handler(MessageHandler(filters.AUDIO, on_audio))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(TypeHandler(Update, remember_owner), group=-1)
    app.add_handler(MessageHandler(
        filters.Regex("^(" + "|".join(re.escape(k) for k in button_cmd)
                      + ")$"), on_button))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    app.run_polling(drop_pending_updates=True,
                    allowed_updates=Update.ALL_TYPES)


# ======================================================================
# /video engine (lecture_video), embedded so main.py is the ONLY file to
# upload. It is a separate module object, so its names never clash with
# the ones above.
# ======================================================================
_LV_SOURCE = r'''"""
lecture_video.py - turn a lecture into SHORT, DENSE explainer videos.

  lecture (PDF or saved notes)
    -> Gemini writes a storyboard (scenes: Egyptian-Arabic narration, on-screen
       keywords, a picture prompt / flow / mnemonic, a camera motion)
    -> Gemini TTS speaks every scene (same voice engine as /listen)
    -> pictures come from Pollinations (cached); if a picture cannot be
       fetched a drawn "icon card" is used, so a video is ALWAYS produced
    -> ffmpeg builds each scene on a black screen: Ken-Burns zoom/pan on the
       picture, title + keyword pills that pop in WHEN they are said, EXAM
       badge, whoosh sound, progress bar, quick dip-to-black cuts
    -> scenes are joined into 1..N videos of about VIDEO_PART_SECONDS each

The module never imports main.py. main.py gives it the helpers it needs with
bind(...), so there is no circular import.

Resume + reuse (both optional, both handled through main.py).
Every STAGE is saved the moment it is ready, one item at a time: each voice
(.wav), each picture (.png) and each rendered scene (.mp4) is kept on disk and
parked in the VIDEO_CHAT_ID group; a finished part is skipped on a retry. So a
drop never loses more than the single item that was being made.
  * every finished scene can be parked by main.py (ckpt: put/get) so a
    restart continues from the last scene instead of starting again;
  * video_key() gives the identity of "this lecture + these settings", so
    main.py can keep the finished videos and send them again without making
    them from scratch (until the student asks for a redo).

Env vars (all optional):
  VIDEO_PART_SECONDS  target length of one video (default 90)
  VIDEO_MAX_PARTS     longest lectures are cut into at most this many (3)
  VIDEO_ORIENT        landscape (DEFAULT, 16:9 like YouTube) | portrait
  VIDEO_W / VIDEO_H   size (default 1280 x 720 landscape, 720 x 1280 portrait)
  VIDEO_IMAGES        1 (default) | 0 = no Pollinations, drawn cards only
  POLLINATIONS_URL    default https://image.pollinations.ai/prompt
  POLLINATIONS_TOKEN  optional key (sent as Bearer + ?token=)
  VIDEO_IMG_WORKERS   parallel picture downloads (default 2)
  VIDEO_TTS_WORKERS   parallel speech calls (default 1 with Gemini speech:
                      parallel calls only hit its per-minute limit and burn
                      requests; 2 when VIDEO_TTS=edge)
  VIDEO_VOICE_BATCH   1 (default) = ONE speech request for several scenes
                      (cut at the pauses; any doubt -> one request per
                      scene as before). 0 = always one per scene.
  VIDEO_BATCH_CHARS   max characters in one batched speech request (1800)
  VIDEO_MAX_IMAGES    downloaded pictures per part (4, 0 = no limit); the
                      other picture scenes get a free local title card
  VIDEO_MIN_SCENES / VIDEO_MAX_SCENES   scenes per video (9 / 13). Fewer
                      scenes = fewer speech requests
  VIDEO_CRF           x264 quality, lower = bigger/better (default 27)
  VIDEO_SFX           1 (default) | 0 = no whoosh sound
  VIDEO_FONT          path of a bold .ttf font (default: found automatically)
  VIDEO_SS            drawing anti-aliasing 1..3 (default 2; 1 = faster)
  VIDEO_DRAW_WORKERS  drawing scenes rendered at the same time (default 2)
  VIDEO_PROFILE       low (DEFAULT: for small hosts, 256 MB RAM / quarter CPU:
                      960x540, 20 fps, 10 fps drawings, 1 ffmpeg thread) |
                      high (1280x720, 25 fps, for a strong host)
                      (portrait: the same sizes turned around)
  VIDEO_DRAW_FPS      frames per second of the animated drawings (10 low / 12)
  VIDEO_3D            1 (default) | 0 = no 3D solids (sphere, cube, DNA helix...):
                      the lightest setting for a very small host
"""
import gc
import glob
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
import types as _pytypes
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("lecture_video")


def _env_int(name, default, lo=1, hi=10 ** 9):
    try:
        v = int(os.environ.get(name, "").strip() or default)
    except ValueError:
        v = default
    return max(lo, min(hi, v))


# A small host (256 MB RAM, a quarter of a CPU) cannot render 720x1280 frames
# with supersampling: it freezes at "Pictures 9/9" and runs out of memory.
# So the LIGHT profile is the default. VIDEO_PROFILE=high brings the old one.
LOW = os.environ.get("VIDEO_PROFILE", "low").strip().lower() != "high"
PART_SECONDS = _env_int("VIDEO_PART_SECONDS", 90, 30, 240)
MAX_PARTS = _env_int("VIDEO_MAX_PARTS", 3, 1, 6)
FPS = _env_int("VIDEO_FPS", 20 if LOW else 25, 10, 30)
LAND = os.environ.get("VIDEO_ORIENT", "landscape").strip().lower() != "portrait"
_LW, _SW = (960, 540) if LOW else (1280, 720)        # long side, short side
W = _env_int("VIDEO_W", _LW if LAND else _SW, 360, 3840) // 2 * 2
H = _env_int("VIDEO_H", _SW if LAND else _LW, 360, 3840) // 2 * 2
CRF = _env_int("VIDEO_CRF", 29 if LOW else 27, 18, 36)
DRAW_FPS = _env_int("VIDEO_DRAW_FPS", 10 if LOW else 12, 4, 25)
PRESET = "ultrafast" if LOW else "veryfast"
FF_THREADS = 1 if LOW else 2
IMG_N = 768 if LOW else 1024          # size of the downloaded pictures
IMG_WORKERS = _env_int("VIDEO_IMG_WORKERS", 2, 1, 6)
TTS_WORKERS = _env_int(
    "VIDEO_TTS_WORKERS",
    2 if os.environ.get("VIDEO_TTS", "").strip().lower() == "edge" else 1,
    1, 4)
VOICE_BATCH = os.environ.get("VIDEO_VOICE_BATCH", "1").strip() != "0"
BATCH_CHARS = _env_int("VIDEO_BATCH_CHARS", 1800, 300, 6000)
MAX_IMAGES = _env_int("VIDEO_MAX_IMAGES", 4, 0, 14)   # per part, 0 = no cap
MIN_SCENES = _env_int("VIDEO_MIN_SCENES", 9, 4, 12)
MAX_SCENES = max(MIN_SCENES, _env_int("VIDEO_MAX_SCENES", 13, 5, 14))
USE_IMAGES = os.environ.get("VIDEO_IMAGES", "1").strip() != "0"
USE_SFX = os.environ.get("VIDEO_SFX", "1").strip() != "0"
SS = _env_int("VIDEO_SS", 2, 1, 3)   # smooth edges; cheap enough at 10 fps
DRAW_WORKERS = _env_int("VIDEO_DRAW_WORKERS", 1 if LOW else 2, 1, 4)
POLL_URL = (os.environ.get("POLLINATIONS_URL", "").strip()
            or "https://image.pollinations.ai/prompt").rstrip("/")
POLL_TOKEN = os.environ.get("POLLINATIONS_TOKEN", "").strip()
WORDS_PER_SEC = 2.3            # Egyptian Arabic, TTS pace

# helpers that main.py provides (see bind)
D = _pytypes.SimpleNamespace(
    run_models=None, get_client=None, tts_chunk=None, tts_unavailable=(),
    tts_blocked=None, ffmpeg_exe=None,
    genai_types=None, cache_get=None, cache_put=None, tokens_add=None,
    tts_timeout=240, voice=None, cache_dir="cache")


def bind(**kw):
    for k, v in kw.items():
        setattr(D, k, v)


# ------------------------------------------------------------ storyboard
STORYBOARD_PROMPT = """You are a medical teacher who turns a lecture into
SHORT, DENSE explainer videos: a black screen, simple drawings, big
keywords, fast montage. A student watches them on a phone to REVISE the
whole lecture in a few minutes.

Rules:
- Use ONLY the lecture for FACTS. Highlighted text and the doctor's remarks
  come first, then headings, definitions, classifications, mechanisms,
  comparisons and numbers. Nothing medical from outside the lecture.
- Split the lecture into 1 to __MAX_PARTS__ parts. Every part is one video of
  about __WORDS__ words of narration (about __SECS__ seconds) made of 9 to 13
  scenes (the quiz scenes included). Choose the SMALLEST number of parts that
  still covers every important point; a short lecture is ONE part. Parts
  follow lecture order and each has its own short English title.
- One scene = ONE idea. Narration = 1 or 2 spoken sentences, at most 30
  words, in simple Egyptian Arabic like a friend explaining. Keep ALL medical
  terms, drug names, numbers and abbreviations in English (Latin letters).
  No greetings, no filler, never say \"in this video\": every sentence carries
  a fact. Scene 1 of part 1 opens with a hook (a question or a striking
  fact).
- MAKE IT STICK. The student must PASS the exam, not just watch:
  * Say the WHY (cause or mechanism) in the same breath as the fact: a fact
    with a reason is remembered, then say what the exam asks about it.
  * Once or twice per part give a MEMORY HOOK for a hard lecture fact: one
    tiny everyday picture or analogy in Egyptian Arabic (a pump, a gate, a
    traffic jam). It only helps to remember the lecture's fact; it never adds
    a new medical fact.
  * Put two things that are easily confused SIDE BY SIDE (a flow or a
    drawing) instead of describing them one after the other.
- QUIZ scenes = active recall. 1 or 2 per part (1 if the part is short), never
  two in a row, never among the first 3 scenes, never the last scene. The
  narration is ONE spoken question in Egyptian Arabic, at most 18 words,
  about a fact that was already explained earlier in the SAME part (prefer
  what the doctor stressed). It must NOT contain the answer. Add \"answer\":
  one spoken sentence in Egyptian Arabic, at most 20 words, that starts
  with the answer itself. The video pauses 4 seconds between the question
  and the answer so the student can think. Visual: {\"type\": \"quiz\", \"q\":
  the question in English (max 90 characters), \"a\": the answer in English
  (max 40 characters)}. \"title\" = \"Quick Quiz\", \"bullets\" = [], \"exam\":
  true when the question tests something stressed.
- The LAST scene of every part is a voiced RAPID RECAP: title \"RECAP\",
  narration = the 3 most testable facts of the part in one or two short
  sentences (at most 35 words), bullets = those 3 keywords in the order they
  are said. It is not a quiz.
- Set \"exam\": true on a scene whose content the doctor stressed or the
  student highlighted.
- On screen: \"title\" = at most 4 English words. \"bullets\" = 0 to 3 English
  keywords (at most 4 words each) taken from what the narration says, in the
  order they are said. Plain ASCII only (write alpha, beta, ->, >=).
- \"visual\" is ONE of:
  {\"type\": \"image\", \"prompt\": \"...\"}  a simple picture of ONE object,
      structure, organ, cell, process or patient. The prompt is English,
      concrete, and asks for NO text or letters inside the picture.
  {\"type\": \"flow\", \"steps\": [\"A\", \"B\", \"C\"]}  2 to 5 short English steps:
      a pathway, a sequence, a classification or a comparison.
  {\"type\": \"mnemonic\", \"items\": [{\"k\": \"A\", \"v\": \"Airway\"}]}  2 to 6 rows,
      ONLY when the lecture has a mnemonic or a list that has initials.
  {\"type\": \"drawing\", \"bg\": \"grid\", \"elements\": [...]}  an ANIMATED scene that
      you design yourself from flat shapes, real 3D solids and ready-made
      icons on a 100 x 100 canvas (see below). \"bg\" is optional: grid, dots,
      rings, stars or none.
  {\"type\": \"chart\", \"kind\": \"bar\", \"items\": [{\"label\": \"Na\", \"value\": 140}]}  an
      animated bar, pie or line chart. ONLY when the lecture itself gives
      numbers to compare (lab values, doses, percentages, statistics). bar and
      pie: 2 to 5 items, line: 3 to 6 items. label = at most 6 characters,
      value = the lecture's own number (never invented).
  {\"type\": \"quiz\", \"q\": \"...\", \"a\": \"...\"}  ONLY for the quiz scenes above.
  VARIETY IS A RULE. At least 55% of the scenes are \"drawing\" or \"chart\".
  Inside a part never use the same kind of picture in two scenes in a row:
  mix flat schematics, 3D solids, ready-made icons, waves (ECG, pulse),
  particles, charts, \"flow\" and the occasional \"image\". Use \"drawing\" for
  mechanisms and anything that MOVES (blood flow, ions crossing a membrane,
  a beating heart, a swelling cell, a reflex arc, a spinning DNA). Use
  \"image\" for realistic pictures, \"flow\" for step lists, \"mnemonic\" for
  initials.
- DRAWING format. Canvas 100 x 100, (0,0) = top-left, keep everything
  between 8 and 92. 8 to 16 elements, ordered as the narration mentions
  them. Every element: "shape", "color" (cyan, amber, green, pink, violet,
  white, red, gray), "at" (0 to 0.85 = when it appears in the scene),
  "anim", optional "fill": true (soft fill), "width": 1-4.
  shapes: circle {x,y,r} | ellipse {x,y,rx,ry} | rect {x,y,w,h,round} (x,y
  = top-left) | line {points:[[x,y],...], smooth} | arrow {points} (head at
  the end) | polygon {points, smooth} | text {x,y,text,size} (text is
  CENTERED at x,y, English, at most 14 characters, size 5 to 8: it is read
  on a phone, so never smaller). A polygon for an organ or a cell needs 8 or
  more points and \"smooth\": true so that it looks round, not like a box.
  Put a label NEXT TO its shape, not inside a small one (a label wider than
  its circle is unreadable); give vessels and arrows their own label.
  MORE FLAT SHAPES (same common fields): triangle, star, heart, cross, drop
  {x,y,r} | ngon {x,y,r,n} (n sides, 6 = hexagon) | arc {x,y,r,a0,a1}
  (degrees, 0 = right, 90 = down) | wedge {x,y,r,a0,a1} (a pie slice) |
  wave {x,y,w,h,kind,cycles} (kind = sine, ecg, square or zigzag: an ECG,
  a heart rate, a sound or nerve wave) | spiral {x,y,r,turns} | capsule
  {x,y,w,h} (a pill, a rod bacterium, a mitochondrion) | dots {x,y,r,n}
  (n tiny particles drifting inside a circle: ions, molecules, gas, a crowd of
  cells; with \"anim\":\"flow\" they stream to the right). Any flat shape
  accepts \"rot\" (degrees).
  3D SOLIDS (real shaded 3D objects that slowly turn, so use them for
  important structures): sphere (a cell, a drug ball, a tumour), globe (a
  sphere with latitude / longitude lines: world spread of a disease),
  cube, cylinder (a vessel, a tube, a bottle), cone, pyramid, prism (n sides),
  torus (a ring, a sphincter, a stent) and helix (the DNA double helix, with
  \"turns\"). Fields: {x,y,r} (r = size, 10 to 30), optional \"h\" (height),
  \"tilt\" (degrees, default 22), \"rot\", \"color\". The default anim is \"spin\";
  use \"pop\" or \"fade\" for a still solid. At most 2 solids per drawing, never
  overlapping, with a text label beside each.
  ICONS (ready-made medical drawings): {\"shape\":\"icon\",\"name\":N,\"x\",\"y\",\"r\"
  (size 12 to 28),\"anim\"} with N = heart, rbc, wbc, virus, bacteria, neuron,
  lungs, kidney, brain, syringe, pill, drop, bone, molecule, cell, eye. They
  are drawn for you: put a text label next to each. At most 3 icons per
  drawing; \"pulse\" makes a heart or a virus beat, \"sway\" a lung breathe.
  anims: draw (the stroke is drawn), fade, pop (bounces in), pulse (keeps
  beating), flow (on a line/arrow: dots keep travelling along it), move
  (add "to":[dx,dy]: slides by dx,dy), shake (keeps trembling: injury).
  spin (flat shapes keep turning), orbit (add \"around\":[x,y]: the element
  circles round that point: an electron, a drug going round the body),
  bounce, sway (swings left and right: breathing, a pendulum), blink (keeps
  flashing: an alarm, a signal) and grow (a bar or a column rises from its
  base).
  Build things from simple parts: a cell = circle + small circle for the
  nucleus, a vessel = smooth line, an organ = ellipse or polygon, a
  membrane = two parallel lines. Make the process MOVE.
  Example: {"type":"drawing","elements":[
   {"shape":"circle","x":50,"y":50,"r":28,"color":"cyan","at":0,"anim":"draw"},
   {"shape":"circle","x":50,"y":50,"r":9,"color":"amber","fill":true,"at":0.2,
    "anim":"pop"},
   {"shape":"text","x":50,"y":50,"text":"Nucleus","size":3.5,"at":0.25,
    "anim":"fade","color":"white"},
   {"shape":"arrow","points":[[6,50],[20,50]],"color":"pink","at":0.4,
    "anim":"flow"},
   {"shape":"text","x":13,"y":42,"text":"O2","size":5,"at":0.45,
    "anim":"fade","color":"white"}]}
- "motion" (image scenes): one of zoom_in, zoom_out, pan_left, pan_right,
  pan_up. Vary them from scene to scene.

Return ONLY JSON:
{"parts": [{"title": str,
            "scenes": [{"narration": str, "title": str,
                        "bullets": [str], "exam": bool, "answer": str (quiz only),
                        "visual": {...}, "motion": str}]}]}
__EXTRA__
__SOURCE__"""

_MOTIONS = ("zoom_in", "pan_right", "zoom_out", "pan_left", "pan_up")


def _asc(s, n):
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = s.encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip()[:n]


def _validate_storyboard(data):
    if isinstance(data, dict) and "parts" not in data and "scenes" in data:
        data = {"parts": [data]}
    if not isinstance(data, dict) or not isinstance(data.get("parts"), list):
        raise ValueError("No parts in the storyboard")
    parts = []
    for p in data["parts"][:MAX_PARTS]:
        scenes = []
        for k, sc in enumerate((p or {}).get("scenes") or []):
            if not isinstance(sc, dict):
                continue
            nar = re.sub(r"[*#`_]+", "", str(sc.get("narration") or ""))
            nar = re.sub(r"\s+", " ", nar).strip()
            if len(nar) < 12:
                continue
            title = _asc(sc.get("title"), 40)
            bullets = [_asc(b, 30) for b in (sc.get("bullets") or [])[:3]]
            bullets = [b for b in bullets if b]
            vis = sc.get("visual") if isinstance(sc.get("visual"), dict) \
                else {}
            vtype = str(vis.get("type") or "image").lower()
            visual = None
            answer = ""
            if vtype == "quiz":
                qq, aa = _asc(vis.get("q"), 110), _asc(vis.get("a"), 48)
                answer = re.sub(r"[*#`_]+", "", str(sc.get("answer") or ""))
                answer = re.sub(r"\s+", " ", answer).strip()[:300]
                if not (qq and aa and len(answer) >= 6):
                    continue            # a question without its answer
                visual = {"type": "quiz", "q": qq, "a": aa}
                bullets = []
            elif vtype == "flow":
                steps = [_asc(x, 34) for x in (vis.get("steps") or [])[:5]]
                steps = [x for x in steps if x]
                if len(steps) >= 2:
                    visual = {"type": "flow", "steps": steps}
            elif vtype == "mnemonic":
                items = []
                for it in (vis.get("items") or [])[:6]:
                    if isinstance(it, dict):
                        kk, vv = _asc(it.get("k"), 3), _asc(it.get("v"), 30)
                        if kk and vv:
                            items.append({"k": kk, "v": vv})
                if len(items) >= 2:
                    visual = {"type": "mnemonic", "items": items}
            elif vtype == "drawing":
                els = _validate_drawing(vis.get("elements"))
                if els:
                    bgn = str(vis.get("bg") or "").lower()
                    visual = {"type": "drawing", "elements": els,
                              "bg": bgn if bgn in _BGS else ""}
            elif vtype == "chart":
                els = _chart_elements(vis)
                if els:
                    visual = {"type": "drawing", "elements": els,
                              "bg": "grid"}
            if visual is None:
                prompt = _asc(vis.get("prompt"), 400) or title or "anatomy"
                visual = {"type": "image", "prompt": prompt}
            motion = str(sc.get("motion") or "").lower()
            if motion not in _MOTIONS:
                motion = _MOTIONS[k % len(_MOTIONS)]
            scenes.append({
                "narration": nar[:600], "title": title or "KEY POINT",
                "bullets": bullets, "exam": bool(sc.get("exam")),
                "visual": visual, "motion": motion})
            if answer:
                scenes[-1]["answer"] = answer
        if len(scenes) >= 2:
            parts.append({"title": _asc((p or {}).get("title"), 60),
                          "scenes": scenes[:14]})
    if not parts:
        raise ValueError("The storyboard has no usable scenes")
    return {"parts": parts}


def storyboard(pdf_path=None, notes=None, extra="", status=None,
               refresh=False):
    """The scenes of the videos. pdf_path = the lecture PDF, or notes = text
    (saved notes of a lecture / subject)."""
    if bool(pdf_path) == bool(notes):
        raise ValueError("Give a PDF or notes, not both")
    words = int(PART_SECONDS * WORDS_PER_SEC)
    prompt = (STORYBOARD_PROMPT
              .replace("__MAX_PARTS__", str(MAX_PARTS))
              .replace("__WORDS__", str(words))
              .replace("__SECS__", str(PART_SECONDS)))
    if (MIN_SCENES, MAX_SCENES) != (9, 13):      # default = same prompt
        prompt = prompt.replace(
            "made of 9 to 13", "made of %d to %d" % (MIN_SCENES, MAX_SCENES))
    extra = (extra or "").strip()[:300]
    prompt = prompt.replace(
        "__EXTRA__", ("\nExtra instructions from the student (follow them "
                      "but keep all rules above):\n" + extra + "\n")
        if extra else "")
    if pdf_path:
        with open(pdf_path, "rb") as f:
            raw = f.read()
        src_hash = hashlib.sha256(raw).hexdigest()
        contents = [D.genai_types.Part.from_bytes(
            data=raw, mime_type="application/pdf"),
            prompt.replace("__SOURCE__", "The lecture is attached.")]
    else:
        src_hash = hashlib.sha256(notes.encode()).hexdigest()
        contents = [prompt.replace(
            "__SOURCE__", "LECTURE NOTES:\n" + notes[:60000])]
    key = hashlib.sha256(
        (src_hash + prompt).encode()).hexdigest()[:40] + "v"
    cached = None if refresh else D.cache_get(key)
    if isinstance(cached, dict) and cached.get("parts"):
        cached["_key"] = key
        return cached
    # a NEW storyboard means every voice is new too: if the speech quota of
    # the day is already gone, stop now instead of wasting a Gemini request
    if D.tts_blocked:
        try:
            blocked = bool(D.tts_blocked())
        except Exception:
            blocked = False
        if blocked:
            exc = (D.tts_unavailable if isinstance(D.tts_unavailable, type)
                   else RuntimeError)
            raise exc("The Gemini speech quota of today is used up. Try "
                      "again later (or set VIDEO_TTS=edge).")
    config = D.genai_types.GenerateContentConfig(
        response_mime_type="application/json", max_output_tokens=16000)

    def parse(text):
        txt = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(),
                     flags=re.M).strip()
        return _validate_storyboard(json.loads(txt))

    data = D.run_models(D.get_client(), contents, config, parse, status,
                        think=True)
    D.cache_put(key, data)
    data["_key"] = key
    return data


def video_key(pdf_path=None, notes=None, extra=""):
    """Identity of a video set: the same lecture (PDF bytes or notes text),
    the same extra instructions and the same video settings give the same
    key. main.py keeps the finished videos under it."""
    if bool(pdf_path) == bool(notes):
        raise ValueError("Give a PDF or notes, not both")
    if pdf_path:
        with open(pdf_path, "rb") as f:
            src_hash = hashlib.sha256(f.read()).hexdigest()
    else:
        src_hash = hashlib.sha256(notes.encode()).hexdigest()
    sig = "|".join([src_hash, (extra or "").strip()[:300],
                    str(PART_SECONDS), str(MAX_PARTS), str(W), str(H),
                    str(D.voice or ""), "voice-v2",
                    "draw-v3", str(int(USE_3D))])  # v3: shapes + 3D
    return hashlib.sha256(sig.encode()).hexdigest()[:32]


def _scene_key(sb_key, part_no, k, sc):
    """Cache key of one parked scene (changes if the scene text changes)."""
    raw = json.dumps(sc, sort_keys=True, ensure_ascii=False)
    h = hashlib.sha256(
        f"v3|{sb_key}|{part_no}|{k}|{W}x{H}|{D.voice}|{raw}".encode()
    ).hexdigest()[:30]
    return "vsc" + h


# ------------------------------------------------------ stage checkpoints
# One small file per stage item (a voice, a picture). Each is saved on disk
# AND parked through ckpt (Telegram) the moment it is ready, and looked up in
# that order again: disk -> parked copy -> make it.
def _voice_dir():
    d = os.path.join(D.cache_dir or "cache", "vidvoice")
    os.makedirs(d, exist_ok=True)
    return d


def _voice_id(text):
    """Same words + same voice = same file (independent of the storyboard)."""
    return hashlib.sha256(
        f"v2|{D.voice}|{text}".encode("utf-8")).hexdigest()[:30]


def _wav_seconds(path):
    with wave.open(path, "rb") as w:
        n, r = w.getnframes(), w.getframerate()
    if not r or n < 100:
        raise ValueError("empty wav")
    return n / float(r)


def _restore_parked(ckpt, key, dest):
    """Download a parked stage item again. True if dest is now usable."""
    if ckpt is None:
        return False
    try:
        ent = D.cache_get(key)
        if not (isinstance(ent, dict) and ent.get("token")):
            return False
        tmp = dest + ".part"
        ckpt.get(ent["token"], tmp)
        if os.path.getsize(tmp) <= 200:
            os.remove(tmp)
            return False
        os.replace(tmp, dest)
        return True
    except Exception:
        logger.warning("parked item %s could not be restored", key,
                       exc_info=True)
        return False


def _park_file(ckpt, key, path, caption):
    """Park a finished stage item. Never raises: a failed park only means
    this one item is made again after a drop."""
    if ckpt is None:
        return
    try:
        token = ckpt.put(key, path, caption, "doc")
        if token:
            D.cache_put(key, {"token": token})
    except Exception:
        logger.warning("could not park %s", key, exc_info=True)


MIN_FREE_MB = _env_int("VIDEO_MIN_FREE_MB", 70, 20, 5000)


def _ensure_disk(path):
    """A video needs some working space. On a small disk, drop old stage
    files (they only help a retry) before giving up with a clear message."""
    def free_mb():
        try:
            return shutil.disk_usage(path).free / 1048576.0
        except OSError:
            return 10 ** 9
    if free_mb() >= MIN_FREE_MB:
        return
    for age in (6 * 3600, 600, 0):           # old first, then everything
        _prune_dir(_voice_dir(), age)
        _prune_dir(_img_dir(), age)
        if free_mb() >= MIN_FREE_MB:
            return
    raise RuntimeError("Not enough free disk space for a video (%d MB "
                       "free, %d MB needed). Free some space on the "
                       "server and try again." % (free_mb(), MIN_FREE_MB))


def _prune_dir(path, max_age):
    """Delete old stage files (they only exist to survive a retry)."""
    try:
        now = time.time()
        for fn in os.listdir(path):
            p = os.path.join(path, fn)
            try:
                if os.path.isfile(p) and now - os.path.getmtime(p) > max_age:
                    os.remove(p)
            except OSError:
                pass
    except OSError:
        pass


# --------------------------------------------------------------- fonts
_FONT_PATH = {}


def _font_path():
    if "p" in _FONT_PATH:
        return _FONT_PATH["p"]
    found = None
    env = os.environ.get("VIDEO_FONT", "").strip()
    if env and os.path.exists(env):
        found = env
    else:
        roots = ["/usr/share/fonts", "/usr/local/share/fonts",
                 "/Library/Fonts", "/System/Library/Fonts",
                 "C:/Windows/Fonts", os.path.expanduser("~/.fonts")]
        for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
                     "Inter-Bold.ttf", "OpenSans-Bold.ttf", "arialbd.ttf",
                     "Arial Bold.ttf", "Roboto-Bold.ttf"):
            for root in roots:
                hits = glob.glob(os.path.join(root, "**", name),
                                 recursive=True)
                if hits:
                    found = hits[0]
                    break
            if found:
                break
    _FONT_PATH["p"] = found
    return found


def _font(size):
    size = max(8, int(size))
    p = _font_path()
    if p:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def _wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if cur and draw.textlength(t, font=font) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines


def _fit(draw, text, max_w, max_lines, size, min_size):
    """Largest font (<= size) where the text fits in max_lines lines."""
    s = size
    while True:
        f = _font(s)
        lines = _wrap(draw, text, f, max_w)
        ok = len(lines) <= max_lines and all(
            draw.textlength(x, font=f) <= max_w for x in lines)
        if ok or s <= min_size:
            return f, lines[:max_lines], s
        s -= 2


# ---------------------------------------------------------- layout/art
# Portrait: title on top, square picture under it, keyword pills under the
# picture. Landscape (16:9): title strip on top, the square picture/flow
# zone on the LEFT, the keyword pills in a column on the RIGHT.
S = (min(W / 1280.0, H / 720.0) if LAND
     else min(W / 720.0, H / 1280.0))   # everything below scales with this
M = int(36 * S)                         # side margin
BAR_H = max(6, int(10 * S))
if LAND:
    VY = int(158 * S)                   # top of the picture zone
    VS = H - VY - M - BAR_H             # picture zone is a square (left)
    BY = VY                             # pills start at the same top
    ZX1 = M + VS                        # right edge of the left zone
    RX = ZX1 + int(44 * S)              # left edge of the right column
else:
    VY = int(250 * S)
    VS = W - 2 * M
    BY = VY + VS + int(38 * S)
    ZX1 = W - M                         # steps/mnemonics use the full width
    RX = M                              # pills use the full width
PILL_H, PILL_GAP = int(86 * S), int(18 * S)
PALETTE = ((34, 211, 238), (251, 191, 36), (74, 222, 128),
           (244, 114, 182), (167, 139, 250))
WHITE, DIM, RED = (255, 255, 255), (148, 163, 184), (239, 68, 68)


def _canvas():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def _rgba(c, a=255):
    return (c[0], c[1], c[2], a)


def _png_title(path, title, accent):
    im = _canvas()
    d = ImageDraw.Draw(im)
    if LAND:        # one centred block inside the top strip, clear of the
        # counter (top-left) and the EXAM badge (top-right)
        f, lines, size = _fit(d, title.upper(), W - 2 * int(190 * S), 2,
                              int(52 * S), int(30 * S))
        lh = int(size * 1.2)
        block = len(lines) * lh + int(15 * S)
        top, bot = int(14 * S), VY - int(18 * S)
        y = top + max(0, (bot - top - block) // 2)
    else:
        f, lines, size = _fit(d, title.upper(), W - 2 * M, 2, int(58 * S),
                              int(34 * S))
        y = int(92 * S)
    for ln in lines:
        w = d.textlength(ln, font=f)
        d.text(((W - w) / 2, y), ln, font=f, fill=WHITE)
        y += int(size * 1.2)
    bw = int(150 * S)
    d.rounded_rectangle(((W - bw) // 2, y + int(8 * S),
                         (W + bw) // 2, y + int(8 * S) + int(7 * S)),
                        radius=int(4 * S), fill=_rgba(accent))
    im.save(path)


def _png_static(path, label, accent, px=None):
    """Counter (top-left) + picture frame + dim progress track."""
    px = M if px is None else px
    im = _canvas()
    d = ImageDraw.Draw(im)
    d.text((M, int(30 * S)), label, font=_font(26 * S), fill=_rgba(DIM))
    d.rounded_rectangle((px - 3, VY - 3, px + VS + 3, VY + VS + 3),
                        radius=int(26 * S), outline=_rgba(accent, 200),
                        width=max(2, int(3 * S)))
    d.rectangle((0, H - BAR_H, W, H), fill=(30, 41, 59, 255))
    im.save(path)


def _png_badge(path):
    im = _canvas()
    d = ImageDraw.Draw(im)
    f = _font(26 * S)
    txt = "EXAM"
    tw = d.textlength(txt, font=f)
    pw, ph = int(tw + 44 * S), int(46 * S)
    x1, y1 = W - M, int(24 * S)
    d.rounded_rectangle((x1 - pw, y1, x1, y1 + ph), radius=ph // 2,
                        fill=_rgba(RED))
    d.text((x1 - pw + (pw - tw) / 2, y1 + int(7 * S)), txt, font=f,
           fill=WHITE)
    im.save(path)


def _png_bar(path, accent):
    im = Image.new("RGBA", (W, BAR_H), _rgba(accent))
    im.save(path)


def _png_pill(path, text, i, accent, n=None):
    im = _canvas()
    d = ImageDraw.Draw(im)
    y = BY + i * (PILL_H + PILL_GAP)
    if LAND and n:      # centre the whole column of pills beside the picture
        used = n * PILL_H + (n - 1) * PILL_GAP
        y += max(0, (VS - used) // 2)
    x0, x1 = RX, W - M
    d.rounded_rectangle((x0, y, x1, y + PILL_H), radius=PILL_H // 2,
                        fill=(15, 23, 42, 255), outline=_rgba(accent, 230),
                        width=max(2, int(3 * S)))
    r = int(13 * S)
    cy = y + PILL_H // 2
    d.ellipse((x0 + int(30 * S), cy - r, x0 + int(30 * S) + 2 * r, cy + r),
              fill=_rgba(accent))
    f, lines, _ = _fit(d, text, (x1 - x0) - int(110 * S), 1, int(40 * S),
                       int(24 * S))
    bb = d.textbbox((0, 0), lines[0] if lines else "", font=f)
    d.text((x0 + int(30 * S) + 2 * r + int(22 * S),
            cy - (bb[1] + bb[3]) / 2), lines[0] if lines else "",
           font=f, fill=WHITE)
    im.save(path)


def _fit_box(d, text, max_w, box_h, size, min_size):
    """Like _fit (2 lines) but the text must also fit the HEIGHT of its box
    (landscape boxes are shorter). Unchanged when it already fits."""
    f, lines, sz = _fit(d, text, max_w, 2, size, min_size)
    room = box_h - int(10 * S)
    if len(lines) * int(sz * 1.15) <= room:
        return f, lines, sz
    cap = max(12, int(room / (1.15 * 2)))
    return _fit(d, text, max_w, 2, cap, min(min_size, cap))


def _png_step(path, i, n, text, accent, x0=None, x1=None):
    """One box of a flow (with the arrow that leads to it)."""
    x0 = M if x0 is None else x0
    x1 = ZX1 if x1 is None else x1
    im = _canvas()
    d = ImageDraw.Draw(im)
    arrow = int(40 * S)
    box_h = min(int(112 * S), int((VS - (n - 1) * arrow) / n))
    y = VY + i * (box_h + arrow)
    if i > 0:
        cx, ay = (x0 + x1) // 2, y - arrow
        d.line((cx, ay + int(4 * S), cx, y - int(10 * S)),
               fill=_rgba(accent), width=max(3, int(5 * S)))
        d.polygon(((cx - int(12 * S), y - int(16 * S)),
                   (cx + int(12 * S), y - int(16 * S)),
                   (cx, y - int(3 * S))), fill=_rgba(accent))
    d.rounded_rectangle((x0, y, x1, y + box_h), radius=int(24 * S),
                        fill=(15, 23, 42, 255), outline=_rgba(accent),
                        width=max(2, int(3 * S)))
    r = int(box_h * 0.34)
    cy = y + box_h // 2
    d.ellipse((x0 + int(22 * S), cy - r, x0 + int(22 * S) + 2 * r, cy + r),
              fill=_rgba(accent))
    fn = _font(r * 1.2)
    num = str(i + 1)
    nw = d.textlength(num, font=fn)
    nb = d.textbbox((0, 0), num, font=fn)
    d.text((x0 + int(22 * S) + r - nw / 2, cy - (nb[1] + nb[3]) / 2), num,
           font=fn, fill=(0, 0, 0))
    tx = x0 + int(22 * S) + 2 * r + int(24 * S)
    f, lines, size = _fit_box(d, text, x1 - tx - int(20 * S), box_h,
                              int(42 * S), int(24 * S))
    lh = int(size * 1.15)
    ty = cy - lh * len(lines) / 2
    for ln in lines:
        d.text((tx, ty), ln, font=f, fill=WHITE)
        ty += lh
    im.save(path)


def _png_mnemonic(path, i, n, item, accent, x0=None, x1=None):
    x0 = M if x0 is None else x0
    x1 = ZX1 if x1 is None else x1
    im = _canvas()
    d = ImageDraw.Draw(im)
    gap = int(16 * S)
    row_h = min(int(120 * S), int((VS - (n - 1) * gap) / n))
    y = VY + i * (row_h + gap)
    d.rounded_rectangle((x0, y, x1, y + row_h), radius=int(22 * S),
                        fill=(15, 23, 42, 255), outline=_rgba(accent, 210),
                        width=max(2, int(3 * S)))
    fk = _font(row_h * 0.7)
    kb = d.textbbox((0, 0), item["k"], font=fk)
    d.text((x0 + int(34 * S), y + row_h / 2 - (kb[1] + kb[3]) / 2),
           item["k"], font=fk, fill=_rgba(accent))
    tx = x0 + int(34 * S) + int(row_h * 0.9)
    f, lines, size = _fit_box(d, item["v"], x1 - tx - int(20 * S), row_h,
                              int(44 * S), int(24 * S))
    lh = int(size * 1.15)
    ty = y + row_h / 2 - lh * len(lines) / 2
    for ln in lines:
        d.text((tx, ty), ln, font=f, fill=WHITE)
        ty += lh
    im.save(path)


def _fit_para(d, text, max_w, max_h, size, min_size):
    """Biggest font where the wrapped text fits BOTH the width and height."""
    sz = int(size)
    while True:
        f = _font(sz)
        lines = _wrap(d, text, f, max_w)
        ok = (all(d.textlength(x, font=f) <= max_w for x in lines)
              and len(lines) * int(sz * 1.2) <= max_h)
        if ok or sz <= min_size:
            keep = max(1, int(max_h // max(1, int(sz * 1.2))))
            return f, lines[:keep], sz
        sz -= 2


def _quiz_zone():
    """Where the answer (and the countdown before it) appears: beside the
    picture in landscape, under it in portrait."""
    if LAND:
        h = int(230 * S)
        y0 = VY + (VS - h) // 2
    else:
        h = int(200 * S)
        y0 = BY
    return RX, y0, W - M, y0 + h


def _png_quiz_q(path, q, accent, px):
    """The question card (in the picture zone)."""
    im = _canvas()
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = px, VY, px + VS, VY + VS
    d.rounded_rectangle((x0, y0, x1, y1), radius=int(26 * S),
                        fill=(15, 23, 42, 255), outline=_rgba(accent),
                        width=max(2, int(3 * S)))
    fw = _font(VS * 0.95)                       # big faded question mark
    wb = d.textbbox((0, 0), "?", font=fw)
    d.text((x1 - (wb[2] - wb[0]) - int(30 * S) - wb[0],
            y1 - (wb[3] - wb[1]) - int(10 * S) - wb[1]), "?", font=fw,
           fill=_rgba(accent, 22))
    pad = int(34 * S)
    d.text((x0 + pad, y0 + int(26 * S)), "THINK", font=_font(30 * S),
           fill=_rgba(accent))
    top = y0 + int(26 * S) + int(52 * S)
    f, lines, size = _fit_para(d, q, VS - 2 * pad, (y1 - pad) - top,
                               int(54 * S), int(22 * S))
    lh = int(size * 1.2)
    y = top + max(0, ((y1 - pad) - top - lh * len(lines)) // 2)
    for ln in lines:
        w = d.textlength(ln, font=f)
        d.text((x0 + (VS - w) / 2, y), ln, font=f, fill=WHITE)
        y += lh
    im.save(path)


def _png_quiz_count(path, num, accent):
    """The countdown (3, 2, 1) while the student thinks."""
    im = _canvas()
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = _quiz_zone()
    d.rounded_rectangle((x0, y0, x1, y1), radius=int(26 * S),
                        outline=_rgba(DIM, 150), width=max(2, int(3 * S)))
    f = _font((y1 - y0) * 0.62)
    t = str(num)
    bb = d.textbbox((0, 0), t, font=f)
    d.text(((x0 + x1) / 2 - (bb[0] + bb[2]) / 2,
            (y0 + y1) / 2 - (bb[1] + bb[3]) / 2), t, font=f,
           fill=_rgba(accent))
    im.save(path)


def _png_quiz_a(path, a):
    """The answer card."""
    im = _canvas()
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = _quiz_zone()
    green = PALETTE[2]
    d.rounded_rectangle((x0, y0, x1, y1), radius=int(26 * S),
                        fill=(8, 36, 24, 255), outline=_rgba(green),
                        width=max(2, int(4 * S)))
    pad = int(30 * S)
    d.text((x0 + pad, y0 + int(18 * S)), "ANSWER", font=_font(28 * S),
           fill=_rgba(green))
    top = y0 + int(18 * S) + int(46 * S)
    f, lines, size = _fit_para(d, a, (x1 - x0) - 2 * pad, (y1 - pad) - top,
                               int(58 * S), int(24 * S))
    lh = int(size * 1.2)
    y = top + max(0, ((y1 - pad) - top - lh * len(lines)) // 2)
    for ln in lines:
        w = d.textlength(ln, font=f)
        d.text((x0 + ((x1 - x0) - w) / 2, y), ln, font=f, fill=WHITE)
        y += lh
    im.save(path)


def _card_image(path, title, accent):
    """Offline fallback picture (1024 x 1024): glowing rings + the keyword."""
    N = 1024
    im = Image.new("RGB", (N, N), (0, 0, 0))
    d = ImageDraw.Draw(im, "RGBA")
    for r in range(470, 90, -38):
        a = int(150 * (1 - r / 500.0)) + 25
        d.ellipse((N / 2 - r, N / 2 - r, N / 2 + r, N / 2 + r),
                  outline=(accent[0], accent[1], accent[2], a), width=5)
    d.ellipse((N / 2 - 70, N / 2 - 70, N / 2 + 70, N / 2 + 70),
              fill=(accent[0], accent[1], accent[2], 60))
    f, lines, size = _fit(d, (title or "KEY POINT").upper(), 760, 3, 120, 50)
    lh = int(size * 1.2)
    y = N / 2 - lh * len(lines) / 2
    for ln in lines:
        w = d.textlength(ln, font=f)
        d.text(((N - w) / 2, y), ln, font=f, fill=(255, 255, 255, 255))
        y += lh
    im.save(path)


# ------------------------------------------------------------- pictures
IMG_STYLE = (", minimalist flat vector illustration, thick glowing cyan and "
             "white outlines, pure black background, single centered "
             "subject, simple shapes, educational, no text, no letters, "
             "no watermark")


def _img_dir():
    d = os.path.join(D.cache_dir or "cache", "vidimg")
    os.makedirs(d, exist_ok=True)
    return d


def fetch_image(prompt, seed, dest):
    """Pollinations picture -> dest (PNG, 1024 square). True if it worked."""
    if not USE_IMAGES:
        return False
    text = urllib.parse.quote((prompt + IMG_STYLE)[:700], safe="")
    q = {"width": IMG_N, "height": IMG_N, "nologo": "true", "model": "flux",
         "seed": seed}
    if POLL_TOKEN:
        q["token"] = POLL_TOKEN
    url = f"{POLL_URL}/{text}?{urllib.parse.urlencode(q)}"
    headers = {"User-Agent": "Mozilla/5.0 (lecture-video-bot)"}
    if POLL_TOKEN:
        headers["Authorization"] = "Bearer " + POLL_TOKEN
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            tmp = dest + ".tmp"
            import io
            im = Image.open(io.BytesIO(raw))
            im.load()
            im = im.convert("RGB")
            if im.size != (IMG_N, IMG_N):
                im = im.resize((IMG_N, IMG_N), Image.LANCZOS)
            im.save(tmp, "PNG")
            del im, raw
            os.replace(tmp, dest)
            return True
        except urllib.error.HTTPError as e:
            logger.warning("Pollinations HTTP %s (try %s)", e.code, attempt)
            if e.code not in (429, 500, 502, 503, 504):
                return False
        except Exception as e:
            logger.warning("Pollinations failed (try %s): %s", attempt,
                           str(e)[:150])
        time.sleep(4 * attempt)
    return False


def _get_images(scenes, work, say, ckpt=None):
    """list of picture paths (or None for flow / mnemonic scenes). Every
    real picture is kept on disk and parked the moment it is downloaded."""
    jobs = []
    for k, sc in enumerate(scenes):
        if sc["visual"]["type"] != "image":
            jobs.append(None)
            continue
        prompt = sc["visual"]["prompt"]
        h = hashlib.sha256((prompt + IMG_STYLE).encode()).hexdigest()[:24]
        jobs.append((k, prompt, os.path.join(_img_dir(), h + ".png"),
                     os.path.join(work, f"card_{k}.png"), "vim" + h, True))
    # at most MAX_IMAGES downloads per part, spread over the part; the rest
    # get the free local title card (a picture already saved is still used)
    idx = [i for i, j in enumerate(jobs) if j is not None]
    if MAX_IMAGES and len(idx) > MAX_IMAGES:
        pick = ({idx[0]} if MAX_IMAGES == 1 else
                {idx[int(round(i * (len(idx) - 1) / (MAX_IMAGES - 1)))]
                 for i in range(MAX_IMAGES)})
        for i in idx:
            if i not in pick:
                jobs[i] = jobs[i][:5] + (False,)

    def one(job):
        if job is None:
            return None
        k, prompt, cached, card, pkey, allow = job
        if os.path.exists(cached):                     # 1) on disk
            return cached
        if _restore_parked(ckpt, pkey, cached):        # 2) parked copy
            return cached
        if allow and fetch_image(prompt, 1000 + k, cached):  # 3) make it
            _park_file(ckpt, pkey, cached, f"picture {k + 1}")
            return cached
        _card_image(card, scenes[k]["title"], PALETTE[k % len(PALETTE)])
        return card

    with ThreadPoolExecutor(IMG_WORKERS) as ex:
        out = []
        for i, p in enumerate(ex.map(one, jobs), start=1):
            out.append(p)
            if say:
                say(f"Pictures {i}/{len(jobs)}...")
    return out



# --------------------------------------------------------- animated drawing
COLORS = {"cyan": (34, 211, 238), "amber": (251, 191, 36),
          "green": (74, 222, 128), "pink": (244, 114, 182),
          "violet": (167, 139, 250), "white": (255, 255, 255),
          "red": (239, 68, 68), "gray": (148, 163, 184)}
_SHAPES_2D = ("circle", "ellipse", "rect", "line", "arrow", "polygon", "text",
              "triangle", "ngon", "star", "heart", "cross", "arc", "wedge",
              "wave", "spiral", "capsule", "drop", "dots")
_SOLIDS = ("sphere", "globe", "cube", "cylinder", "cone", "pyramid", "prism",
           "torus", "helix")
_SHAPES = _SHAPES_2D + _SOLIDS + ("icon",)
_ANIMS = ("draw", "fade", "pop", "pulse", "flow", "move", "shake",
          "spin", "orbit", "bounce", "sway", "blink", "grow")
# animations that keep going after the element has appeared
_CONT = ("pulse", "flow", "shake", "spin", "orbit", "bounce", "sway", "blink")
_BGS = ("none", "grid", "dots", "rings", "stars")
_BG_CYCLE = ("grid", "none", "dots", "rings", "stars", "none")
_CLOSED = ("circle", "ellipse", "rect", "polygon", "triangle", "ngon", "star",
           "heart", "cross", "wedge", "capsule", "drop")
# VIDEO_3D=0 switches the 3D solids off (they are dropped from drawings)
USE_3D = os.environ.get("VIDEO_3D", "1").strip() != "0"
MAX_ELEMENTS = 64


def _num(v, lo, hi, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if v != v:                      # NaN
        return default
    return max(lo, min(hi, v))


def _points(raw, lo_n):
    out = []
    for pt in (raw or [])[:30]:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out.append([_num(pt[0], -10, 110, 50), _num(pt[1], -10, 110, 50)])
    return out if len(out) >= lo_n else None


def _el(shape, color="cyan", at=0.0, anim="draw", **kw):
    """An already-clean element (used by icons and charts)."""
    e = {"shape": shape, "color": color, "anim": anim,
         "at": min(0.88, max(0.0, at)), "fill": False, "width": 2.6,
         "smooth": False, "round": False, "rot": 0.0, "solid": False}
    e.update(kw)
    return e


_ICON_COLOR = {"heart": "red", "rbc": "red", "wbc": "white", "virus": "green",
               "bacteria": "amber", "neuron": "cyan", "lungs": "pink",
               "kidney": "red", "brain": "pink", "syringe": "cyan",
               "pill": "amber", "drop": "cyan", "bone": "gray",
               "molecule": "cyan", "cell": "cyan", "eye": "cyan"}
_ICONS = tuple(_ICON_COLOR)


def _expand_icon(e):
    """A ready-made medical drawing = a handful of ordinary elements. All of
    them carry gc (the icon centre) so pulse/spin/orbit move them together."""
    import math
    name, x, y, s = e["name"], e["x"], e["y"], e["r"]
    at, anim, col, rot = e["at"], e["anim"], e["color"], e["rot"]
    cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    out = []

    def P(u, v):
        return [x + (u * cr - v * sr) * s, y + (u * sr + v * cr) * s]

    def add(shape, color=None, dt=0.0, **kw):
        kw.setdefault("gc", [x, y])
        d = _el(shape, color or col, at + dt, anim, **kw)
        out.append(d)

    def circ(u, v, rr, color=None, dt=0.0, fill=False, width=2.4):
        px, py = P(u, v)
        add("circle", color, dt, x=px, y=py, r=max(0.8, rr * s), fill=fill,
            width=width)

    def line(pts, color=None, dt=0.0, smooth=False, width=2.4, arrow=False):
        add("arrow" if arrow else "line", color, dt,
            points=[P(a, b) for a, b in pts], smooth=smooth, width=width)

    def poly(pts, color=None, dt=0.0, fill=True, smooth=True, width=2.6):
        add("polygon", color, dt, points=[P(a, b) for a, b in pts],
            fill=fill, smooth=smooth, width=width)

    def cap(u, v, w, h, color=None, dt=0.0, fill=True, r0=0.0, width=2.6):
        px, py = P(u, v)
        add("capsule", color, dt, x=px, y=py, w=w * s, h=h * s, fill=fill,
            rot=rot + r0, width=width)

    if name == "heart":
        add("heart", "red", x=x, y=y, r=s, fill=True, width=3.2)
        line([(-.3, -.55), (-.35, -1.05), (-.6, -1.3)], "cyan", .05, True)
        line([(.3, -.6), (.4, -1.1), (.7, -1.25)], "pink", .08, True)
    elif name == "rbc":
        circ(0, 0, 1.0, None, 0, True, 3)
        circ(0, 0, .42, "pink", .05, False, 2)
    elif name == "wbc":
        circ(0, 0, 1.0, "white", 0, True, 2.8)
        for i, (u, v, rr) in enumerate(((-.3, -.12, .3), (.2, -.32, .27),
                                        (.28, .22, .29))):
            circ(u, v, rr, "violet", .04 + .03 * i, True, 2.2)
        for u, v in ((-.6, .45), (-.55, -.5), (.65, -.05)):
            circ(u, v, .06, "gray", .12, True, 1.6)
    elif name == "virus":
        circ(0, 0, .6, None, 0, True, 3)
        for i in range(10):
            a = 2 * math.pi * i / 10
            line([(.6 * math.cos(a), .6 * math.sin(a)),
                  (1.0 * math.cos(a), 1.0 * math.sin(a))], None,
                 .03 + .01 * i, False, 2.2)
            circ(1.08 * math.cos(a), 1.08 * math.sin(a), .1, "amber",
                 .06 + .01 * i, True, 1.6)
        circ(-.1, -.1, .2, "white", .1, False, 1.6)
    elif name == "bacteria":
        cap(0, 0, 1.7, .72, None, 0, True)
        line([(-.85, 0), (-1.15, -.25), (-1.4, .1), (-1.7, -.2)], "gray",
             .06, True, 2)
        for u, v in ((-.3, .0), (.2, .1), (.4, -.12)):
            circ(u, v, .08, "white", .1, True, 1.6)
    elif name == "neuron":
        for a, b in (((-.5, .1), (-1.0, -.55)), ((-.5, .1), (-1.05, .4)),
                     ((-.5, .1), (-.7, .85)), ((-.5, .1), (-.55, -.9))):
            line([a, ((a[0] + b[0]) / 2 + .05, (a[1] + b[1]) / 2 - .08), b],
                 "violet", .02, True, 2)
        line([(-.25, .1), (.2, .12), (.55, -.05), (.95, .05)], "cyan", .1,
             True, 2.6)
        for v in (-.3, 0.05, .4):
            circ(1.0, v, .09, "amber", .2, True, 1.6)
            line([(.95, .05), (1.0, v)], "amber", .18, False, 1.6)
        circ(-.5, .1, .32, None, 0, True, 2.8)
        circ(-.5, .1, .12, "amber", .08, True, 1.8)
    elif name == "lungs":
        left = [(-.12, -.55), (-.5, -.4), (-.85, .1), (-.8, .7), (-.45, .85),
                (-.15, .55)]
        poly(left, None, 0, True)
        poly([(-u, v) for u, v in left], None, .02, True)
        line([(0, -1.0), (0, -.25)], "white", .06, False, 3)
        line([(0, -.25), (-.4, .15)], "white", .1, False, 2.4)
        line([(0, -.25), (.4, .15)], "white", .1, False, 2.4)
    elif name == "kidney":
        pts = []
        for i in range(14):
            t = 2 * math.pi * i / 14
            pts.append((.62 * math.cos(t) + .4 * math.exp(-((t - math.pi)
                        / .6) ** 2), .95 * math.sin(t)))
        poly(pts, None, 0, True)
        line([(-.25, .02), (-.7, .25), (-.78, .9)], "amber", .08, True, 2.6)
        line([(-.25, -.1), (-.75, -.15), (-.95, -.6)], "cyan", .1, True, 2.4)
    elif name == "brain":
        pts = [(1.0 * math.cos(2 * math.pi * i / 16) * (1 + .07 *
               math.sin(5 * 2 * math.pi * i / 16)),
               .78 * math.sin(2 * math.pi * i / 16) * (1 + .07 *
               math.sin(5 * 2 * math.pi * i / 16))) for i in range(16)]
        poly(pts, None, 0, True)
        line([(0, -.75), (.05, -.2), (-.03, .3), (.04, .74)], "white", .08,
             True, 1.8)
        line([(-.7, -.1), (-.5, -.35), (-.3, -.1), (-.15, -.4)], "white",
             .1, True, 1.8)
        line([(.15, .2), (.35, -.05), (.55, .25), (.72, 0)], "white", .12,
             True, 1.8)
        line([(-.65, .35), (-.45, .15), (-.25, .4)], "white", .14, True, 1.8)
    elif name == "syringe":
        add("rect", None, 0, x=P(0, 0)[0] - .55 * s, y=P(0, 0)[1] - .25 * s,
            w=1.1 * s, h=.5 * s, round=True, fill=True, rot=rot, width=2.8)
        line([(-.55, 0), (-.95, 0)], "gray", .05, False, 3)
        line([(-.95, -.3), (-.95, .3)], "gray", .06, False, 3.4)
        line([(.55, 0), (1.3, 0)], "white", .08, False, 2)
        for u in (-.3, 0, .3):
            line([(u, -.25), (u, -.1)], "white", .1, False, 1.4)
        line([(-.5, 0), (.4, 0)], "amber", .12, False, 4)
    elif name == "pill":
        cap(0, 0, 1.9, .78, None, 0, True, 40)
        ux, uy = -math.sin(math.radians(40)) * .36, \
            math.cos(math.radians(40)) * .36
        line([(-ux, -uy), (ux, uy)], "white", .08, False, 1.8)
    elif name == "drop":
        add("drop", None, 0, x=x, y=y, r=s, fill=True, width=3, rot=rot)
        circ(-.25, .25, .15, "white", .1, False, 1.8)
    elif name == "bone":
        add("rect", "white", 0, x=P(0, 0)[0] - .72 * s, y=P(0, 0)[1] - .15 * s,
            w=1.44 * s, h=.3 * s, fill=True, rot=rot, width=2.4)
        for u, v in ((-.78, -.2), (-.78, .2), (.78, -.2), (.78, .2)):
            circ(u, v, .22, "white", .04, True, 2.4)
    elif name == "molecule":
        atoms = ((0, 0, .3, "cyan"), (.75, -.45, .22, "amber"),
                 (-.75, -.45, .22, "pink"), (0, .85, .22, "green"),
                 (-.85, .4, .2, "violet"))
        for u, v, rr, c in atoms[1:]:
            line([(0, 0), (u, v)], "gray", .0, False, 2.6)
        for i, (u, v, rr, c) in enumerate(atoms):
            circ(u, v, rr, c, .05 + .03 * i, True, 2.2)
    elif name == "cell":
        circ(0, 0, 1.0, None, 0, False, 3)
        circ(-.2, -.1, .38, "amber", .05, True, 2.4)
        circ(-.2, -.1, .12, "white", .08, True, 1.8)
        cap(.5, .38, .46, .22, "green", .1, True, 30, 2)
        cap(.42, -.5, .4, .2, "green", .12, True, -40, 2)
        for u, v in ((-.6, .5), (-.1, .65), (.1, .1), (-.65, -.5)):
            circ(u, v, .05, "violet", .15, True, 1.4)
    elif name == "eye":
        poly([(-1, 0), (-.55, -.5), (.55, -.5), (1, 0), (.55, .5),
              (-.55, .5)], None, 0, False, True, 3)
        circ(0, 0, .42, "cyan" if col != "cyan" else "violet", .05, True, 2.4)
        circ(0, 0, .17, "white", .08, True, 2)
        circ(-.12, -.14, .06, "gray", .1, True, 1.4)
    return out


def _validate_drawing(raw):
    """Clean the elements Gemini designed. Returns a list, or None when
    there is nothing worth drawing (the scene then becomes a picture)."""
    if not isinstance(raw, list):
        return None
    out = []
    count = max(1, len(raw))
    n_icons = n_solids = 0
    for i, e in enumerate(raw[:30]):
        if not isinstance(e, dict):
            continue
        shape = str(e.get("shape") or "").lower()
        if shape not in _SHAPES:
            continue
        if shape in _SOLIDS and (not USE_3D or n_solids >= 3):
            continue
        color = str(e.get("color") or "").lower()
        anim = str(e.get("anim") or "").lower()
        if shape == "icon":
            name = str(e.get("name") or "").lower()
            if name not in _ICONS or n_icons >= 3:
                continue
            color = color if color in COLORS else _ICON_COLOR[name]
            if anim not in _ANIMS or anim in ("draw", "flow", "grow"):
                anim = "pop"
        else:
            color = color if color in COLORS else "cyan"
            if shape in _SOLIDS:
                if anim not in _ANIMS or anim in ("draw", "flow", "grow",
                                                  ""):
                    anim = "spin"
            elif anim not in _ANIMS:
                anim = "fade" if shape in ("text", "dots") else "draw"
            if shape == "text" and anim in ("draw", "flow", "grow", "spin"):
                anim = "fade"
            if shape == "dots" and anim in ("draw", "grow"):
                anim = "fade"
        el = {"shape": shape, "color": color, "anim": anim,
              "at": _num(e.get("at"), 0, 0.88, 0.8 * i / count),
              "fill": bool(e.get("fill")),
              "width": _num(e.get("width"), 1, 5, 2.6),
              "smooth": bool(e.get("smooth")),
              "round": bool(e.get("round")),
              "rot": _num(e.get("rot"), -360, 360, 0.0),
              "solid": bool(e.get("solid"))}
        if shape == "circle":
            el.update(x=_num(e.get("x"), 0, 100, 50),
                      y=_num(e.get("y"), 0, 100, 50),
                      r=_num(e.get("r"), 1, 48, 10))
        elif shape == "ellipse":
            el.update(x=_num(e.get("x"), 0, 100, 50),
                      y=_num(e.get("y"), 0, 100, 50),
                      rx=_num(e.get("rx"), 1, 48, 15),
                      ry=_num(e.get("ry"), 1, 48, 10))
        elif shape == "rect":
            el.update(x=_num(e.get("x"), 0, 100, 30),
                      y=_num(e.get("y"), 0, 100, 30),
                      w=_num(e.get("w"), 2, 96, 30),
                      h=_num(e.get("h"), 2, 96, 20))
        elif shape in ("line", "arrow"):
            pts = _points(e.get("points"), 2)
            if not pts:
                continue
            el["points"] = pts
        elif shape == "polygon":
            pts = _points(e.get("points"), 3)
            if not pts:
                continue
            el["points"] = pts
        elif shape == "text":
            txt = _asc(e.get("text"), 16)
            if not txt:
                continue
            el.update(x=_num(e.get("x"), 0, 100, 50),
                      y=_num(e.get("y"), 0, 100, 50), text=txt,
                      size=_num(e.get("size"), 5, 8, 5.5))
        elif shape in ("triangle", "star", "heart", "cross", "drop", "ngon",
                       "arc", "wedge", "spiral", "dots") or shape in _SOLIDS \
                or shape == "icon":
            el.update(x=_num(e.get("x"), 0, 100, 50),
                      y=_num(e.get("y"), 0, 100, 50),
                      r=_num(e.get("r"), 3 if shape in _SOLIDS or
                             shape == "icon" else 1, 48,
                             18 if shape == "icon" else
                             16 if shape in _SOLIDS else 12))
            if shape == "ngon":
                el["n"] = int(_num(e.get("n"), 3, 12, 6))
            elif shape == "star":
                el["n"] = int(_num(e.get("n"), 4, 8, 5))
            elif shape in ("arc", "wedge"):
                el["a0"] = _num(e.get("a0"), -720, 720, 0)
                el["a1"] = _num(e.get("a1"), -720, 720,
                                180 if shape == "arc" else 120)
            elif shape == "spiral":
                el["turns"] = _num(e.get("turns"), 1, 5, 2.5)
            elif shape == "dots":
                el["n"] = int(_num(e.get("n"), 3, 30, 14))
            elif shape in _SOLIDS:
                el.update(h=_num(e.get("h"), 0, 90, 0),
                          n=int(_num(e.get("n"), 3, 12, 6)),
                          tilt=_num(e.get("tilt"), -80, 80, 22),
                          turns=_num(e.get("turns"), 1, 5, 2.5))
                if "rot" not in e:
                    el["rot"] = 25.0
                n_solids += 1
            elif shape == "icon":
                el["name"] = name
        elif shape == "wave":
            kind = str(e.get("kind") or "sine").lower()
            el.update(x=_num(e.get("x"), 0, 100, 50),
                      y=_num(e.get("y"), 0, 100, 50),
                      w=_num(e.get("w"), 10, 96, 60),
                      h=_num(e.get("h"), 1, 40, 10),
                      kind=kind if kind in ("sine", "ecg", "square",
                                            "zigzag") else "sine",
                      cycles=_num(e.get("cycles"), 1, 8, 3))
        elif shape == "capsule":
            el.update(x=_num(e.get("x"), 0, 100, 50),
                      y=_num(e.get("y"), 0, 100, 50),
                      w=_num(e.get("w"), 4, 96, 30),
                      h=_num(e.get("h"), 2, 60, 12))
        if anim == "move":
            to = e.get("to")
            if isinstance(to, (list, tuple)) and len(to) >= 2:
                el["to"] = [_num(to[0], -60, 60, 0), _num(to[1], -60, 60, 0)]
            else:
                el["anim"] = "fade"
        if anim == "orbit":
            ar = e.get("around")
            if isinstance(ar, (list, tuple)) and len(ar) >= 2:
                el["around"] = [_num(ar[0], 0, 100, 50),
                                _num(ar[1], 0, 100, 50)]
            else:
                el["around"] = [50.0, 50.0]
        if shape == "icon":
            n_icons += 1
            sub = _expand_icon(el)
            for sd in sub:
                if anim == "orbit":
                    sd["around"] = el["around"]
                if anim == "move" and "to" in el:
                    sd["to"] = el["to"]
                if anim == "move" and "to" not in el:
                    sd["anim"] = "fade"
            out.extend(sub)
        else:
            out.append(el)
        if len(out) >= MAX_ELEMENTS:
            out = out[:MAX_ELEMENTS]
            break
    shapes = [e for e in out if e["shape"] != "text"]
    if len(shapes) >= 2 or any(e["shape"] in _SOLIDS for e in out):
        return out
    return None


# ----------------------------------------------------------- chart scenes
def _chart_elements(vis):
    """bar / pie / line chart (real numbers from the lecture) made of
    ordinary drawing elements. Returns a list or None."""
    import math
    kind = str(vis.get("kind") or "bar").lower()
    items = []
    for it in (vis.get("items") or [])[:6]:
        if not isinstance(it, dict):
            continue
        lab = _asc(it.get("label"), 8)
        try:
            val = float(it.get("value"))
        except (TypeError, ValueError):
            continue
        if val != val or val < 0 or val > 1e12 or not lab:
            continue
        items.append((lab, val))
    n = len(items)
    pal = ["cyan", "amber", "green", "pink", "violet", "red"]
    els = []

    def fmt(v):
        return ("%g" % round(v, 1))[:7]

    def txt(x, y, s, color="white", at=0.5):
        els.append(_el("text", color, at, "fade", x=x, y=y, text=s, size=5.2))

    if kind == "pie":
        items = items[:5]
        n = len(items)
        tot = sum(v for _, v in items)
        if n < 2 or tot <= 0:
            return None
        a = -90.0
        for i, (lab, v) in enumerate(items):
            sweep = 360.0 * v / tot
            els.append(_el("wedge", pal[i], 0.05 + 0.1 * i, "draw",
                           x=50, y=50, r=26, a0=a, a1=a + sweep, fill=True,
                           solid=True, width=2.4))
            mid = math.radians(a + sweep / 2)
            if sweep >= 40:
                txt(50 + 16 * math.cos(mid), 50 + 16 * math.sin(mid),
                    "%d%%" % round(100 * v / tot), "white", 0.3 + 0.1 * i)
            txt(50 + 39 * math.cos(mid), 50 + 38 * math.sin(mid), lab,
                pal[i], 0.35 + 0.1 * i)
            a += sweep
        return els
    if kind == "line":
        items = items[:6]
        n = len(items)
        mx = max([v for _, v in items] or [0])
        if n < 3 or mx <= 0:
            return None
        els.append(_el("line", "gray", 0, "draw",
                       points=[[8, 78], [92, 78]], width=2))
        els.append(_el("line", "gray", 0, "draw",
                       points=[[8, 78], [8, 18]], width=2))
        pts = []
        for i, (lab, v) in enumerate(items):
            px = 16 + 68.0 * i / (n - 1)
            py = 78 - 48.0 * v / mx
            pts.append([px, py])
        els.append(_el("line", "cyan", 0.08, "draw", points=pts, width=3.4))
        for i, ((lab, v), (px, py)) in enumerate(zip(items, pts)):
            els.append(_el("circle", "amber", 0.25 + 0.1 * i, "pop", x=px,
                           y=py, r=2.6, fill=True, width=2))
            txt(px, max(12, py - 7), fmt(v), "white", 0.3 + 0.1 * i)
            txt(px, 87, lab[:6], "gray", 0.2)
        return els
    items = items[:5]                                   # bar chart
    n = len(items)
    mx = max([v for _, v in items] or [0])
    if n < 2 or mx <= 0:
        return None
    els.append(_el("line", "gray", 0, "draw", points=[[8, 78], [92, 78]],
                   width=2))
    slot = 82.0 / n
    for i, (lab, v) in enumerate(items):
        cx = 9 + slot * (i + 0.5)
        h = max(2.0, 54.0 * v / mx)
        els.append(_el("rect", pal[i], 0.1 + 0.12 * i, "grow",
                       x=cx - slot * 0.27, y=78 - h, w=slot * 0.54, h=h,
                       fill=True, solid=True, width=2.4))
        txt(cx, max(11, 78 - h - 5), fmt(v), "white", 0.3 + 0.12 * i)
        txt(cx, 87, lab[:max(3, int(slot / 3.1))], "gray", 0.2)
    return els


# ------------------------------------------------------------- geometry
def _closed(shape):
    return shape in _CLOSED


def _chaikin(pts, rounds=3):
    for _ in range(rounds):
        new = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            new.append([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]])
            new.append([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]])
        new.append(pts[-1])
        pts = new
    return pts


def _chaikin_closed(pts, rounds=3):
    pts = [list(p) for p in pts]
    for _ in range(rounds):
        new = []
        for i, a in enumerate(pts):
            b = pts[(i + 1) % len(pts)]
            new.append([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]])
            new.append([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]])
        pts = new
    return pts


def _arc_pts(x, y, rx, ry, a0, a1, step=6.0):
    import math
    n = max(2, int(abs(a1 - a0) / step) + 1)
    return [[x + rx * math.cos(math.radians(a0 + (a1 - a0) * i / (n - 1))),
             y + ry * math.sin(math.radians(a0 + (a1 - a0) * i / (n - 1)))]
            for i in range(n)]


_ECG = ((0, 0), (.1, 0), (.16, -.15), (.22, 0), (.3, 0), (.34, .12),
        (.38, -1.0), (.43, .35), (.47, 0), (.58, 0), (.66, -.25), (.74, 0),
        (1, 0))


def _wave_pts(el):
    import math
    x, y, w, h, cyc = el["x"], el["y"], el["w"], el["h"], el["cycles"]
    kind = el["kind"]
    pts = []
    if kind == "ecg":
        n = max(1, int(round(cyc)))
        for c in range(n):
            for u, v in _ECG[(1 if c else 0):]:
                pts.append([x - w / 2 + w * (c + u) / n, y + h * v])
    elif kind == "square":
        n = max(2, int(round(cyc * 2)))
        for i in range(n):
            lv = -h if i % 2 == 0 else h
            pts.append([x - w / 2 + w * i / n, y + lv])
            pts.append([x - w / 2 + w * (i + 1) / n, y + lv])
    elif kind == "zigzag":
        n = max(2, int(round(cyc * 2)))
        for i in range(n + 1):
            pts.append([x - w / 2 + w * i / n, y + (h if i % 2 else -h)])
    else:
        n = 64
        for i in range(n + 1):
            u = i / float(n)
            pts.append([x - w / 2 + w * u,
                        y - h * math.sin(2 * math.pi * cyc * u)])
    return pts


def _outline(el):
    """The shape as a polyline in canvas units (closed shapes repeat the
    first point)."""
    import math
    sh = el["shape"]
    pts = None
    if sh in ("circle", "ellipse"):
        rx = el["r"] if sh == "circle" else el["rx"]
        ry = el["r"] if sh == "circle" else el["ry"]
        pts = [[el["x"] + rx * math.cos(2 * math.pi * i / 72),
                el["y"] + ry * math.sin(2 * math.pi * i / 72)]
               for i in range(73)]
    elif sh == "rect":
        x, y, w, h = el["x"], el["y"], el["w"], el["h"]
        if not el["round"]:
            pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]
        else:
            cr = min(w, h) * 0.22
            pts = []
            for cx, cy, a0 in ((x + w - cr, y + cr, -90),
                               (x + w - cr, y + h - cr, 0),
                               (x + cr, y + h - cr, 90),
                               (x + cr, y + cr, 180)):
                for k in range(7):
                    a = math.radians(a0 + 90 * k / 6)
                    pts.append([cx + cr * math.cos(a), cy + cr * math.sin(a)])
            pts = pts + [pts[0]]
    elif sh in ("polygon", "line", "arrow"):
        pts = [list(p) for p in el["points"]]
        if sh == "polygon":
            if el.get("smooth") and len(pts) >= 3:
                pts = _chaikin_closed(pts)
            pts = pts + [pts[0]]
        elif el["smooth"]:
            pts = _chaikin(pts)
    elif sh in ("triangle", "ngon", "star"):
        n = 3 if sh == "triangle" else el.get("n", 5 if sh == "star" else 6)
        x, y, r = el["x"], el["y"], el["r"]
        pts = []
        if sh == "star":
            for i in range(n * 2):
                rr = r if i % 2 == 0 else r * 0.45
                a = -math.pi / 2 + math.pi * i / n
                pts.append([x + rr * math.cos(a), y + rr * math.sin(a)])
        else:
            for i in range(n):
                a = -math.pi / 2 + 2 * math.pi * i / n
                pts.append([x + r * math.cos(a), y + r * math.sin(a)])
        pts.append(pts[0])
    elif sh == "heart":
        x, y, r = el["x"], el["y"], el["r"]
        pts = []
        for i in range(49):
            t = 2 * math.pi * i / 48
            hx = 16 * math.sin(t) ** 3
            hy = (13 * math.cos(t) - 5 * math.cos(2 * t)
                  - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append([x + r * hx / 17.0, y - r * (hy - 2.0) / 17.0])
    elif sh == "cross":
        x, y, r = el["x"], el["y"], el["r"]
        a = r * 0.34
        pts = [[x - a, y - r], [x + a, y - r], [x + a, y - a],
               [x + r, y - a], [x + r, y + a], [x + a, y + a],
               [x + a, y + r], [x - a, y + r], [x - a, y + a],
               [x - r, y + a], [x - r, y - a], [x - a, y - a],
               [x - a, y - r]]
    elif sh == "arc":
        pts = _arc_pts(el["x"], el["y"], el["r"], el["r"], el["a0"],
                       el["a1"])
    elif sh == "wedge":
        pts = [[el["x"], el["y"]]] + _arc_pts(
            el["x"], el["y"], el["r"], el["r"], el["a0"], el["a1"]) \
            + [[el["x"], el["y"]]]
    elif sh == "wave":
        pts = _wave_pts(el)
    elif sh == "spiral":
        x, y, r, turns = el["x"], el["y"], el["r"], el["turns"]
        n = int(30 * turns) + 2
        pts = [[x + r * (i / (n - 1.0)) * math.cos(2 * math.pi * turns * i
                                                    / (n - 1.0)),
                y + r * (i / (n - 1.0)) * math.sin(2 * math.pi * turns * i
                                                    / (n - 1.0))]
               for i in range(n)]
    elif sh == "capsule":
        x, y = el["x"], el["y"]
        h = min(el["h"], el["w"])
        w = max(el["w"], h)
        c = (w - h) / 2.0
        pts = _arc_pts(x + c, y, h / 2.0, h / 2.0, -90, 90, 15) + \
            _arc_pts(x - c, y, h / 2.0, h / 2.0, 90, 270, 15)
        pts.append(pts[0])
    elif sh == "drop":
        x, y, r = el["x"], el["y"], el["r"]
        pts = []
        for i in range(49):
            t = 2 * math.pi * i / 48
            pts.append([x + r * 0.95 * math.sin(t) * math.sin(t / 2),
                        y - r * 1.05 * math.cos(t) + r * 0.1])
    elif sh == "dots" or sh in _SOLIDS:
        x, y, r = el["x"], el["y"], el["r"]
        pts = [[x - r, y - r], [x + r, y - r], [x + r, y + r],
               [x - r, y + r], [x - r, y - r]]
    else:
        pts = [[0, 0], [1, 1]]
    rot = el.get("rot") or 0.0
    if rot and sh not in _SOLIDS and sh != "dots":
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        pts = [[cx + (p[0] - cx) * ca - (p[1] - cy) * sa,
                cy + (p[0] - cx) * sa + (p[1] - cy) * ca] for p in pts]
    return pts


def _fit_drawing(els):
    """Scale the whole drawing down (never up) when it leaves the canvas."""
    xs, ys = [], []
    for e in els:
        if e["shape"] == "text":
            continue
        for x, y in _outline(e):
            xs.append(x)
            ys.append(y)
    if not xs:
        return
    lo_x, hi_x, lo_y, hi_y = min(xs), max(xs), min(ys), max(ys)
    span = max(hi_x - lo_x, hi_y - lo_y)
    k = min(1.0, 84.0 / span) if span > 0 else 1.0
    if k >= 0.999 and lo_x >= 3 and hi_x <= 97 and lo_y >= 3 and hi_y <= 97:
        return
    cx, cy = (lo_x + hi_x) / 2, (lo_y + hi_y) / 2

    def fx(x):
        return 50 + (x - cx) * k

    def fy(y):
        return 50 + (y - cy) * k
    for e in els:
        if "x" in e:
            e["x"] = fx(e["x"])
        if "y" in e:
            e["y"] = fy(e["y"])
        for key in ("r", "rx", "ry", "w", "h"):
            if key in e:
                e[key] *= k
        if "points" in e:
            e["points"] = [[fx(a), fy(b)] for a, b in e["points"]]
        for key in ("gc", "around"):
            if key in e:
                e[key] = [fx(e[key][0]), fy(e[key][1])]


def _ease_out(u):
    u = max(0.0, min(1.0, u))
    return 1 - (1 - u) ** 3


def _ease_back(u):
    u = max(0.0, min(1.0, u))
    c1 = 1.70158
    return 1 + (c1 + 1) * (u - 1) ** 3 + c1 * (u - 1) ** 2


def _cut(pts, frac):
    """First `frac` of a polyline (by length) and its end point."""
    import math
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    total = sum(seg)
    if total <= 0 or frac >= 1:
        return pts, pts[-1]
    goal, run, out = total * frac, 0.0, [pts[0]]
    for (a, b), d in zip(zip(pts, pts[1:]), seg):
        if run + d >= goal:
            u = (goal - run) / d if d else 0
            end = [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]
            out.append(end)
            return out, end
        out.append(b)
        run += d
    return pts, pts[-1]


def _at_length(pts, frac):
    import math
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    total = sum(seg)
    goal, run = total * (frac % 1.0), 0.0
    for (a, b), d in zip(zip(pts, pts[1:]), seg):
        if run + d >= goal and d:
            u = (goal - run) / d
            return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]
        run += d
    return pts[-1]


def _prep_drawing(els):
    import random
    for i, e in enumerate(els):
        e["_pts"] = _outline(e) if e["shape"] != "text" else None
        if e["shape"] == "dots":
            rnd = random.Random(1000 + i * 7 + int(e["x"] * 3 + e["y"]))
            dl = []
            for _ in range(e["n"]):
                import math
                a = rnd.random() * 2 * math.pi
                rr = math.sqrt(rnd.random())
                dl.append((rr * math.cos(a), rr * math.sin(a),
                           rnd.random() * 6.28, rnd.random() * 6.28,
                           0.6 + rnd.random() * 1.1))
            e["_dots"] = dl
    return els


# ------------------------------------------------------------- 3D solids
_LIGHT = (-0.42, 0.66, 0.62)


def _mul(col, f):
    return (max(0, min(255, int(col[0] * f))),
            max(0, min(255, int(col[1] * f))),
            max(0, min(255, int(col[2] * f))))


def _spin3(p, ca, sa, ct, st):
    """Turn a point round the vertical axis, then tilt it towards the
    viewer. y is UP, z points to the viewer."""
    x, y, z = p
    x1 = x * ca + z * sa
    z1 = -x * sa + z * ca
    return x1, y * ct - z1 * st, y * st + z1 * ct


def _lit(n):
    d = n[0] * _LIGHT[0] + n[1] * _LIGHT[1] + n[2] * _LIGHT[2]
    return 0.30 + 0.70 * max(0.0, d)


def _solid_mesh(e):
    """(vertices, faces) of a solid in unit-free local coordinates.
    faces = (vertex indexes, normal). Convex solids are culled by normal."""
    import math
    sh, r = e["shape"], e["r"]
    n_side = 10 if LOW else 14
    if sh == "cube":
        a = r * 0.58
        v = [(sx * a, sy * a, sz * a) for sx in (-1, 1) for sy in (-1, 1)
             for sz in (-1, 1)]
        idx = {(sx, sy, sz): i for i, (sx, sy, sz) in enumerate(
            [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1)
             for sz in (-1, 1)])}
        def q(*c):
            return [idx[k] for k in c]
        f = [(q((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)), (1, 0, 0)),
             (q((-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)),
              (-1, 0, 0)),
             (q((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)), (0, 1, 0)),
             (q((-1, -1, 1), (-1, -1, -1), (1, -1, -1), (1, -1, 1)),
              (0, -1, 0)),
             (q((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), (0, 0, 1)),
             (q((1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)),
              (0, 0, -1))]
        return v, f, True
    if sh in ("cylinder", "cone", "pyramid", "prism"):
        n = {"pyramid": 4, "prism": int(e.get("n", 6))}.get(sh, n_side)
        rb = r * (0.8 if sh == "pyramid" else 0.7 if sh == "cone" else 0.6)
        rt = 0.0 if sh in ("cone", "pyramid") else rb
        h = e.get("h") or (1.7 * r)
        off = math.pi / 4 if sh == "pyramid" else 0.0
        v = []
        for i in range(n):
            a = off + 2 * math.pi * i / n
            v.append((rb * math.cos(a), -h / 2, rb * math.sin(a)))
        for i in range(n):
            a = off + 2 * math.pi * i / n
            v.append((rt * math.cos(a), h / 2, rt * math.sin(a)))
        f = []
        slope = (rb - rt) / float(h)
        for i in range(n):
            j = (i + 1) % n
            am = off + 2 * math.pi * (i + 0.5) / n
            nn = (math.cos(am), slope, math.sin(am))
            ln = math.sqrt(nn[0] ** 2 + nn[1] ** 2 + nn[2] ** 2)
            f.append(([i, j, n + j, n + i],
                      (nn[0] / ln, nn[1] / ln, nn[2] / ln)))
        if rt > 0:
            f.append((list(range(n, 2 * n))[::-1], (0, 1, 0)))
        f.append((list(range(n)), (0, -1, 0)))
        return v, f, True
    if sh == "torus":
        U, V = (12, 6) if LOW else (16, 8)
        R, rr = r * 0.66, r * 0.3
        v = []
        for i in range(U):
            u = 2 * math.pi * i / U
            for j in range(V):
                t = 2 * math.pi * j / V
                v.append(((R + rr * math.cos(t)) * math.cos(u),
                          rr * math.sin(t),
                          (R + rr * math.cos(t)) * math.sin(u)))
        f = []
        for i in range(U):
            for j in range(V):
                i2, j2 = (i + 1) % U, (j + 1) % V
                um = 2 * math.pi * (i + 0.5) / U
                tm = 2 * math.pi * (j + 0.5) / V
                f.append(([i * V + j, i2 * V + j, i2 * V + j2, i * V + j2],
                          (math.cos(tm) * math.cos(um), math.sin(tm),
                           math.cos(tm) * math.sin(um))))
        return v, f, False
    return [], [], True


def _draw_solid(md, e, lt, k, alpha, scale, off, size):
    """One 3D solid at time lt, drawn with flat shading (painter's
    algorithm) straight onto the layer md."""
    import math
    sh, col = e["shape"], COLORS[e["color"]]
    kk = k * scale
    cx, cy = (e["x"] + off[0]) * k, (e["y"] + off[1]) * k
    spin = 55.0 * lt if e["anim"] == "spin" else 0.0
    a = math.radians(e["rot"] + spin)
    ca, sa = math.cos(a), math.sin(a)
    tl = math.radians(e["tilt"])
    ct, st = math.cos(tl), math.sin(tl)
    ew = max(1, int(1.1 * SS * size / 360.0 * 1.6))
    dim = alpha

    def scr(p):
        x, y, z = _spin3(p, ca, sa, ct, st)
        return (cx + x * kk, cy - y * kk), z

    if sh in ("sphere", "globe"):
        R = e["r"] * kk
        steps = 11 if LOW else 15
        for i in range(steps):
            u = i / (steps - 1.0)
            rr = R * (1 - 0.88 * u)
            ox, oy = -0.32 * R * u, -0.36 * R * u
            c = _mul(col, (0.22 + 0.95 * u) * dim)
            md.ellipse((cx + ox - rr, cy + oy - rr, cx + ox + rr,
                        cy + oy + rr), fill=c + (255,))
        if sh == "sphere":
            for i in range(7):                       # spots turn with it
                ph = 2.399963 * i
                yy = 1 - 2 * (i + 0.5) / 7.0
                rr0 = math.sqrt(max(0.0, 1 - yy * yy))
                p = (rr0 * math.cos(ph) * e["r"], yy * e["r"],
                     rr0 * math.sin(ph) * e["r"])
                (sx, sy), z = scr(p)
                if z > 0.12 * e["r"]:
                    sr = max(1.5, 0.1 * R * (0.5 + z / e["r"]))
                    md.ellipse((sx - sr, sy - sr, sx + sr, sy + sr),
                               fill=_mul(col, 0.45 * dim) + (255,))
        else:
            lc = _mul(col, 1.25 * dim) + (255,)
            step = 2 if LOW else 1
            for j in range(0, 12, step):
                lam = math.pi * j / 12.0
                run = []
                for q in range(0, 37):
                    ph = -math.pi / 2 + math.pi * q / 36.0
                    p = (e["r"] * math.cos(ph) * math.cos(lam),
                         e["r"] * math.sin(ph),
                         e["r"] * math.cos(ph) * math.sin(lam))
                    (sx, sy), z = scr(p)
                    if z > 0:
                        run.append((sx, sy))
                    else:
                        if len(run) > 1:
                            md.line(run, fill=lc, width=ew)
                        run = []
                if len(run) > 1:
                    md.line(run, fill=lc, width=ew)
                lam += math.pi
                run = []
                for q in range(0, 37):
                    ph = -math.pi / 2 + math.pi * q / 36.0
                    p = (e["r"] * math.cos(ph) * math.cos(lam),
                         e["r"] * math.sin(ph),
                         e["r"] * math.cos(ph) * math.sin(lam))
                    (sx, sy), z = scr(p)
                    if z > 0:
                        run.append((sx, sy))
                    else:
                        if len(run) > 1:
                            md.line(run, fill=lc, width=ew)
                        run = []
                if len(run) > 1:
                    md.line(run, fill=lc, width=ew)
            for lat in ((-40, 0, 40) if LOW else (-60, -30, 0, 30, 60)):
                ph = math.radians(lat)
                run = []
                for q in range(0, 37):
                    lam = 2 * math.pi * q / 36.0
                    p = (e["r"] * math.cos(ph) * math.cos(lam),
                         e["r"] * math.sin(ph),
                         e["r"] * math.cos(ph) * math.sin(lam))
                    (sx, sy), z = scr(p)
                    if z > 0:
                        run.append((sx, sy))
                    else:
                        if len(run) > 1:
                            md.line(run, fill=lc, width=ew)
                        run = []
                if len(run) > 1:
                    md.line(run, fill=lc, width=ew)
        return

    if sh == "helix":
        r = e["r"]
        m = 36 if LOW else 48
        turns = e.get("turns", 2.5)
        rho, half = r * 0.5, r * 1.12
        c2 = COLORS["pink"] if e["color"] != "pink" else COLORS["cyan"]
        P1, P2 = [], []
        for i in range(m + 1):
            u = i / float(m)
            th = 2 * math.pi * turns * u
            y = (0.5 - u) * 2 * half
            P1.append(scr((rho * math.cos(th), y, rho * math.sin(th))))
            P2.append(scr((rho * math.cos(th + math.pi), y,
                           rho * math.sin(th + math.pi))))
        items = []
        for i in range(m):
            items.append(((P1[i][1] + P1[i + 1][1]) / 2, "s", P1[i][0],
                          P1[i + 1][0], col, P1[i][1]))
            items.append(((P2[i][1] + P2[i + 1][1]) / 2, "s", P2[i][0],
                          P2[i + 1][0], c2, P2[i][1]))
            if i % 3 == 0:
                items.append(((P1[i][1] + P2[i][1]) / 2, "r", P1[i][0],
                              P2[i][0], COLORS["gray"], P1[i][1]))
        items.sort(key=lambda it: it[0])
        for z, kind, a0, a1, c, zz in items:
            depth = 0.5 + 0.5 * max(-1.0, min(1.0, z / rho))
            cc = _mul(c, (0.4 + 0.75 * depth) * dim) + (255,)
            if kind == "s":
                w = max(2, int(ew * (1.7 + 1.9 * depth)))
                md.line([a0, a1], fill=cc, width=w)
                rr = w * 0.5
                md.ellipse((a1[0] - rr, a1[1] - rr, a1[0] + rr, a1[1] + rr),
                           fill=cc)
            else:
                md.line([a0, a1], fill=_mul(c, (0.35 + 0.6 * depth) * dim)
                        + (255,), width=max(2, int(ew * 1.6)))
        return

    v, f, convex = _solid_mesh(e)
    pv = []
    for p in v:
        x, y, z = _spin3(p, ca, sa, ct, st)
        pv.append((cx + x * kk, cy - y * kk, z))
    faces = []
    for idxs, nrm in f:
        nx, ny, nz = _spin3(nrm, ca, sa, ct, st)
        if nz <= 0:
            continue
        faces.append((sum(pv[i][2] for i in idxs) / len(idxs), idxs,
                      _lit((nx, ny, nz))))
    faces.sort(key=lambda it: it[0])
    for z, idxs, sh_ in faces:
        pts = [(pv[i][0], pv[i][1]) for i in idxs]
        md.polygon(pts, fill=_mul(col, sh_ * 1.05 * dim) + (255,))
        md.line(pts + [pts[0]], fill=_mul(col, min(1.3, sh_ + 0.4) * dim)
                + (255,), width=ew)


_BG_CACHE = {}


def _bg_layer(N, name):
    """The static backdrop of a drawing (cached: made once per size)."""
    key = (N, name)
    if _BG_CACHE.get("key") == key:
        return _BG_CACHE["img"]
    img = Image.new("RGBA", (N, N), (0, 0, 0, 255))
    d = ImageDraw.Draw(img)
    k = N / 100.0
    if name == "grid":
        w = max(1, int(SS * N / 700.0 * 1.4))
        for i in range(10, 100, 10):
            d.line((i * k, 0, i * k, N), fill=(18, 26, 42, 255), width=w)
            d.line((0, i * k, N, i * k), fill=(18, 26, 42, 255), width=w)
    elif name == "dots":
        r = max(1.0, 0.45 * k)
        for gx in range(8, 100, 12):
            for gy in range(8, 100, 12):
                d.ellipse((gx * k - r, gy * k - r, gx * k + r, gy * k + r),
                          fill=(46, 60, 84, 255))
    elif name == "rings":
        w = max(1, int(SS * N / 700.0 * 1.4))
        for rr in (14, 28, 42, 56):
            d.ellipse((50 * k - rr * k, 50 * k - rr * k, 50 * k + rr * k,
                       50 * k + rr * k), outline=(20, 30, 48, 255), width=w)
    _BG_CACHE.clear()
    _BG_CACHE.update(key=key, img=img)
    return img


def _stars_pos():
    import random
    rnd = random.Random(4242)
    return [(rnd.random() * 100, rnd.random() * 100, rnd.random() * 6.28,
             0.8 + rnd.random() * 2.0) for _ in range(26)]


_STARS = _stars_pos()


def _draw_frame(els, t, dur, size, bg="none"):
    """One RGB frame (size x size) of the animated drawing at time t."""
    import math
    N = size * SS
    k = N / 100.0
    if bg in ("grid", "dots", "rings"):
        base = _bg_layer(N, bg).copy()
    else:
        base = Image.new("RGBA", (N, N), (0, 0, 0, 255))
    if bg == "stars":
        bd = ImageDraw.Draw(base)
        for sx, sy, ph, sp in _STARS:
            b = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * sp + ph))
            c = int(95 * b)
            rr = max(1.0, 0.5 * k * (0.6 + b))
            bd.ellipse((sx * k - rr, sy * k - rr, sx * k + rr, sy * k + rr),
                       fill=(c, c + 8, c + 22, 255))
    fills = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    glow = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    main = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    fd, gd, md = (ImageDraw.Draw(fills), ImageDraw.Draw(glow),
                  ImageDraw.Draw(main))
    for e in els:
        lt = t - e["at"] * dur
        if lt < 0:
            continue
        col = COLORS[e["color"]]
        anim, sh = e["anim"], e["shape"]
        alpha, scale, off = 1.0, 1.0, (0.0, 0.0)
        prog, rotd, ys = 1.0, 0.0, 1.0
        if anim in ("draw", "flow") and sh not in ("text", "dots") \
                and sh not in _SOLIDS:
            prog = _ease_out(lt / 1.0)
        elif anim == "pop":
            scale = max(0.01, _ease_back(lt / 0.5))
        elif anim == "grow":
            ys = max(0.02, _ease_out(lt / 0.8))
            alpha = min(1.0, lt / 0.2)
        else:
            alpha = min(1.0, lt / 0.45)
        ref = e.get("gc")
        if anim == "pulse":
            scale = 1 + 0.07 * math.sin(2 * math.pi * 1.5 * lt) * alpha
        elif anim == "move":
            u = _ease_out((lt - 0.35) / 1.6)
            off = (e["to"][0] * u, e["to"][1] * u)
        elif anim == "shake":
            off = (0.9 * math.sin(lt * 38), 0.7 * math.cos(lt * 31))
        elif anim == "spin" and sh not in _SOLIDS:
            rotd = 70.0 * lt
        elif anim == "orbit":
            ax, ay = e["around"]
            if ref:
                px, py = ref
            elif sh in ("text", "circle", "ellipse") or "x" in e:
                px, py = e.get("x", 50), e.get("y", 50)
            else:
                xs0 = [p[0] for p in e["_pts"]]
                ys0 = [p[1] for p in e["_pts"]]
                px, py = (min(xs0) + max(xs0)) / 2, (min(ys0) + max(ys0)) / 2
            rad = math.hypot(px - ax, py - ay)
            ph0 = math.atan2(py - ay, px - ax)
            ph = ph0 + 2 * math.pi * 0.28 * lt * alpha
            off = (ax + rad * math.cos(ph) - px, ay + rad * math.sin(ph) - py)
        elif anim == "bounce":
            off = (0.0, -7.0 * abs(math.sin(1.7 * lt)) * alpha)
        elif anim == "sway":
            off = (4.0 * math.sin(2.1 * lt) * alpha, 0.0)
            rotd = 4.0 * math.sin(2.1 * lt) * alpha
        elif anim == "blink":
            alpha *= 0.3 + 0.7 * (0.5 + 0.5 * math.sin(5.5 * lt))
        w = max(2, int(e["width"] * SS * size / 360.0 * 1.6))
        a255 = int(255 * alpha)

        if sh == "text":
            f = _font(e["size"] * k * scale)
            cx = (e["x"] + off[0]) * k
            cy = (e["y"] + off[1]) * k
            bb = md.textbbox((cx, cy), e["text"], font=f, anchor="mm")
            half = (bb[2] - bb[0]) / 2.0 + 0.03 * N
            cx = min(max(cx, half), N - half)       # stay inside the frame
            bb = md.textbbox((cx, cy), e["text"], font=f, anchor="mm")
            pad = 1.1 * k
            md.rounded_rectangle(
                (bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad),
                radius=pad * 1.5, fill=(0, 0, 0, int(205 * alpha)))
            md.text((cx, cy), e["text"], font=f, fill=_rgba(col, a255),
                    anchor="mm")
            continue

        if sh in _SOLIDS:
            _draw_solid(md, e, lt, k, alpha, scale, off, size)
            continue

        if sh == "dots":
            rr = max(1.6, 0.9 * k * e["width"] / 2.6)
            R = e["r"]
            for ux, uy, p1, p2, sp in e["_dots"]:
                if anim == "flow":
                    ux = ((ux + 1.0 + lt * 0.16 * sp) % 2.0) - 1.0
                dx = ux * R + 0.9 * math.sin(lt * sp * 1.7 + p1)
                dy = uy * R + 0.9 * math.cos(lt * sp * 1.3 + p2)
                px = (e["x"] + dx * scale + off[0]) * k
                py = (e["y"] + dy * scale + off[1]) * k
                md.ellipse((px - rr, py - rr, px + rr, py + rr),
                           fill=_rgba(col, a255))
            continue

        pts = e["_pts"]
        xs = [p[0] for p in pts]
        ys0 = [p[1] for p in pts]
        if ref:
            cx, cy = ref
        else:
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys0) + max(ys0)) / 2
        if rotd:
            ra = math.radians(rotd)
            cr_, sr_ = math.cos(ra), math.sin(ra)
        by = max(ys0)
        tp = []
        for x, y in pts:
            if ys < 1.0:                              # grow from the base
                y = by + (y - by) * ys
            dx, dy = (x - cx) * scale, (y - cy) * scale
            if rotd:
                dx, dy = dx * cr_ - dy * sr_, dx * sr_ + dy * cr_
            tp.append([(cx + dx + off[0]) * k, (cy + dy + off[1]) * k])
        shown, tip = _cut(tp, prog)
        if len(shown) >= 2:
            gd.line([tuple(p) for p in shown], fill=_rgba(col, int(70 * alpha)),
                    width=w * 3, joint="curve")
            md.line([tuple(p) for p in shown], fill=_rgba(col, a255),
                    width=w, joint="curve")
            r = w / 2.0
            for pt in (shown[0], shown[-1]):
                md.ellipse((pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r),
                           fill=_rgba(col, a255))
        if e["fill"] and _closed(sh) and prog >= 0.98:
            top = 175 if e.get("solid") else 80
            fa = int(top * min(1.0, (lt - 1.0) / 0.4 + 0.0)) \
                if anim in ("draw", "flow") else int(top * alpha)
            if fa > 0:
                fd.polygon([tuple(p) for p in tp],
                           fill=_rgba(col, fa))
        if sh == "arrow" and len(shown) >= 2:
            a, b = shown[-2], shown[-1]
            ang = math.atan2(b[1] - a[1], b[0] - a[0])
            hl = 5.6 * k
            for sgn in (-1, 1):
                ex = b[0] - hl * math.cos(ang - sgn * 0.5)
                ey = b[1] - hl * math.sin(ang - sgn * 0.5)
                md.line((b[0], b[1], ex, ey), fill=_rgba(col, a255),
                        width=w, joint="curve")
        if anim in ("draw", "flow") and 0 < prog < 0.995:
            r = w * 1.3
            md.ellipse((tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r),
                       fill=(255, 255, 255, 255))
        if anim == "flow" and prog > 0.6 and sh in ("line", "arrow", "wave",
                                                    "arc", "spiral"):
            for j in range(3):
                dp = _at_length(tp, lt * 0.55 + j / 3.0)
                r = w * 1.15
                md.ellipse((dp[0] - r, dp[1] - r, dp[0] + r, dp[1] + r),
                           fill=(255, 255, 255, 240))
    out = Image.alpha_composite(base, fills)
    out = Image.alpha_composite(out, glow)
    out = Image.alpha_composite(out, main)
    if SS > 1:
        out = out.resize((size, size), Image.LANCZOS)
    return out.convert("RGB")


def _bg_for(vis, k):
    b = str((vis or {}).get("bg") or "").lower()
    return b if b in _BGS else _BG_CYCLE[k % len(_BG_CYCLE)]


def _render_drawing(work, k, els, dur, bg="none"):
    """All frames of one drawing scene as PNGs. Returns the ffmpeg input
    pattern."""
    els = [dict(e) for e in els]
    _fit_drawing(els)
    _prep_drawing(els)
    # frames are made at DRAW_FPS only (ffmpeg holds each one until the
    # next): this is 2x fewer frames than FPS and the biggest saving
    n = int(dur * DRAW_FPS) + 3
    d = os.path.join(work, f"draw_{k}")
    os.makedirs(d, exist_ok=True)
    # once every entrance has finished and nothing keeps moving, the frame
    # does not change any more: it is COPIED (no drawing, no PNG encoding)
    moving = (bg == "stars" or any(
        e["anim"] in _CONT or e["shape"] in _SOLIDS and e["anim"] == "spin"
        or e["shape"] == "dots" for e in els))
    settle = max([e["at"] * dur for e in els] + [0.0]) + 2.2
    prev = None
    for i in range(n):
        t = i / float(DRAW_FPS)
        path = os.path.join(d, f"f{i:04d}.png")
        if prev and not moving and t > settle:
            try:
                os.link(prev, path)
            except OSError:
                shutil.copyfile(prev, path)
            continue
        fr = _draw_frame(els, t, dur, VS, bg)
        fr.save(path, compress_level=1)
        fr.close()
        del fr
        prev = path
    gc.collect()
    return os.path.join(d, "f%04d.png")


def _prepare_drawings(scenes, durs, work, say):
    jobs = [(k, sc) for k, sc in enumerate(scenes)
            if sc["visual"]["type"] == "drawing"]
    out = {}
    if not jobs:
        return out
    done = [0]
    if say:
        say(f"Animating the drawings 0/{len(jobs)}...")

    def one(job):
        k, sc = job
        pat = _render_drawing(work, k, sc["visual"]["elements"], durs[k],
                              _bg_for(sc["visual"], k))
        done[0] += 1
        if say:
            say(f"Animating the drawings {done[0]}/{len(jobs)}...")
        return k, pat

    with ThreadPoolExecutor(DRAW_WORKERS) as ex:
        for k, pat in ex.map(one, jobs):
            out[k] = pat
    return out


# --------------------------------------------------------------- speech
def _loud(pcm):
    """Make a quiet 16-bit mono voice clearly audible: gain so the average
    level is about -19 dBFS, never clipping, at most x6."""
    import array
    import math
    import sys
    a = array.array("h")
    a.frombytes(pcm[:len(pcm) // 2 * 2])
    if sys.byteorder == "big":
        a.byteswap()
    if not a:
        return pcm
    peak = max(max(a), -min(a), 1)
    sample = a[::max(1, len(a) // 20000)]
    rms = math.sqrt(sum(x * x for x in sample) / len(sample)) or 1.0
    gain = min(32768 * 10 ** (-19 / 20.0) / rms, 0.95 * 32767 / peak, 6.0)
    if gain < 1.1:
        return pcm
    out = array.array("h", (int(x * gain) for x in a))
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


QUIZ_PAUSE = 4.0        # seconds of silence for the student to think


def _join_quiz(q_path, a_path):
    """question voice + silence + answer voice -> one wav (local, small).
    Returns (path, seconds, reveal): reveal = when the answer starts."""
    h = hashlib.sha256((os.path.basename(q_path) + "|" + os.path.basename(
        a_path) + "|%.1f" % QUIZ_PAUSE).encode()).hexdigest()[:28]
    out = os.path.join(_voice_dir(), "qz" + h + ".wav")
    q_secs = _wav_seconds(q_path)
    if not os.path.exists(out):
        with wave.open(q_path, "rb") as w:
            qp, qf = w.getparams(), w.readframes(w.getnframes())
        with wave.open(a_path, "rb") as w:
            ap, af = w.getparams(), w.readframes(w.getnframes())
        if (qp.framerate, qp.nchannels, qp.sampwidth) != (
                ap.framerate, ap.nchannels, ap.sampwidth):
            logger.warning("quiz voices differ in format; joined as is")
        gap = b"\x00" * (int(qp.framerate * QUIZ_PAUSE) * qp.nchannels
                         * qp.sampwidth)
        tmp = out + ".tmp"
        with wave.open(tmp, "wb") as w:
            w.setnchannels(qp.nchannels)
            w.setsampwidth(qp.sampwidth)
            w.setframerate(qp.framerate)
            w.writeframes(qf + gap + af)
        os.replace(tmp, out)
    return out, _wav_seconds(out), q_secs + QUIZ_PAUSE


def _speech_cuts(pcm, rate, texts):
    """pcm of several narrations read one after another -> one pcm per
    text, cut at the quietest point near where each text should end.
    None when the cut is not clearly in a pause (then the caller makes one
    voice per scene, as before): a wrong cut would chop a word."""
    import array
    import math
    a = array.array("h")
    a.frombytes(pcm[:len(pcm) // 2 * 2])
    n = max(1, int(rate * 0.02))                       # 20 ms frames
    e = []
    for i in range(0, len(a) - n + 1, n):
        seg = a[i:i + n:4]
        e.append(math.sqrt(sum(x * x for x in seg) / len(seg)))
    m = len(texts)
    dur = len(a) / float(rate)
    chars = sum(len(t) for t in texts)
    if len(e) < 25 * m or not 5 <= chars / dur <= 40:
        return None
    sm = [(e[max(0, i - 1)] + e[i] + e[min(len(e) - 1, i + 1)]) / 3.0
          for i in range(len(e))]
    level = sorted(sm)[int(len(sm) * 0.75)]            # speech level
    if level < 30:
        return None
    quiet = 0.2 * level
    f0 = next((i for i, x in enumerate(sm) if x > quiet), 0)
    f1 = next((i for i in range(len(sm) - 1, -1, -1) if sm[i] > quiet),
              len(sm) - 1)
    w = [len(t) + 8 for t in texts]
    tw = float(sum(w))
    avg = (f1 - f0) / float(m)
    radius = int(min(90, 0.4 * avg))
    cuts, run, prev = [], 0.0, f0
    for j in range(m - 1):
        run += w[j]
        exp = int(f0 + (f1 - f0) * run / tw)
        lo, hi = max(prev + 40, exp - radius), min(len(sm) - 1, exp + radius)
        if lo >= hi:
            return None
        mn = min(sm[lo:hi + 1])
        if mn > 0.25 * level:
            return None                    # no real pause there
        lim = mn * 1.5 + 1.0
        best = min((i for i in range(lo, hi + 1) if sm[i] <= lim),
                   key=lambda i: abs(i - exp))
        s, t = best, best                  # middle of that pause
        while s > lo and sm[s - 1] <= lim:
            s -= 1
        while t < hi and sm[t + 1] <= lim:
            t += 1
        cuts.append((s + t) // 2)
        prev = cuts[-1]
    edges = [0] + cuts + [len(sm)]
    out = []
    for j in range(m):
        fs, fe = edges[j], edges[j + 1]
        while fs < fe - 1 and sm[fs] < quiet:          # trim dead air,
            fs += 1                                    # keep ~0.12 s
        while fe - 1 > fs and sm[fe - 1] < quiet:
            fe -= 1
        fs, fe = max(edges[j], fs - 6), min(edges[j + 1], fe + 6)
        secs = (fe - fs) * n / float(rate)
        if secs < 0.6 or not 3 <= len(texts[j]) / secs <= 80:
            return None
        out.append(pcm[2 * fs * n:2 * fe * n])
    return out


def _voice_path(text):
    return os.path.join(_voice_dir(), _voice_id(text) + ".wav")


def _have_voice(text, ckpt):
    p = _voice_path(text)
    return os.path.exists(p) or bool(
        _restore_parked(ckpt, "vvo" + _voice_id(text), p))


def _batch_voices(scenes, client, ckpt, say):
    """Fewer speech requests: the voices that are still missing are asked
    in groups (one request reads several scenes), then cut at the pauses
    and saved as the normal per-text voices, so everything after this
    (_narrate.make, quiz join, parking) works exactly as before. Any
    problem with a group just leaves its voices to the per-scene path."""
    texts, seen = [], set()
    for sc in scenes:
        ans = sc.get("answer") if sc["visual"]["type"] == "quiz" else None
        for t in (sc["narration"], ans):
            if t and t.strip() and t not in seen:
                seen.add(t)
                texts.append(t)
    need = [t for t in texts if not _have_voice(t, ckpt)]
    if len(need) < 3:
        return
    groups, cur, size = [], [], 0
    for t in need:
        if cur and size + len(t) > BATCH_CHARS:
            groups.append(cur)
            cur, size = [], 0
        cur.append(t)
        size += len(t)
    if cur:
        groups.append(cur)
    for gi, g in enumerate(groups, start=1):
        if len(g) < 2:
            continue
        if say:
            say(f"Recording the voice (batch {gi}/{len(groups)})...")
        joined = "\n\n".join(t.strip() for t in g)
        got = None
        for attempt in (1, 2):
            try:
                got = D.tts_chunk(client, joined, D.voice, None)
                break
            except D.tts_unavailable:
                raise
            except Exception as e:
                logger.warning("voice batch failed (try %s): %s", attempt,
                               str(e)[:150])
                time.sleep(6 * attempt)
        if not got:
            continue
        pcm, rate = _loud(got[0]), got[1]
        try:
            cut = _speech_cuts(pcm, rate, g)
        except Exception:
            logger.warning("voice batch cut failed", exc_info=True)
            cut = None
        if not cut:
            logger.warning("voice batch %s is not cleanly separated: "
                           "one voice per scene instead", gi)
            continue
        for t, seg in zip(g, cut):
            lead = b"\x00" * (int(rate * 0.25) * 2)
            tail = b"\x00" * (int(rate * 0.45) * 2)
            path = _voice_path(t)
            tmp = path + ".tmp"
            with wave.open(tmp, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(lead + seg + tail)
            os.replace(tmp, path)
            _park_file(ckpt, "vvo" + _voice_id(t), path, "voice (batch)")


def _narrate(scenes, say, ckpt=None):
    """wav path + seconds for every scene. Every voice is saved on disk
    (outside the work folder) and parked the moment Gemini returns it, so
    a drop in the middle never costs a voice that was already made.
    A quiz scene = the question voice, QUIZ_PAUSE of silence, the answer
    voice (both are normal cached voices; scene["_q"]["reveal"] = when the
    answer starts)."""
    client = D.get_client(D.tts_timeout, "v1beta")
    done = [0]
    if VOICE_BATCH and len(scenes) >= 3:
        try:
            _batch_voices(scenes, client, ckpt, say)
        except D.tts_unavailable:
            raise
        except Exception:
            logger.warning("voice batch skipped", exc_info=True)

    def make(text, label):
        vid = _voice_id(text)
        path = os.path.join(_voice_dir(), vid + ".wav")
        got = None
        if os.path.exists(path):                       # 1) on disk
            got = path
        elif _restore_parked(ckpt, "vvo" + vid, path):  # 2) parked copy
            got = path
        if got:
            try:
                return got, _wav_seconds(got)
            except Exception:
                logger.warning("saved voice %s is broken, making it again",
                               label, exc_info=True)
        err = None                                     # 3) make it
        for attempt in (1, 2):             # one bad answer must not kill
            try:                           # the whole video
                pcm, rate, _model = D.tts_chunk(
                    client, text, D.voice, None)
                break
            except D.tts_unavailable:
                raise                      # quota gone: a retry is a waste
            except Exception as e:
                err = e
                logger.warning("voice %s failed (try %s): %s", label,
                               attempt, str(e)[:150])
                time.sleep(6 * attempt)
        else:
            raise err
        pcm = _loud(pcm)
        lead = b"\x00" * (int(rate * 0.25) * 2)
        tail = b"\x00" * (int(rate * 0.45) * 2)
        tmp = path + ".tmp"
        with wave.open(tmp, "wb") as w:      # tmp + rename: never half a file
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(lead + pcm + tail)
        os.replace(tmp, path)
        _park_file(ckpt, "vvo" + vid, path, f"voice {label}")
        return path, (len(lead) + len(pcm) + len(tail)) / (2.0 * rate)

    def one(k):
        sc = scenes[k]
        path, secs = make(sc["narration"], str(k + 1))
        if sc["visual"]["type"] == "quiz" and sc.get("answer"):
            a_path, _a = make(sc["answer"], f"{k + 1}a")
            path, secs, reveal = _join_quiz(path, a_path)
            sc["_q"] = {"reveal": reveal}
        done[0] += 1
        if say:
            say(f"Recording the voice {done[0]}/{len(scenes)}...")
        return path, secs

    with ThreadPoolExecutor(TTS_WORKERS) as ex:
        return list(ex.map(one, range(len(scenes))))


# --------------------------------------------------------------- ffmpeg
def _one_thread_inputs(cmd):
    """-threads 1 before every -i: each input decoder then opens ONE thread.
    A small host (256 MB / quarter CPU) refuses more of them (EAGAIN:
    "Resource temporarily unavailable")."""
    out = []
    for i, a in enumerate(cmd):
        if a == "-i" and not (i >= 2 and cmd[i - 2] == "-threads"):
            out += ["-threads", "1"]
        out.append(a)
    return out


def _run(cmd, timeout=900):
    if LOW and "-i" in cmd:
        cmd = _one_thread_inputs(cmd)
    for attempt in (1, 2, 3):            # a busy host: wait and try again
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if p.returncode == 0 or (
                b"temporarily unavailable" not in p.stderr):
            break
        logger.warning("ffmpeg: host is out of resources (try %s)", attempt)
        gc.collect()
        time.sleep(4 * attempt)
    if p.returncode != 0 and b"nrecognized option" in p.stderr \
            and "-filter_threads" in cmd:
        cmd = list(cmd)
        for opt in ("-filter_threads", "-filter_complex_threads"):
            if opt in cmd:
                i = cmd.index(opt)
                del cmd[i:i + 2]
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: "
                           + p.stderr.decode("utf-8", "ignore")[-600:])


def _whoosh(ff, work):
    path = os.path.join(work, "whoosh.wav")
    if not os.path.exists(path):
        _run([ff, "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
              "anoisesrc=d=0.5:c=pink:a=0.6", "-af",
              "highpass=f=500,lowpass=f=5000,afade=t=in:d=0.15,"
              "afade=t=out:st=0.22:d=0.28", "-ar", "44100", "-ac", "1",
              path])
    return path


def _trim(path):
    """Crop a full-frame transparent overlay to the part that is visible.
    Returns (path, x, y) or None when it is empty. Small overlays use a
    fraction of the memory and CPU of full-frame ones in ffmpeg."""
    try:
        im = Image.open(path)
        im.load()
        box = im.getchannel("A").getbbox()
        if not box:
            return None
        if box != (0, 0, im.size[0], im.size[1]):
            im.crop(box).save(path)
        im.close()
        return path, box[0], box[1]
    except Exception:
        return path, 0, 0


def _make_base(static_png, out_png):
    """The always-visible layer (counter, frame, track) on solid black: it
    is the video's background, so it needs no overlay of its own."""
    im = Image.open(static_png)
    im.load()
    bg = Image.new("RGB", im.size, (0, 0, 0))
    bg.paste(im, (0, 0), im)
    bg.save(out_png)


def _motion_expr(motion, n):
    c = "iw/2-(iw/zoom/2)"
    r = "ih/2-(ih/zoom/2)"
    if motion == "zoom_out":
        return f"1.24-0.24*on/{n}", c, r
    if motion == "pan_left":
        return "1.22", f"(iw-iw/zoom)*(1-on/{n})", r
    if motion == "pan_right":
        return "1.22", f"(iw-iw/zoom)*on/{n}", r
    if motion == "pan_up":
        return "1.22", c, f"(ih-ih/zoom)*(1-on/{n})"
    return f"1+0.24*on/{n}", c, r                      # zoom_in


def _speech_map(wav, text):
    """Where the narrator really is in this scene's audio: returns
    f(x) -> second, x = how far through the narration TEXT (0..1).
    The voice is not evenly paced (pauses between sentences, fast and slow
    words), so the text position is anchored to the real pauses found in
    the audio. Cheap (a few ms of arithmetic), no model, no extra file.
    None when the audio is not clear enough: callers keep the old timing."""
    import array
    import math
    with wave.open(wav, "rb") as w:
        rate, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        pcm = w.readframes(w.getnframes())
    if ch != 1 or sw != 2 or not text or not text.strip():
        return None
    a = array.array("h")
    a.frombytes(pcm[:len(pcm) // 2 * 2])
    n = max(1, int(rate * 0.02))                       # 20 ms frames
    e = []
    for i in range(0, len(a) - n + 1, n):
        seg = a[i:i + n:4]
        e.append(math.sqrt(sum(x * x for x in seg) / len(seg)))
    if len(e) < 40:
        return None
    sm = [(e[max(0, i - 1)] + e[i] + e[min(len(e) - 1, i + 1)]) / 3.0
          for i in range(len(e))]
    level = sorted(sm)[int(len(sm) * 0.75)]
    if level < 30:
        return None
    quiet = 0.2 * level
    f0 = next((i for i, x in enumerate(sm) if x > quiet), 0)
    f1 = next((i for i in range(len(sm) - 1, -1, -1) if sm[i] > quiet),
              len(sm) - 1)
    fps = rate / float(n)                              # frames per second
    t0, t1 = f0 / fps, (f1 + 1) / fps
    if t1 - t0 < 0.8:
        return None
    # real pauses inside the speech (>= 0.18 s): their centres
    pauses, i = [], f0
    while i <= f1:
        if sm[i] < quiet:
            j = i
            while j <= f1 and sm[j] < quiet:
                j += 1
            if (j - i) / fps >= 0.18:
                pauses.append((i / fps, j / fps))   # (start, end)
            i = j
        else:
            i += 1
    # where each sentence starts in the text (as a fraction of its length)
    size, bounds = float(len(text)), []
    for m in re.finditer(r"[.!?\u061f\u2026\n]+\s*", text):
        fr = m.end() / size
        if m.end() < len(text.rstrip()) and (
                not bounds or fr - bounds[-1] > 0.03):
            bounds.append(fr)
    pts, last_t, used = [(0.0, t0)], t0, set()
    for frac in bounds:
        exp = t0 + (t1 - t0) * frac
        tol = max(1.0, 0.12 * (t1 - t0))
        best = None
        for pi, (ps, pe) in enumerate(pauses):
            c = (ps + pe) / 2.0
            if pi not in used and ps > last_t + 0.3 and abs(c - exp) <= tol:
                if best is None or abs(c - exp) < abs(
                        sum(pauses[best]) / 2.0 - exp):
                    best = pi
        if best is not None:
            used.add(best)
            ps, pe = pauses[best]
            last_t = pe
            # the whole pause sits exactly on the sentence boundary: words
            # before it end at the pause start, the next ones begin after it
            pts.append((frac - 1e-4, ps))      # the last word before...
            pts.append((frac, pe))             # ...and the first one after
    pts.append((1.0, t1))

    def f(x):
        x = min(1.0, max(0.0, x))
        for (xa, ta), (xb, tb) in zip(pts, pts[1:]):
            if x <= xb:
                return ta + (tb - ta) * ((x - xa) / (xb - xa)
                                         if xb > xa else 0.0)
        return t1
    return f


def _item_times(texts, narration, tmap, dur):
    """When each on-screen item should pop in: when the narrator says it.
    The item's own words are looked for in the narration; an item whose
    words are not there keeps an even share of the speech."""
    low, n = (narration or "").casefold(), len(texts)
    size = float(max(1, len(low)))
    out, prev = [], -1.0
    for i, t in enumerate(texts):
        pos = None
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9'\-]{2,}|[\u0600-\u06FF]{3,}",
                              t or ""):
            p = low.find(tok.casefold())
            if p >= 0 and (pos is None or p < pos):
                pos = p
        frac = pos / size if pos is not None else (i + 0.2) / n
        at = tmap(min(0.98, frac)) - 0.12              # a beat before
        at = min(max(at, 0.6, prev + 0.5), max(1.2, dur - 0.8))
        out.append(round(at, 2))
        prev = at
    return out


def _render_scene(ff, work, k, total, part_no, sc, wav, dur, img, offset,
                  total_dur, whoosh, draw_pat=None, tmap=None):
    accent = PALETTE[k % len(PALETTE)]
    pre = os.path.join(work, f"s{k}_")
    overlays = []                     # (png, appear at second)

    p = pre + "static.png"
    # landscape + no keyword pills: centre the picture/flow, no empty half
    solo = LAND and not sc["bullets"] and sc["visual"]["type"] != "quiz"
    px = (W - VS) // 2 if solo else M
    zx0, zx1 = (px, px + VS) if solo else (M, ZX1)
    _png_static(p, f"P{part_no}  {k + 1}/{total}", accent, px)
    base_png = pre + "base.png"
    _make_base(p, base_png)
    p = pre + "title.png"
    _png_title(p, sc["title"], accent)
    overlays.append((p, 0.2, True))
    if sc["exam"]:
        p = pre + "badge.png"
        _png_badge(p)
        overlays.append((p, 0.7, True))

    vis = sc["visual"]
    items, texts = [], []
    if vis["type"] == "flow":
        for i, t in enumerate(vis["steps"]):
            p = pre + f"step{i}.png"
            _png_step(p, i, len(vis["steps"]), t, accent, zx0, zx1)
            items.append(p)
            texts.append(str(t))
    elif vis["type"] == "mnemonic":
        for i, it in enumerate(vis["items"]):
            p = pre + f"mn{i}.png"
            _png_mnemonic(p, i, len(vis["items"]), it, accent, zx0, zx1)
            items.append(p)
            texts.append(" ".join(str(v) for v in it.values())
                         if isinstance(it, dict) else str(it))
    elif vis["type"] == "quiz":
        q_png = pre + "quiz_q.png"
        _png_quiz_q(q_png, vis["q"], accent, px)
        overlays.append((q_png, 0.4, True))
        reveal = float((sc.get("_q") or {}).get("reveal") or dur * 0.55)
        reveal = min(reveal, max(2.0, dur - 1.0))
        t0 = max(0.8, reveal - QUIZ_PAUSE)
        nn = int(QUIZ_PAUSE)
        step = (reveal - t0) / nn
        for c in range(nn):                  # 3, 2, 1 ... then the answer
            c_png = pre + f"cnt{c}.png"
            _png_quiz_count(c_png, nn - c, accent)
            overlays.append((c_png, round(t0 + c * step, 2), False,
                             round(t0 + (c + 1) * step, 2)))
        a_png = pre + "quiz_a.png"
        _png_quiz_a(a_png, vis["a"])
        overlays.append((a_png, round(reveal, 2), True))
    for i, t in enumerate(sc["bullets"]):
        p = pre + f"pill{i}.png"
        _png_pill(p, t, i, accent, len(sc["bullets"]))
        items.append(p)
        texts.append(str(t))
    # pop the items in when the doctor-voice says them (real audio timing);
    # without it: evenly over the scene, as before
    times = None
    if tmap and items:
        try:
            times = _item_times(texts, sc.get("narration") or "", tmap, dur)
        except Exception:
            logger.warning("item timing failed", exc_info=True)
    first, last = 0.8, max(1.2, dur - 1.0)
    for i, p in enumerate(items):
        t = (times[i] if times else
             first + (last - first) * i / max(1, len(items)))
        overlays.append((p, round(t, 2), True))

    bar = pre + "bar.png"
    _png_bar(bar, accent)

    cmd = [ff, "-nostdin", "-y", "-v", "error"]
    if LOW:
        cmd += ["-filter_threads", "1", "-filter_complex_threads", "1"]
    cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}",
            "-i", base_png]
    idx = 1
    filt = ["[0:v]format=yuv420p[b0]"]
    cur = "b0"
    if draw_pat:
        cmd += ["-framerate", str(DRAW_FPS), "-i", draw_pat]
        filt.append(f"[{idx}:v]format=rgba[img]")
        filt.append(f"[{cur}][img]overlay={px}:{VY}:shortest=1[v_img]")
        cur = "v_img"
        idx += 1
    elif img:
        cmd += ["-i", img]
        n = int(dur * FPS) + 2
        z, x, y = _motion_expr(sc["motion"], n)
        zp = (VS * 3 // 2 if LOW else VS * 2) // 2 * 2
        zf = "bicubic" if LOW else "lanczos"
        filt.append(
            f"[{idx}:v]scale={zp}:{zp}:flags={zf},"
            f"zoompan=z='{z}':x='{x}':y='{y}':d={n}:s={VS}x{VS}:fps={FPS},"
            f"format=rgba[img]")
        filt.append(f"[{cur}][img]overlay={px}:{VY}:shortest=1[v_img]")
        cur = "v_img"
        idx += 1
    for j, ov in enumerate(overlays):
        png, t, anim = ov[0], ov[1], ov[2]
        win = (f":enable='between(t,{ov[1]},{ov[3]})'"
               if len(ov) > 3 else "")
        box = _trim(png)
        if box is None:
            continue
        png, ox, oy = box
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}",
                "-i", png]
        lab, out = f"o{j}", f"v{j}"
        if anim:
            filt.append(f"[{idx}:v]format=rgba,fade=t=in:st={t}:d=0.3:"
                        f"alpha=1[{lab}]")
            slide = int(22 * S)
            filt.append(
                f"[{cur}][{lab}]overlay=x={ox}:"
                f"y='{oy}+{slide}*max(0,1-(t-{t})/0.3)'"
                f"{win}:shortest=1[{out}]")
        else:
            filt.append(f"[{idx}:v]format=rgba[{lab}]")
            filt.append(f"[{cur}][{lab}]overlay={ox}:{oy}{win}"
                        f":shortest=1[{out}]")
        cur = out
        idx += 1
    # progress bar (slides in with the whole part)
    cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}",
            "-i", bar]
    filt.append(
        f"[{cur}][{idx}:v]overlay=x='-{W}+{W}*({offset:.3f}+t)/"
        f"{total_dur:.3f}':y={H - BAR_H}:shortest=1[vbar]")
    idx += 1
    filt.append(
        f"[vbar]fade=t=in:st=0:d=0.12,fade=t=out:st={dur - 0.12:.3f}:"
        f"d=0.12,format=yuv420p[vout]")
    cmd += ["-i", wav]
    a_idx = idx
    idx += 1
    if whoosh:
        cmd += ["-i", whoosh]
        filt.append(f"[{a_idx}:a]aresample=44100,apad=whole_dur={dur:.3f},"
                    f"atrim=0:{dur:.3f}[a0]")
        filt.append(f"[{idx}:a]volume=0.22[sx]")
        filt.append("[a0][sx]amix=inputs=2:duration=first:normalize=0"
                    "[aout]")
    else:
        filt.append(f"[{a_idx}:a]aresample=44100,apad=whole_dur={dur:.3f},"
                    f"atrim=0:{dur:.3f}[aout]")
    out_path = os.path.join(work, f"scene_{k:02d}.mp4")
    cmd += ["-filter_complex", ";".join(filt), "-map", "[vout]", "-map",
            "[aout]", "-c:v", "libx264", "-preset", PRESET, "-crf",
            str(CRF), "-r", str(FPS), "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-b:a", "64k", "-ar", "44100", "-ac", "1", "-t", f"{dur:.3f}",
            "-threads", str(FF_THREADS), out_path]
    _run(cmd)
    gc.collect()
    return out_path


def _concat(ff, clips, out_path, work):
    lst = os.path.join(work, "list.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for c in clips:
            f.write("file '" + c.replace("'", "'\\''") + "'\n")
    _run([ff, "-nostdin", "-y", "-v", "error", "-f", "concat", "-safe", "0",
          "-i", lst, "-c", "copy", "-movflags", "+faststart", out_path])


# ----------------------------------------------------------------- main
def _parked_scene(ckpt, key):
    """{"token", "dur"} of a scene parked earlier, or None."""
    if ckpt is None:
        return None
    try:
        ent = D.cache_get(key)
    except Exception:
        return None
    if isinstance(ent, dict) and ent.get("token") and ent.get("dur"):
        return ent
    return None


def make_videos(*, pdf_path=None, notes=None, extra="", out_dir, base="lecture",
                status=None, deliver=None, ckpt=None, redo=False,
                have_part=None, on_state=None):
    """Build the videos. Returns [{"path", "title", "seconds", "part",
    "parts", "width", "height", "scenes"}]. `deliver(result)` is called from
    this thread as soon as each video is ready (so the first one can be sent
    while the others are still being made).

    ckpt (optional, from main.py): object with put(key, path, caption) ->
    token and get(token, dest). Every finished scene is parked with it; if
    the bot restarts, the scenes already parked are downloaded again and
    only the missing ones are made.
    Stages saved one item at a time (disk + ckpt): voice, picture, scene.
    have_part(part, parts, storyboard_key) -> result dict or None: a part
    that was finished and stored before a drop; if it returns a result the
    part is skipped (main.py has already sent it again).
    on_state(kind): called after the storyboard, every parked scene and every
    part, so main.py can back the saved state up.
    redo=True: a NEW video - new storyboard, nothing is restored from the
    parked scenes (the new scenes replace them)."""
    def say(text):
        if status:
            try:
                status(text)
            except Exception:
                pass

    def state(kind):
        if on_state:
            try:
                on_state(kind)
            except Exception:
                pass

    ff = D.ffmpeg_exe() if D.ffmpeg_exe else shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg is not installed (pip install "
                           "imageio-ffmpeg, or apt install ffmpeg).")
    os.makedirs(out_dir, exist_ok=True)
    _prune_dir(_voice_dir(), 3 * 86400)      # stage files only live to
    _prune_dir(_img_dir(), 3 * 86400)        # survive a retry
    _ensure_disk(out_dir)                    # small host: never fill the disk
    say("Planning the video (reading the lecture)...")
    sb = storyboard(pdf_path=pdf_path, notes=notes, extra=extra,
                    status=status, refresh=redo)
    sb_key = sb.get("_key") or ""
    state("storyboard")                      # the plan is saved: back it up
    parts = sb["parts"]
    results = []
    for pi, part in enumerate(parts, start=1):
        scenes = part["scenes"]
        if have_part is not None and not redo:     # finished before the drop
            try:
                done_res = have_part(pi, len(parts), sb_key)
            except Exception:
                logger.warning("have_part failed", exc_info=True)
                done_res = None
            if done_res:
                say(f"Part {pi}/{len(parts)} was already finished.")
                results.append(done_res)
                continue
        work = os.path.join(out_dir, f"w{pi}")
        os.makedirs(work, exist_ok=True)
        try:
            tag = f"Part {pi}/{len(parts)}: " if len(parts) > 1 else ""
            sfx = None
            if USE_SFX:
                try:
                    sfx = _whoosh(ff, work)
                except Exception:
                    logger.warning("whoosh failed", exc_info=True)

            # 1) scenes parked earlier are downloaded, the rest are made
            skeys = [_scene_key(sb_key, pi, k, sc)
                     for k, sc in enumerate(scenes)]
            clips = [None] * len(scenes)
            durs = [None] * len(scenes)
            for k in range(len(scenes)):
                ent = None if redo else _parked_scene(ckpt, skeys[k])
                if not ent:
                    continue
                dest = os.path.join(work, f"scene_{k:02d}.mp4")
                try:
                    say(f"{tag}Restoring scene {k + 1}/{len(scenes)}...")
                    if ckpt.get(ent["token"], dest) and os.path.getsize(
                            dest) > 1000:
                        clips[k], durs[k] = dest, float(ent["dur"])
                except Exception:
                    logger.warning("parked scene %s could not be restored",
                                   k, exc_info=True)
            todo = [k for k in range(len(scenes)) if clips[k] is None]

            if todo:
                sub = [scenes[k] for k in todo]
                # every voice / picture is saved + parked the moment it is
                # ready (inside these two calls), not at the end of the part
                voices = _narrate(sub, lambda t: say(tag + t), ckpt)
                images = _get_images(sub, work, lambda t: say(tag + t), ckpt)
                sub_durs = [max(3.5, v[1]) for v in voices]
                for j, k in enumerate(todo):
                    durs[k] = sub_durs[j]
                v_of = {todo[j]: voices[j][0] for j in range(len(todo))}
                i_of = {todo[j]: images[j] for j in range(len(todo))}
            else:
                v_of, i_of = {}, {}

            total = sum(durs)
            offset = 0.0
            for k, sc in enumerate(scenes):
                if clips[k] is None:
                    say(f"{tag}Editing scene {k + 1}/{len(scenes)}...")
                    # the drawing frames of THIS scene only, deleted as soon
                    # as the scene is rendered (little disk, little memory)
                    dpat = None
                    tmap = None
                    if sc["visual"]["type"] != "quiz":
                        try:
                            tmap = _speech_map(v_of[k], sc.get("narration"))
                        except Exception:
                            logger.warning("speech map failed", exc_info=True)
                    if sc["visual"]["type"] == "drawing":
                        els = sc["visual"]["elements"]
                        if tmap:       # shapes appear when they are spoken
                            els = [dict(e, at=min(0.88, max(0.0, tmap(min(
                                1.0, e["at"] / 0.85) * 0.97) / durs[k])))
                                   for e in els]
                        dpat = _render_drawing(
                            work, k, els, durs[k], _bg_for(sc["visual"], k))
                    try:
                        try:
                            clip = _render_scene(
                                ff, work, k, len(scenes), pi, sc, v_of[k],
                                durs[k], i_of[k], offset, total, sfx, dpat,
                                tmap)
                        except RuntimeError:
                            if not sfx:
                                raise
                            logger.warning(
                                "scene %s failed, retrying without sfx", k,
                                exc_info=True)
                            clip = _render_scene(
                                ff, work, k, len(scenes), pi, sc, v_of[k],
                                durs[k], i_of[k], offset, total, None, dpat,
                                tmap)
                    finally:
                        shutil.rmtree(os.path.join(work, f"draw_{k}"),
                                      ignore_errors=True)
                    clips[k] = clip
                    if ckpt is not None:        # park it: restart-proof
                        try:
                            token = ckpt.put(
                                skeys[k], clip,
                                f"{base} p{pi} s{k + 1}/{len(scenes)}")
                            if token:
                                D.cache_put(skeys[k], {
                                    "token": token, "dur": durs[k]})
                                state("scene")
                        except Exception:
                            logger.warning("could not park scene %s", k,
                                           exc_info=True)
                offset += durs[k]
            out = os.path.join(out_dir, f"{base}_part{pi}.mp4")
            say(f"{tag}Joining the scenes...")
            _concat(ff, clips, out, work)
            chapters, t0 = [], 0.0            # tappable index for the caption
            for k, sc in enumerate(scenes):
                vis = sc["visual"]
                name = (("\u2753 " + vis["q"]) if vis["type"] == "quiz"
                        else sc["title"])
                chapters.append([int(t0), name[:34],
                                 1 if sc.get("exam") else 0])
                t0 += durs[k]
            res = {"path": out, "title": part.get("title") or "",
                   "chapters": chapters,
                   "seconds": int(total), "part": pi, "parts": len(parts),
                   "width": W, "height": H,
                   "scenes": len(scenes), "sb_key": sb_key}
            results.append(res)
            if deliver:
                deliver(res)
            state("part")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return results
'''


def _load_video_module():
    import types as _t
    mod = _t.ModuleType("lecture_video")
    mod.__file__ = "<lecture_video embedded in main.py>"
    sys.modules["lecture_video"] = mod
    exec(compile(_LV_SOURCE, "lecture_video (embedded)", "exec"),
         mod.__dict__)
    return mod


try:
    LV = _load_video_module()
except Exception as _lv_err:          # noqa: BLE001
    LV = None
    logger.warning("/video engine not loaded, /video is off: %s", _lv_err)


if __name__ == "__main__":
    if len(sys.argv) > 1 and "--bot" not in sys.argv:
        print(process(sys.argv[1]))
    else:
        run_bot()
