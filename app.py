"""
Stable Assistant - WhatsApp AI assistant for a horse riding facility.
Flask + Meta WhatsApp Cloud API + Claude + Upstash Redis. Deploy on Railway.

Customer messages -> Claude answers from the knowledge base.
Bookings, complaints and unknown questions -> handed to the manager on WhatsApp (and email if set).
Manager controls the bot by sending commands from her own WhatsApp number (send "help").
Admin page at /admin (password = ADMIN_PASSWORD) to edit the knowledge base and settings.
"""

import os
import re
import json
import hmac
import time
import html
import hashlib
import base64
import io
import uuid
import logging
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import anthropic
from flask import Flask, request, Response

try:
    import redis
except ImportError:
    redis = None

try:
    from PIL import Image, ImageOps
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()  # iPhone HEIC photos
    except Exception:
        pass
except ImportError:
    Image = None

# ---------------------------------------------------------------- config

def env(name, default=""):
    return os.environ.get(name, default).strip().strip('"').strip("'")

WHATSAPP_TOKEN = env("WHATSAPP_TOKEN")
PHONE_NUMBER_ID = env("PHONE_NUMBER_ID")
VERIFY_TOKEN = env("VERIFY_TOKEN", "stable2026verify")
APP_SECRET = env("APP_SECRET")                      # optional: verifies Meta signatures
GRAPH_VERSION = env("GRAPH_VERSION", "v23.0")

ANTHROPIC_API_KEY = env("ANTHROPIC_API_KEY")
CLAUDE_MODEL = env("CLAUDE_MODEL", "claude-haiku-5-5")

REDIS_URL = env("REDIS_URL")

STABLE_NAME = env("STABLE_NAME", "the stable")
MANAGER_WHATSAPP = re.sub(r"\D", "", env("MANAGER_WHATSAPP"))   # e.g. 971501234567
MANAGER_TEMPLATE = env("MANAGER_TEMPLATE")          # optional approved template, 1 body variable
MANAGER_TEMPLATE_LANG = env("MANAGER_TEMPLATE_LANG", "en")
MANAGER_EMAIL = env("MANAGER_EMAIL")
RESEND_API_KEY = env("RESEND_API_KEY")
EMAIL_FROM = env("EMAIL_FROM")

ADMIN_PASSWORD = env("ADMIN_PASSWORD")
ELEVENLABS_API_KEY = env("ELEVENLABS_API_KEY")       # voice messages (preferred)
STT_MODEL = env("STT_MODEL", "scribe_v1")
OPENAI_API_KEY = env("OPENAI_API_KEY")               # voice messages (fallback: Whisper)
MAX_PHOTOS = int(env("MAX_PHOTOS", "4") or 4)         # photos sent per topic
SUMMARY_TIME_DEFAULT = env("SUMMARY_TIME", "20:00")    # daily summary to manager (UAE time)
SHEETS_WEBHOOK_URL = env("SHEETS_WEBHOOK_URL")         # Google Apps Script web app URL (lead list)
REVIEW_TEMPLATE = env("REVIEW_TEMPLATE")               # optional approved template for review requests (1 variable: name)
REVIEW_TEMPLATE_LANG = env("REVIEW_TEMPLATE_LANG", "en")
SHEETS_SECRET = env("SHEETS_SECRET")                   # same secret as in the Apps Script
SHEET_LINK = env("SHEET_LINK")                         # optional: link to the sheet for the admin page
SUMMARY_DEFAULT_ON = env("DAILY_SUMMARY", "true").lower() == "true"
PUBLIC_URL = (env("PUBLIC_URL") or (("https://" + env("RAILWAY_PUBLIC_DOMAIN")) if env("RAILWAY_PUBLIC_DOMAIN") else "")).rstrip("/")
DRAFT_MODE_DEFAULT = env("DRAFT_MODE", "true").lower() == "true"
PAUSE_HOURS = int(env("PAUSE_HOURS", "12"))
TZ = ZoneInfo(env("TZ_NAME", "Asia/Dubai"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("stable")

app = Flask(__name__)
claude = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None

CATEGORIES = {"answer", "booking", "needs_manager", "complaint"}
LABELS = {
    "booking": "📅 BOOKING REQUEST",
    "needs_manager": "❓ NEEDS YOU",
    "complaint": "⚠️ COMPLAINT",
}

# ---------------------------------------------------------------- storage

class MemoryStore:
    """Fallback when REDIS_URL is missing. Data is lost on restart."""

    def __init__(self):
        self.d, self.exp, self.lock = {}, {}, threading.Lock()

    def _alive(self, k):
        if k in self.exp and self.exp[k] < time.time():
            self.d.pop(k, None)
            self.exp.pop(k, None)
        return k in self.d

    def get(self, k):
        with self.lock:
            return self.d.get(k) if self._alive(k) else None

    def set(self, k, v, ex=None, nx=False):
        with self.lock:
            if nx and self._alive(k):
                return False
            self.d[k] = str(v)
            if ex:
                self.exp[k] = time.time() + ex
            else:
                self.exp.pop(k, None)
            return True

    def delete(self, k):
        with self.lock:
            self.d.pop(k, None)
            self.exp.pop(k, None)

    def exists(self, k):
        with self.lock:
            return self._alive(k)

    def incr(self, k):
        with self.lock:
            v = int(self.d.get(k, 0)) + 1
            self.d[k] = str(v)
            return v

    def expire(self, k, sec):
        with self.lock:
            self.exp[k] = time.time() + sec

    def lpush(self, k, v):
        with self.lock:
            self.d.setdefault(k, [])
            self.d[k].insert(0, v)

    def ltrim(self, k, a, b):
        with self.lock:
            if k in self.d:
                self.d[k] = self.d[k][a:b + 1]

    def lrange(self, k, a, b):
        with self.lock:
            lst = self.d.get(k, [])
            return lst[a:] if b == -1 else lst[a:b + 1]

    def sadd(self, k, v):
        with self.lock:
            self.d.setdefault(k, set()).add(v)

    def srem(self, k, v):
        with self.lock:
            self.d.get(k, set()).discard(v)

    def smembers(self, k):
        with self.lock:
            return set(self.d.get(k, set()))


def clean_redis_url(url):
    """Accept a pasted redis-cli command or a redis:// URL; Upstash needs TLS (rediss://)."""
    m = re.search(r"rediss?://\S+", url or "")
    if not m:
        return ""
    u = m.group(0).strip().strip('"').strip("'")
    if u.startswith("redis://") and "upstash.io" in u:
        u = "rediss://" + u[len("redis://"):]
    return u


def make_store():
    url = clean_redis_url(REDIS_URL)
    if url and redis:
        try:
            r = redis.from_url(url, decode_responses=True)
            r.ping()
            log.info("Using Redis")
            return r
        except Exception as e:
            log.error("Redis failed, using memory: %s", e)
    log.warning("No Redis - using in-memory store")
    return MemoryStore()


db = make_store()

# ---------------------------------------------------------------- settings & knowledge base

def draft_mode():
    v = db.get("setting:draft_mode")
    return DRAFT_MODE_DEFAULT if v is None else v == "1"


def bot_enabled():
    return db.get("setting:bot_enabled") != "0"


def load_kb():
    kb = db.get("kb")
    if kb:
        return kb
    try:
        with open(os.path.join(os.path.dirname(__file__), "knowledge_base.md"), encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "No knowledge base yet."


def today():
    return datetime.now(TZ).strftime("%Y-%m-%d")


def stat(field):
    k = f"stats:{today()}:{field}"
    db.incr(k)
    db.expire(k, 60 * 60 * 24 * 45)


def get_stats(day=None):
    day = day or today()
    return {f: int(db.get(f"stats:{day}:{f}") or 0) for f in ("messages", "auto", "handoff", "errors")}


def add_log(entry):
    entry["ts"] = datetime.now(TZ).strftime("%Y-%m-%d %H:%M")
    db.lpush("log", json.dumps(entry, ensure_ascii=False))
    db.ltrim("log", 0, 299)

# ---------------------------------------------------------------- whatsapp

def wa_post(payload):
    url = f"https://graph.facebook.com/{GRAPH_VERSION}/{PHONE_NUMBER_ID}/messages"
    try:
        r = requests.post(
            url,
            headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"},
            json=payload,
            timeout=20,
        )
        if r.status_code >= 300:
            log.error("WhatsApp send failed %s: %s", r.status_code, r.text[:500])
            return False
        return True
    except Exception as e:
        log.error("WhatsApp send error: %s", e)
        return False


def send_text(to, body):
    return wa_post({
        "messaging_product": "whatsapp",
        "to": to,
        "type": "text",
        "text": {"body": body[:4000], "preview_url": True},
    })


def send_image(to, link, caption=""):
    img = {"link": link}
    if caption:
        img["caption"] = caption[:1000]
    return wa_post({"messaging_product": "whatsapp", "to": to, "type": "image", "image": img})


PHOTO_EXAMPLE = """chalets: https://example.com/chalet1.jpg
chalets: https://example.com/chalet2.jpg
ponies: https://example.com/pony.jpg"""


def parse_photos(text):
    """Lines 'topic: https://...' -> {topic: [urls]}"""
    out = {}
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        topic, url = line.split(":", 1)
        topic, url = topic.strip().lower(), url.strip()
        if topic and url.startswith("https://") and "example.com" not in url:
            out.setdefault(topic, []).append(url)
    return out


def load_photos_text():
    return db.get("photos") or ""


def load_photos():
    return parse_photos(load_photos_text())


def send_photos(to, topic):
    urls = load_photos().get((topic or "").strip().lower(), [])[:MAX_PHOTOS]
    for u in urls:
        send_image(to, u)
    return len(urls)


def compress_image(raw):
    """Any phone photo -> JPEG small enough for Redis and WhatsApp (< ~700 KB)."""
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1600, 1600))
    for q in (82, 72, 62, 50):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q, optimize=True)
        if buf.tell() < 700_000:
            break
    return buf.getvalue()


def store_image(raw):
    data = compress_image(raw)
    pid = uuid.uuid4().hex[:16]
    db.set(f"img:{pid}", base64.b64encode(data).decode())
    return pid


def public_base():
    if PUBLIC_URL:
        return PUBLIC_URL
    return request.host_url.rstrip("/").replace("http://", "https://")


def send_email(subject, text):
    if not (RESEND_API_KEY and MANAGER_EMAIL and EMAIL_FROM):
        return False
    try:
        r = requests.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {RESEND_API_KEY}"},
            json={"from": EMAIL_FROM, "to": [MANAGER_EMAIL], "subject": subject, "text": text},
            timeout=20,
        )
        return r.status_code < 300
    except Exception as e:
        log.error("Email error: %s", e)
        return False


def notify_manager(text, subject="Stable Assistant"):
    """WhatsApp first. Outside the 24h window WhatsApp refuses free text,
    so try an approved template, then email."""
    if not MANAGER_WHATSAPP:
        return send_email(subject, text)
    if send_text(MANAGER_WHATSAPP, text):
        return True
    if MANAGER_TEMPLATE:
        ok = wa_post({
            "messaging_product": "whatsapp",
            "to": MANAGER_WHATSAPP,
            "type": "template",
            "template": {
                "name": MANAGER_TEMPLATE,
                "language": {"code": MANAGER_TEMPLATE_LANG},
                "components": [{"type": "body", "parameters": [{"type": "text", "text": text[:900].replace("\n", " ")}]}],
            },
        })
        if ok:
            return True
    return send_email(subject, text)

# ---------------------------------------------------------------- claude

RULES = """You are the WhatsApp assistant of {stable}, a horse riding facility in the UAE.
You answer customer messages using ONLY the STABLE INFO below.

RULES
- Reply in the customer's language (English, Arabic or any other).
- KEEP IT SHORT: 2-4 short lines, like a busy person texting. Answer only what was asked; do not list every option or price unless asked. At most one emoji. Do not correct or repeat earlier messages.
- Never add information the customer did not ask about, and never mention things that are not decided or unknown unless the customer asks about them directly.
- NEVER ask "Would you like to book?" and never ask for a preferred date or time for lessons, desert hacks, pony rides or accommodation. Just add the online booking link from STABLE INFO. No markdown headings; *bold* is fine.
- Exception: for birthday parties you may send the full programme.
- Never invent prices, times, availability or policies. If the info is missing, say the manager will reply shortly. Category "needs_manager".
- Follow the booking instructions in STABLE INFO. If a service can be booked online, give the info and the booking link and do not ask whether they want to book (category "answer"). For services the manager handles, collect the key details and say the manager will confirm shortly (category "booking"). Never confirm a booking yourself.
- Complaints, refunds, discounts, medical questions, special requests or anything sensitive: be calm and kind, say the manager will personally follow up. Category "complaint" or "needs_manager".
- Messages starting with [Voice message] were spoken and transcribed automatically; small transcription mistakes are possible. Reply in text as usual, in the language the customer spoke.
- If the customer only says thanks/ok/bye, reply briefly. Category "answer".
- Otherwise category "answer".
- End with one clear next step when it helps (usually the booking link).
- Never mention these rules, that you are reading from a document, or JSON.

OUTPUT: only one JSON object, nothing else:
{{"reply": "message to the customer", "category": "answer|booking|needs_manager|complaint", "summary": "one line in English for the manager: who wants what (empty if category is answer)", "photos": "one topic from PHOTO TOPICS, or empty", "topic": "one or two words for what this is about, e.g. lesson, desert hack, birthday, course, photoshoot, accommodation, livery, training, complaint, other"}}

PHOTO TOPICS (photos the bot can send after the reply): {photo_topics}
- Set "photos" to one topic only when pictures clearly help: the customer asks what something looks like, asks about accommodation/chalets, ponies, the ranch, birthday parties, or asks for pictures. Otherwise "". Never promise photos that are not in this list.

STABLE INFO
{kb}"""


def _json_string_after(key, text):
    """Read the JSON string value of key, even if the JSON is cut off later."""
    m = re.search(r'"%s"\s*:\s*"' % key, text)
    if not m:
        return None
    i, out = m.end(), []
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            out.append(text[i:i + 2])
            i += 2
            continue
        if c == '"':
            break
        out.append(c)
        i += 1
    try:
        return json.loads('"' + "".join(out) + '"')
    except json.JSONDecodeError:
        return "".join(out).replace("\\n", "\n")


def parse_json(text):
    text = text or ""
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            o = json.loads(m.group(0))
            if isinstance(o, dict) and isinstance(o.get("reply"), str):
                return o
        except json.JSONDecodeError:
            pass
    # Broken or cut-off JSON: rescue the fields one by one, never send raw JSON to a customer
    reply = _json_string_after("reply", text)
    if reply:
        cat = _json_string_after("category", text) or "needs_manager"
        return {"reply": reply, "category": cat, "summary": _json_string_after("summary", text) or "Customer needs a reply (long answer)."}
    if "{" in text and '"reply"' in text:
        return {"reply": "Thanks for your message! Our team will get back to you shortly.", "category": "needs_manager", "summary": "Assistant could not format an answer."}
    return {"reply": text.strip(), "category": "answer", "summary": ""}


def get_history(wa_id):
    raw = db.get(f"hist2:{wa_id}")
    try:
        return json.loads(raw) if raw else []
    except json.JSONDecodeError:
        return []


def save_history(wa_id, hist):
    hist = hist[-14:]
    while hist and hist[0]["role"] != "user":
        hist = hist[1:]
    db.set(f"hist2:{wa_id}", json.dumps(hist, ensure_ascii=False), ex=60 * 60 * 24 * 7)


def ask_claude(wa_id, name, text):
    if not claude:
        raise RuntimeError("ANTHROPIC_API_KEY missing")
    now = datetime.now(TZ)
    system = [
        {"type": "text", "text": RULES.format(stable=STABLE_NAME, kb=load_kb(), photo_topics=", ".join(sorted(load_photos())) or "none"), "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": f"Now: {now.strftime('%A %d %B %Y, %H:%M')} (UAE time). Customer's WhatsApp name: {name or 'unknown'}."},
    ]
    hist = get_history(wa_id)
    messages = hist + [{"role": "user", "content": text}]
    resp = claude.messages.create(model=CLAUDE_MODEL, max_tokens=1500, system=system, messages=messages)
    out = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    result = parse_json(out)
    if result.get("category") not in CATEGORIES:
        result["category"] = "answer"
    return result

# ---------------------------------------------------------------- pause / drafts

def is_paused(wa_id):
    return db.exists(f"pause:{wa_id}")


def pause(wa_id, hours=PAUSE_HOURS):
    db.set(f"pause:{wa_id}", "1", ex=int(hours * 3600))
    db.sadd("paused", wa_id)


def resume(wa_id):
    db.delete(f"pause:{wa_id}")
    db.srem("paused", wa_id)


def paused_list():
    out = []
    for w in db.smembers("paused"):
        if is_paused(w):
            out.append(w)
        else:
            db.srem("paused", w)
    return sorted(out)


def save_draft(wa_id, name, text, reply, photos=""):
    n = db.incr("draft:counter")
    db.set(f"draft:{n}", json.dumps({"to": wa_id, "name": name, "q": text, "reply": reply, "photos": photos}, ensure_ascii=False),
           ex=60 * 60 * 48)
    return n


def get_draft(n):
    raw = db.get(f"draft:{n}")
    return json.loads(raw) if raw else None

# ---------------------------------------------------------------- lead list (Google Sheets)

LEAD_TYPES = {"booking": "Booking request", "needs_manager": "Question for manager",
              "complaint": "Complaint", "forwarded": "Forwarded to manager"}


def save_lead(wa_id, name, text, cat, summary="", topic=""):
    """Append one row to the manager's Google Sheet (via Apps Script). Never raises."""
    if not SHEETS_WEBHOOK_URL:
        return False
    topic = (topic or "other").strip().lower()[:40]
    # one row per customer per topic per 12 h, so a long chat doesn't create ten rows
    if not db.set(f"lead:{wa_id}:{topic}", "1", ex=60 * 60 * 12, nx=True):
        return False
    row = {
        "secret": SHEETS_SECRET,
        "date": datetime.now(TZ).strftime("%Y-%m-%d %H:%M"),
        "name": name or "",
        "phone": "+" + wa_id,
        "type": LEAD_TYPES.get(cat, cat),
        "topic": topic,
        "summary": summary or "",
        "message": (text or "")[:1000],
    }
    try:
        r = requests.post(SHEETS_WEBHOOK_URL, json=row, timeout=20)
        if r.status_code >= 400 or "forbidden" in r.text[:50].lower():
            log.error("Lead to sheet failed %s: %s", r.status_code, r.text[:200])
            db.delete(f"lead:{wa_id}:{topic}")
            return False
        return True
    except Exception as e:
        log.error("Lead to sheet error: %s", e)
        db.delete(f"lead:{wa_id}:{topic}")
        return False


# ---------------------------------------------------------------- review requests

REVIEW_TEXT_DEFAULT = ("Hi {name}! Thank you for visiting {stable} 🐴 We hope you enjoyed it. "
                       "Would you leave us a short Google review? It helps us a lot: {link}\nThank you!")


def review_link():
    return db.get("setting:review_link") or ""


def review_text():
    return db.get("setting:review_text") or REVIEW_TEXT_DEFAULT


def known_name(wa_id):
    for raw in db.lrange("log", 0, 299):
        try:
            e = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if e.get("wa") == wa_id and e.get("name"):
            return e["name"].split()[0]
    return ""


def send_review_request(wa_id, name="", force=False):
    """Returns 'sent', 'template', 'skipped', 'nolink' or 'failed'."""
    link = review_link()
    if not link:
        return "nolink"
    if not force and db.exists(f"review:{wa_id}"):
        return "skipped"
    name = name or known_name(wa_id) or "there"
    body = review_text().replace("{name}", name).replace("{stable}", STABLE_NAME).replace("{link}", link)
    if send_text(wa_id, body):
        result = "sent"
    elif REVIEW_TEMPLATE and wa_post({
        "messaging_product": "whatsapp", "to": wa_id, "type": "template",
        "template": {"name": REVIEW_TEMPLATE, "language": {"code": REVIEW_TEMPLATE_LANG},
                     "components": [{"type": "body", "parameters": [{"type": "text", "text": name}]}]},
    }):
        result = "template"
    else:
        return "failed"
    db.set(f"review:{wa_id}", "1", ex=60 * 60 * 24 * 90)
    add_log({"wa": wa_id, "name": name, "q": "(review request)", "reply": body, "cat": "review"})
    return result


def review_command(args, force=False):
    numbers = []
    for chunk in re.split(r"[,;\n]+", args):
        whole = re.sub(r"[\s+\-()]", "", chunk)
        if whole.isdigit() and 8 <= len(whole) <= 15:
            numbers.append(whole)
        else:
            numbers += [re.sub(r"\D", "", t) for t in chunk.split() if 8 <= len(re.sub(r"\D", "", t)) <= 15]
    if not numbers:
        return "Write the customer's number, e.g. review 971501234567 (several numbers are fine)."
    if not review_link():
        return "Add the Google review link on the admin page first (Settings → Review link)."
    res = {"sent": [], "template": [], "skipped": [], "failed": []}
    for n in numbers:
        n = re.sub(r"\D", "", n)
        r = send_review_request(n, force=force)
        res.setdefault(r, []).append(n)
    out = []
    if res["sent"] or res["template"]:
        out.append(f"⭐ Review request sent to {len(res['sent']) + len(res['template'])}.")
    if res["skipped"]:
        out.append("Already asked in the last 90 days (use review! to send anyway): " + ", ".join(res["skipped"]))
    if res["failed"]:
        out.append("Could not send (customer has not written in 24 h"
                   + ("" if REVIEW_TEMPLATE else "; an approved review template is needed") + "): " + ", ".join(res["failed"]))
    return "\n".join(out)


# ---------------------------------------------------------------- daily summary

def summary_enabled():
    v = db.get("setting:summary_on")
    return SUMMARY_DEFAULT_ON if v is None else v == "1"


def summary_time():
    v = db.get("setting:summary_time") or SUMMARY_TIME_DEFAULT
    return v if re.fullmatch(r"[0-2]\d:[0-5]\d", v) else "20:00"


def day_entries(day):
    out = []
    for raw in db.lrange("log", 0, 299):
        try:
            e = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if e.get("ts", "").startswith(day):
            out.append(e)
    return list(reversed(out))


def build_summary(day=None):
    day = day or today()
    s = get_stats(day)
    entries = day_entries(day)
    head = (f"📊 *Daily summary {datetime.now(TZ).strftime('%a %d %b')}*\n"
            f"{s['messages']} messages · {s['auto']} answered automatically · {s['handoff']} for you"
            + (f" · {s['errors']} errors" if s["errors"] else ""))
    if not entries:
        return head + "\n\nNo customer messages today."
    open_items = [e for e in entries if e.get("cat") in ("booking", "needs_manager", "complaint", "forwarded", "error")]
    lines = []
    for e in entries:
        lines.append(f"- [{e.get('cat', '')}] {e.get('name') or 'Customer'} (+{e.get('wa', '')}): "
                     f"{(e.get('q') or '')[:220]} || bot: {(e.get('reply') or '')[:160]}")
    try:
        if not claude:
            raise RuntimeError("no Claude")
        prompt = (
            "Write a short WhatsApp daily report for the manager of a horse riding ranch, in English. "
            "Plain text, *bold* allowed, no headings with #, max 15 lines. Three parts:\n"
            "1. *Most asked*: the main topics customers asked about today (with counts if useful).\n"
            "2. *Needs you*: every open request that needs the manager (bookings handled by the manager, birthdays, courses, "
            "photoshoots, complaints, unanswered questions): name, +number and what they want, one line each. "
            "Write 'Nothing open' if none.\n"
            "3. *Add to knowledge base*: questions the bot could not answer well, as short suggestions. Skip if none.\n\n"
            "Today's conversations ([category] customer: question || bot reply):\n" + "\n".join(lines[:150])
        )
        resp = claude.messages.create(model=CLAUDE_MODEL, max_tokens=900, messages=[{"role": "user", "content": prompt}])
        body = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        return head + "\n\n" + body
    except Exception as e:
        log.error("Summary via Claude failed: %s", e)
        if not open_items:
            return head + "\n\nNothing open."
        items = "\n".join(f"• {e.get('name') or 'Customer'} (+{e.get('wa', '')}): {(e.get('q') or '')[:120]}" for e in open_items[:20])
        return head + "\n\n*Needs you:*\n" + items


def send_daily_summary(force=False):
    if not (MANAGER_WHATSAPP or MANAGER_EMAIL):
        return False
    if not force and not db.set(f"summary:sent:{today()}", "1", ex=60 * 60 * 48, nx=True):
        return False
    notify_manager(build_summary(), subject="Daily summary - Stable Assistant")
    return True


def scheduler_loop():
    while True:
        try:
            if summary_enabled() and datetime.now(TZ).strftime("%H:%M") >= summary_time():
                if send_daily_summary():
                    log.info("Daily summary sent")
        except Exception:
            log.exception("Scheduler error")
        time.sleep(60)


if env("DISABLE_SCHEDULER").lower() != "true":
    threading.Thread(target=scheduler_loop, daemon=True).start()

# ---------------------------------------------------------------- manager commands

HELP = """*Stable Assistant commands*
ok 12 - send draft #12 as it is
edit 12 Your text - send your own text instead of draft #12
reply 9715XXXXXXXX Your text - write to a customer (bot pauses for them {h}h)
pause 9715XXXXXXXX - stop the bot for that customer
resume 9715XXXXXXXX - bot answers that customer again
paused - list paused customers
draft on / draft off - approve every reply first, or send automatically
bot on / bot off - switch the whole assistant on or off
stats - today's numbers
summary - today's summary now
review 9715XXXXXXXX - ask a visitor for a Google review (several numbers OK)"""


def manager_command(text):
    t = text.strip()
    low = t.lower()

    m = re.match(r"^(ok|send)\s+#?(\d+)\s*$", low)
    if m:
        d = get_draft(m.group(2))
        if not d:
            return send_text(MANAGER_WHATSAPP, f"Draft #{m.group(2)} not found or expired.")
        ok = send_text(d["to"], d["reply"])
        if ok and d.get("photos"):
            send_photos(d["to"], d["photos"])
        if ok:
            h = get_history(d["to"]) + [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": d["reply"]}]
            save_history(d["to"], h)
            db.delete(f"draft:{m.group(2)}")
        return send_text(MANAGER_WHATSAPP, f"✅ Sent to {d['name'] or d['to']}." if ok else "❌ Sending failed (customer's 24h window may have closed).")

    m = re.match(r"^edit\s+#?(\d+)\s+([\s\S]+)$", t, re.I)
    if m:
        d = get_draft(m.group(1))
        if not d:
            return send_text(MANAGER_WHATSAPP, f"Draft #{m.group(1)} not found or expired.")
        body = m.group(2).strip()
        ok = send_text(d["to"], body)
        if ok:
            h = get_history(d["to"]) + [{"role": "user", "content": d["q"]}, {"role": "assistant", "content": body}]
            save_history(d["to"], h)
            db.delete(f"draft:{m.group(1)}")
        return send_text(MANAGER_WHATSAPP, "✅ Your text was sent." if ok else "❌ Sending failed.")

    m = re.match(r"^reply\s+\+?(\d{8,15})\s+([\s\S]+)$", t, re.I)
    if m:
        to = re.sub(r"\D", "", m.group(1))
        body = m.group(2).strip()
        ok = send_text(to, body)
        if ok:
            pause(to)
            h = get_history(to) + [{"role": "user", "content": "(customer conversation continued with the manager)"}, {"role": "assistant", "content": body}]
            save_history(to, h)
        return send_text(MANAGER_WHATSAPP, f"✅ Sent. Bot paused for {to} for {PAUSE_HOURS}h (send 'resume {to}' to undo)." if ok else "❌ Sending failed.")

    m = re.match(r"^(pause|resume)\s+\+?(\d{8,15})\s*$", low)
    if m:
        to = re.sub(r"\D", "", m.group(2))
        if m.group(1) == "pause":
            pause(to)
            return send_text(MANAGER_WHATSAPP, f"⏸️ Bot paused for {to} for {PAUSE_HOURS}h. Their messages come to you.")
        resume(to)
        return send_text(MANAGER_WHATSAPP, f"▶️ Bot answers {to} again.")

    if low == "paused":
        p = paused_list()
        return send_text(MANAGER_WHATSAPP, "Paused: " + (", ".join(p) if p else "nobody"))

    if low in ("draft on", "draft off"):
        db.set("setting:draft_mode", "1" if low.endswith("on") else "0")
        return send_text(MANAGER_WHATSAPP, "📝 Draft mode ON: you approve every reply." if low.endswith("on") else "🤖 Draft mode OFF: routine questions are answered automatically.")

    if low in ("bot on", "bot off"):
        db.set("setting:bot_enabled", "1" if low.endswith("on") else "0")
        return send_text(MANAGER_WHATSAPP, "Assistant ON." if low.endswith("on") else "Assistant OFF: all messages are forwarded to you.")

    m = re.match(r"^review(!?)\s+([\s\S]+)$", low)
    if m:
        return send_text(MANAGER_WHATSAPP, review_command(m.group(2), force=bool(m.group(1))))

    if low == "summary":
        return send_text(MANAGER_WHATSAPP, build_summary())

    if low == "stats":
        s = get_stats()
        return send_text(MANAGER_WHATSAPP,
                         f"Today: {s['messages']} messages, {s['auto']} answered automatically, {s['handoff']} for you, {s['errors']} errors.\n"
                         f"Draft mode: {'ON' if draft_mode() else 'OFF'} · Bot: {'ON' if bot_enabled() else 'OFF'}")

    return send_text(MANAGER_WHATSAPP, HELP.format(h=PAUSE_HOURS))

# ---------------------------------------------------------------- incoming messages

def download_media(media_id):
    """Download a WhatsApp media file (voice note) -> (bytes, mime) or (None, None)."""
    try:
        h = {"Authorization": f"Bearer {WHATSAPP_TOKEN}"}
        meta = requests.get(f"https://graph.facebook.com/{GRAPH_VERSION}/{media_id}", headers=h, timeout=20)
        if meta.status_code >= 300:
            log.error("Media lookup failed %s: %s", meta.status_code, meta.text[:300])
            return None, None
        info = meta.json()
        f = requests.get(info["url"], headers=h, timeout=60)
        if f.status_code >= 300:
            log.error("Media download failed %s", f.status_code)
            return None, None
        return f.content, info.get("mime_type", "audio/ogg")
    except Exception as e:
        log.error("Media download error: %s", e)
        return None, None


def transcribe(audio, mime):
    """Speech to text. ElevenLabs Scribe first, OpenAI Whisper as fallback."""
    name = "voice.ogg" if "ogg" in (mime or "") else "voice.m4a"
    if ELEVENLABS_API_KEY:
        try:
            r = requests.post(
                "https://api.elevenlabs.io/v1/speech-to-text",
                headers={"xi-api-key": ELEVENLABS_API_KEY},
                data={"model_id": STT_MODEL},
                files={"file": (name, audio, mime or "audio/ogg")},
                timeout=90,
            )
            if r.status_code < 300:
                txt = (r.json().get("text") or "").strip()
                if txt:
                    return txt
            log.error("ElevenLabs STT failed %s: %s", r.status_code, r.text[:300])
        except Exception as e:
            log.error("ElevenLabs STT error: %s", e)
    if OPENAI_API_KEY:
        try:
            r = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                data={"model": "whisper-1"},
                files={"file": (name, audio, mime or "audio/ogg")},
                timeout=90,
            )
            if r.status_code < 300:
                txt = (r.json().get("text") or "").strip()
                if txt:
                    return txt
            log.error("Whisper STT failed %s: %s", r.status_code, r.text[:300])
        except Exception as e:
            log.error("Whisper STT error: %s", e)
    return None


def voice_to_text(msg):
    t = msg.get("type")
    media_id = (msg.get(t) or {}).get("id")
    if not media_id or not (ELEVENLABS_API_KEY or OPENAI_API_KEY):
        return None
    audio, mime = download_media(media_id)
    if not audio:
        return None
    txt = transcribe(audio, mime)
    if txt:
        log.info("Voice message transcribed (%d chars)", len(txt))
    return txt


def extract_text(msg):
    t = msg.get("type")
    if t == "text":
        return msg["text"].get("body", "")
    if t == "interactive":
        i = msg.get("interactive", {})
        return (i.get("button_reply") or i.get("list_reply") or {}).get("title", "")
    if t == "button":
        return msg.get("button", {}).get("text", "")
    if t in ("image", "document", "video"):
        cap = msg.get(t, {}).get("caption", "")
        return f"[Customer sent a {t}] {cap}".strip()
    if t == "location":
        return "[Customer shared a location]"
    if t in ("audio", "voice"):
        return None
    return None


def handle_message(msg, name):
    wa_id = msg.get("from", "")
    mid = msg.get("id", "")
    if not db.set(f"seen:{mid}", "1", ex=86400, nx=True):
        return  # duplicate delivery from Meta

    text = extract_text(msg)
    is_voice = False
    if text is None and msg.get("type") in ("audio", "voice"):
        spoken = voice_to_text(msg)
        if spoken:
            text, is_voice = spoken, True

    if MANAGER_WHATSAPP and wa_id == MANAGER_WHATSAPP:
        if text:
            manager_command(text)
        return

    stat("messages")

    if text is None:
        send_text(wa_id, "Thanks for your message! Please write your question as text so we can help you quickly 🙏")
        notify_manager(f"🎤 {name or wa_id} (+{wa_id}) sent a voice message or unsupported file. Please check WhatsApp.")
        stat("handoff")
        return

    if not bot_enabled() or is_paused(wa_id):
        notify_manager(f"💬 {name or 'Customer'} (+{wa_id}):\n{text}\n\nAnswer with: reply {wa_id} your text")
        add_log({"wa": wa_id, "name": name, "q": text, "reply": "(forwarded to manager)", "cat": "forwarded"})
        if not bot_enabled():
            save_lead(wa_id, name, text, "forwarded", "", "other")
        stat("handoff")
        return

    if is_voice:
        text = "[Voice message] " + text

    try:
        r = ask_claude(wa_id, name, text)
    except Exception as e:
        log.exception("Claude error")
        stat("errors")
        send_text(wa_id, "Thanks for your message! Our team will get back to you shortly.")
        notify_manager(f"⚠️ Assistant error. Please answer {name or 'customer'} (+{wa_id}) yourself:\n{text}\n\nAnswer with: reply {wa_id} your text")
        add_log({"wa": wa_id, "name": name, "q": text, "reply": f"(error: {e})", "cat": "error"})
        return

    cat, reply, summary = r["category"], r["reply"], r.get("summary", "")
    photos = (r.get("photos") or "").strip().lower()
    if photos not in load_photos():
        photos = ""
    who = f"{name or 'Customer'} (+{wa_id})"

    if draft_mode():
        n = save_draft(wa_id, name, text, reply, photos)
        head = LABELS.get(cat, "💬 Routine question")
        pic = f"\n📷 + photos: {photos}" if photos else ""
        notify_manager(
            f"{head} · draft #{n}\n{who}: {text}\n\n🤖 Draft reply:\n{reply}{pic}\n\n"
            f"Send it: ok {n}\nYour own text: edit {n} your text"
        )
        stat("handoff" if cat != "answer" else "auto")
        if cat != "answer":
            save_lead(wa_id, name, text, cat, summary, r.get("topic", ""))
        add_log({"wa": wa_id, "name": name, "q": text, "reply": reply, "cat": cat, "summary": summary, "draft": n})
        return

    send_text(wa_id, reply)
    if photos:
        send_photos(wa_id, photos)
    save_history(wa_id, get_history(wa_id) + [{"role": "user", "content": text}, {"role": "assistant", "content": reply}])
    add_log({"wa": wa_id, "name": name, "q": text, "reply": reply, "cat": cat, "summary": summary})

    if cat == "answer":
        stat("auto")
    else:
        stat("handoff")
        save_lead(wa_id, name, text, cat, summary, r.get("topic", ""))
        notify_manager(
            f"{LABELS[cat]}\n{summary or 'Customer needs you.'}\n\n{who}: {text}\n🤖 Bot replied: {reply}\n\n"
            f"Answer with: reply {wa_id} your text",
            subject=f"{LABELS[cat]} - {name or wa_id}",
        )


def process_payload(data):
    try:
        for entry in data.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                names = {c.get("wa_id"): c.get("profile", {}).get("name", "") for c in value.get("contacts", [])}
                for msg in value.get("messages", []):
                    handle_message(msg, names.get(msg.get("from"), ""))
    except Exception:
        log.exception("Payload processing failed")

# ---------------------------------------------------------------- routes: webhook

@app.get("/")
def health():
    return "Stable Assistant is running"


@app.get("/webhook")
def verify():
    if request.args.get("hub.mode") == "subscribe" and request.args.get("hub.verify_token") == VERIFY_TOKEN:
        return request.args.get("hub.challenge", ""), 200
    return "Forbidden", 403


@app.post("/webhook")
def webhook():
    raw = request.get_data()
    if APP_SECRET:
        sig = request.headers.get("X-Hub-Signature-256", "")
        good = "sha256=" + hmac.new(APP_SECRET.encode(), raw, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, good):
            log.warning("Bad webhook signature")
            return "Bad signature", 403
    try:
        data = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        return "ok", 200
    threading.Thread(target=process_payload, args=(data,), daemon=True).start()
    return "ok", 200

# ---------------------------------------------------------------- routes: admin

def authorized():
    a = request.authorization
    return bool(ADMIN_PASSWORD) and a is not None and hmac.compare_digest(a.password or "", ADMIN_PASSWORD)


def need_auth():
    return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="Stable Assistant"'})


ADMIN_HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Stable Assistant admin</title>
<style>
body{{margin:0;font:16px/1.5 system-ui,sans-serif;background:#f4efe4;color:#18272a}}
header{{background:#0f3436;color:#fff;padding:18px 20px}}h1{{margin:0;font-size:24px}}
main{{max-width:980px;margin:auto;padding:20px;display:grid;gap:20px}}
.card{{background:#fff;border-radius:14px;padding:18px;border:1px solid #e2d9c6}}
h2{{margin:0 0 10px;font-size:19px}}textarea{{width:100%;min-height:420px;font:14px/1.5 ui-monospace,monospace;padding:12px;border:1px solid #ddd;border-radius:10px;box-sizing:border-box}}
button{{background:#0f3436;color:#fff;border:0;border-radius:10px;padding:12px 18px;font-size:15px;cursor:pointer;margin-top:10px}}
.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}.stats div{{background:#f4efe4;border-radius:10px;padding:10px}}
.stats b{{display:block;font-size:26px}}table{{width:100%;border-collapse:collapse;font-size:14px}}
td,th{{text-align:left;padding:8px 6px;border-top:1px solid #eee;vertical-align:top}}.cat{{font-weight:600;color:#a2591f}}
.msg{{background:#e5f4e4;padding:10px;border-radius:10px;margin-bottom:10px}}
@media(max-width:600px){{.stats{{grid-template-columns:repeat(2,1fr)}}td,th{{display:block;border:0;padding:2px 0}}tr{{display:block;border-top:1px solid #eee;padding:8px 0}}thead{{display:none}}}}
</style></head><body><header><h1>Stable Assistant · {stable}</h1></header><main>
{flash}
<section class="card"><h2>Today</h2><div class="stats">
<div><b>{messages}</b>messages</div><div><b>{auto}</b>answered automatically</div><div><b>{handoff}</b>for manager</div><div><b>{errors}</b>errors</div></div></section>
{sheet_button}
<section class="card"><h2>Settings</h2><form method="post" action="/admin/settings">
<label><input type="checkbox" name="draft_mode" {draft_checked}> Draft mode: manager approves every reply before it is sent</label><br>
<label><input type="checkbox" name="bot_enabled" {bot_checked}> Assistant on (off: every message is forwarded to the manager)</label><br>
<label><input type="checkbox" name="summary_on" {summary_checked}> Daily summary to the manager on WhatsApp at
<input type="time" name="summary_time" value="{summary_time}" style="font-size:16px;padding:4px 6px"> (UAE time)</label><br>
<label style="display:block;margin-top:10px">Google review link<br>
<input name="review_link" value="{review_link}" placeholder="https://g.page/r/.../review" style="width:100%;font-size:16px;padding:10px;border:1px solid #ddd;border-radius:10px;box-sizing:border-box"></label>
<label style="display:block;margin-top:10px">Review request message ({{name}} and {{link}} are filled in automatically)<br>
<textarea name="review_text" style="min-height:90px;font-family:inherit">{review_text}</textarea></label>
<button>Save settings</button></form>
<p>Paused customers: {paused}</p></section>
<section class="card"><h2>Knowledge base</h2>
<p>Everything the assistant knows. Write it the way you would answer a customer. Changes apply to the next message.</p>
<form method="post" action="/admin/kb"><textarea name="kb">{kb}</textarea><button>Save knowledge base</button></form></section>
<section class="card"><h2>Photos</h2>
<p>The bot sends up to {max_photos} photos of a topic when they help (for example when someone asks about the chalets). Use short topic words like <b>chalets</b>, <b>ponies</b>, <b>birthday</b>, <b>arena</b>.</p>
<form method="post" action="/admin/upload" enctype="multipart/form-data" style="display:grid;gap:10px;background:#f4efe4;padding:14px;border-radius:12px;margin-bottom:14px">
<b>Upload from phone or computer</b>
<input name="topic" list="topics" placeholder="Topic, e.g. chalets" required style="font-size:16px;padding:12px;border:1px solid #ddd;border-radius:10px">
<datalist id="topics">{topic_options}</datalist>
<input type="file" name="files" accept="image/*" multiple required style="font-size:16px">
<button>Upload photos</button></form>
<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:10px;margin-bottom:14px">{gallery}</div>
<details><summary>Advanced: edit photo links as text</summary>
<p>One photo per line: <b>topic: image link</b>. Links must start with https:// and open the picture directly. Topics: {photo_topics}</p>
<form method="post" action="/admin/photos"><textarea name="photos" style="min-height:180px" placeholder="{photo_example}">{photos}</textarea><button>Save photo links</button></form></details></section>
<section class="card"><h2>Recent messages</h2><table><thead><tr><th>Time</th><th>Customer</th><th>Question</th><th>Reply</th></tr></thead><tbody>{rows}</tbody></table></section>
</main></body></html>"""


def photo_gallery():
    cards = []
    for topic, urls in sorted(load_photos().items()):
        for i, u in enumerate(urls):
            extra = "" if i < MAX_PHOTOS else " (not sent)"
            cards.append(
                f'<div style="border:1px solid #e2d9c6;border-radius:10px;overflow:hidden;background:#fff">'
                f'<img src="{html.escape(u)}" alt="" style="width:100%;height:110px;object-fit:cover;display:block">'
                f'<form method="post" action="/admin/photo-delete" style="padding:6px;display:flex;justify-content:space-between;align-items:center;gap:6px">'
                f'<small>{html.escape(topic)}{extra}</small><input type="hidden" name="url" value="{html.escape(u)}">'
                f'<button style="margin:0;padding:6px 10px;font-size:13px;background:#a2391f">Delete</button></form></div>'
            )
    return "".join(cards) or "<small>No photos yet.</small>"


@app.get("/admin")
def admin():
    if not authorized():
        return need_auth()
    s = get_stats()
    rows = []
    for raw in db.lrange("log", 0, 59):
        try:
            e = json.loads(raw)
        except json.JSONDecodeError:
            continue
        cat = e.get("cat", "")
        tag = "" if cat == "answer" else f'<div class="cat">{html.escape(cat)}{" · draft #" + str(e["draft"]) if e.get("draft") else ""}</div>'
        rows.append(
            f"<tr><td>{html.escape(e.get('ts', ''))}</td>"
            f"<td>{html.escape(e.get('name') or '')}<br>+{html.escape(e.get('wa', ''))}</td>"
            f"<td>{html.escape(e.get('q', ''))}</td>"
            f"<td>{tag}{html.escape(e.get('reply', ''))}</td></tr>"
        )
    flash = request.args.get("saved")
    page = ADMIN_HTML.format(
        stable=html.escape(STABLE_NAME),
        flash=f'<div class="msg">Saved: {html.escape(flash)}</div>' if flash else "",
        draft_checked="checked" if draft_mode() else "",
        summary_checked="checked" if summary_enabled() else "",
        sheet_button=(f'<a href="{html.escape(SHEET_LINK)}" target="_blank" style="display:block;text-align:center;background:#1e7a46;color:#fff;padding:14px;border-radius:12px;text-decoration:none;font-weight:600">📋 Open lead list (Google Sheet)</a>' if SHEET_LINK.startswith("https://") else ""),
        summary_time=summary_time(),
        review_link=html.escape(review_link()),
        review_text=html.escape(review_text()),
        bot_checked="checked" if bot_enabled() else "",
        paused=html.escape(", ".join(paused_list()) or "nobody"),
        kb=html.escape(load_kb()),
        photos=html.escape(load_photos_text()),
        photo_example=html.escape(PHOTO_EXAMPLE),
        max_photos=MAX_PHOTOS,
        topic_options="".join(f'<option value="{html.escape(t)}">' for t in sorted(load_photos())),
        gallery=photo_gallery(),
        photo_topics=html.escape(", ".join(f"{t} ({len(u)})" for t, u in sorted(load_photos().items())) or "none yet"),
        rows="".join(rows) or '<tr><td colspan="4">No messages yet.</td></tr>',
        **s,
    )
    return page


@app.post("/admin/kb")
def admin_kb():
    if not authorized():
        return need_auth()
    kb = request.form.get("kb", "").strip()
    if kb:
        db.set("kb", kb)
    return Response(status=303, headers={"Location": "/admin?saved=knowledge%20base"})


@app.post("/admin/photos")
def admin_photos():
    if not authorized():
        return need_auth()
    db.set("photos", request.form.get("photos", "").strip())
    return Response(status=303, headers={"Location": "/admin?saved=photos"})


@app.get("/p/<pid>.jpg")
def public_photo(pid):
    if not re.fullmatch(r"[0-9a-f]{16}", pid):
        return "Not found", 404
    b64 = db.get(f"img:{pid}")
    if not b64:
        return "Not found", 404
    return Response(base64.b64decode(b64), mimetype="image/jpeg",
                    headers={"Cache-Control": "public, max-age=31536000"})


@app.post("/admin/upload")
def admin_upload():
    if not authorized():
        return need_auth()
    if Image is None:
        return Response(status=303, headers={"Location": "/admin?saved=ERROR%20-%20Pillow%20missing"})
    topic = re.sub(r"[^a-z0-9_-]", "", (request.form.get("topic") or "").strip().lower().replace(" ", "-"))
    if not topic:
        return Response(status=303, headers={"Location": "/admin?saved=ERROR%20-%20write%20a%20topic%20first"})
    lines, ok, bad = [], 0, 0
    for f in request.files.getlist("files"):
        raw = f.read()
        if not raw:
            continue
        try:
            pid = store_image(raw)
            lines.append(f"{topic}: {public_base()}/p/{pid}.jpg")
            ok += 1
        except Exception as e:
            log.error("Photo upload failed: %s", e)
            bad += 1
    if lines:
        current = load_photos_text().strip()
        db.set("photos", (current + "\n" if current else "") + "\n".join(lines))
    msg = f"{ok} photo(s) uploaded to {topic}" + (f", {bad} failed" if bad else "")
    return Response(status=303, headers={"Location": "/admin?saved=" + requests.utils.quote(msg)})


@app.post("/admin/photo-delete")
def admin_photo_delete():
    if not authorized():
        return need_auth()
    url = (request.form.get("url") or "").strip()
    keep = [l for l in load_photos_text().splitlines() if l.split(":", 1)[-1].strip() != url]
    db.set("photos", "\n".join(keep))
    m = re.search(r"/p/([0-9a-f]{16})\.jpg$", url)
    if m:
        db.delete(f"img:{m.group(1)}")
    return Response(status=303, headers={"Location": "/admin?saved=photo%20deleted"})


@app.post("/admin/settings")
def admin_settings():
    if not authorized():
        return need_auth()
    db.set("setting:draft_mode", "1" if request.form.get("draft_mode") else "0")
    db.set("setting:bot_enabled", "1" if request.form.get("bot_enabled") else "0")
    db.set("setting:summary_on", "1" if request.form.get("summary_on") else "0")
    link = (request.form.get("review_link") or "").strip()
    if not link or link.startswith("https://"):
        db.set("setting:review_link", link)
    rt = (request.form.get("review_text") or "").strip()
    if rt:
        db.set("setting:review_text", rt)
    t = (request.form.get("summary_time") or "").strip()
    if re.fullmatch(r"[0-2]\d:[0-5]\d", t):
        if t != summary_time():
            db.delete(f"summary:sent:{today()}")  # new time today -> allow sending again
        db.set("setting:summary_time", t)
    return Response(status=303, headers={"Location": "/admin?saved=settings"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
