import hmac
import logging
import os
import time
from html import escape
from urllib.parse import quote_plus

import requests
import uvicorn
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from core.config import get_settings
from database import repository as repo
from database.connection import open_connection
from services import admin_service, conversation_service, lead_service
from services.admin_service import STAGE_LABELS, STAGES
from services.followup_service import run_automated_followups, send_manual_followup


# -------------------------------
# Configuration
# -------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

settings = get_settings()

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

if not BOT_TOKEN:
    raise RuntimeError(
        "TELEGRAM_BOT_TOKEN is missing. Add it to your .env file."
    )

BASE_URL = f"https://api.telegram.org/bot{BOT_TOKEN}"

app = FastAPI()


# -------------------------------
# Telegram API helper
# -------------------------------

def telegram_request(method, payload=None, timeout=15):
    response = requests.post(
        f"{BASE_URL}/{method}",
        json=payload or {},
        timeout=timeout,
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("ok"):
        raise RuntimeError(data.get("description", "Telegram API error"))

    return data["result"]


# -------------------------------
# Send Telegram reply
# -------------------------------

def send_message(chat_id, text):
    if not text:
        text = "Sorry, I couldn't generate a response."

    telegram_request(
        "sendMessage",
        {
            "chat_id": chat_id,
            "text": text[:4096],
        },
    )


# -------------------------------
# Helper: keep existing conversation active
# -------------------------------

def _ensure_conversation_open(conn, conversation_id: int) -> None:
    """Reopen a completed/closed conversation so the same chat continues on the same lead."""
    cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(conversations)").fetchall()
    }
    updates = []
    if "status" in cols:
        updates.append("status = 'active'")
    if "closed_at" in cols:
        updates.append("closed_at = NULL")
    if "ended_at" in cols:
        updates.append("ended_at = NULL")
    if "is_closed" in cols:
        updates.append("is_closed = 0")
    if updates:
        conn.execute(
            f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?",
            (conversation_id,),
        )


# -------------------------------
# Process customer message
# -------------------------------

def handle_message(message):
    chat_id = message["chat"]["id"]
    message_text = message.get("text", "").strip()

    if not message_text:
        send_message(
            chat_id,
            "Please send a text message so I can assist you."
        )
        return

    session_identifier = f"telegram-{chat_id}"

    conn = None

    try:
        conn = open_connection()

        # Always reuse the existing conversation for this Telegram chat_id
        conversation = repo.get_conversation_by_session_identifier(
            conn,
            session_identifier,
        )

        if conversation is None:
            conversation_id = lead_service.start_conversation(
                conn,
                channel="telegram",
                session_identifier=session_identifier,
                default_country_code=settings.default_country_code,
            )
        else:
            conversation_id = conversation["id"]
            _ensure_conversation_open(conn, conversation_id)

        # Save incoming customer message
        lead_service.record_customer_message(
            conn,
            conversation_id,
            message_text,
        )

        # Reset automated follow-up timer since customer replied
        conv_row = repo.get_conversation(conn, conversation_id)
        if conv_row and conv_row.get("lead_id"):
            repo.reset_auto_followup_stage(conn, conv_row["lead_id"])

        # Run existing AI pipeline (auto-retry up to 2 times on Groq 429 rate limits)
        result = None
        for attempt in range(3):
            result = conversation_service.process_turn(
                conn,
                conversation_id,
                settings,
            )
            if result.reply or "429" not in str(result.error or ""):
                break
            logger.warning(
                "Groq 429 rate limit hit (attempt %d/3); retrying in 15s...",
                attempt + 1,
            )
            time.sleep(15)

        # Send generated AI reply
        if result and result.reply:
            send_message(chat_id, result.reply.text)
        else:
            logger.error(
                "AI processing failed: %s",
                result.error if result else "Unknown error",
            )
            send_message(
                chat_id,
                "Sorry, something went wrong. Please try again."
            )

    except Exception:
        logger.exception("Error processing Telegram message")

        try:
            send_message(
                chat_id,
                "Sorry, something went wrong. Please try again later."
            )
        except Exception:
            logger.exception("Could not send error message")

    finally:
        if conn is not None:
            conn.close()


# -------------------------------
# Handle /start command
# -------------------------------

def handle_start(chat_id):
    send_message(
        chat_id,
        "Hello! Welcome to our AI-powered business assistant.\n\n"
        "Tell me about your business requirements, "
        "and I'll help you with the next steps."
    )


# -------------------------------
# Webhook & Health Routes
# -------------------------------

@app.post("/webhook")
async def telegram_webhook(request: Request):
    update = await request.json()
    message = update.get("message")

    if message:
        chat_id = message["chat"]["id"]
        message_text = message.get("text", "").strip()

        if message_text == "/start":
            handle_start(chat_id)
        elif message_text.startswith("/"):
            send_message(
                chat_id,
                "I currently support text conversations. "
                "Please send me your business requirements."
            )
        else:
            handle_message(message)

    return {"ok": True}


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "service": "Telegram Lead Assistant"}


# -------------------------------
# Built-in Web CRM (/crm)
# -------------------------------

def _check_crm_auth(request: Request) -> bool:
    expected = os.getenv("CRM_PASSWORD", "")
    if not expected:
        return True
    token = request.cookies.get("crm_auth", "")
    return hmac.compare_digest(token, expected)


def _page_shell(title: str, body: str) -> HTMLResponse:
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 1100px; margin: 0 auto; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
    h1, h2, h3 {{ margin-top: 0; color: #f8fafc; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid #334155; }}
    th {{ color: #94a3b8; font-weight: 600; }}
    a {{ color: #38bdf8; text-decoration: none; }}
    input, select, textarea {{ width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc;
      border: 1px solid #475569; border-radius: 6px; padding: 8px 10px; margin: 6px 0 12px; font-family: inherit; }}
    button {{ background: #2563eb; color: #fff; border: none; border-radius: 6px; padding: 9px 16px;
      font-weight: 600; cursor: pointer; }}
    button:hover {{ background: #1d4ed8; }}
    .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #334155; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }}
    .msg-user {{ background: #0f172a; padding: 10px 12px; border-radius: 8px; margin: 8px 0; border-left: 3px solid #38bdf8; }}
    .msg-bot {{ background: #172554; padding: 10px 12px; border-radius: 8px; margin: 8px 0; border-left: 3px solid #22c55e; }}
    .flash {{ background: #064e3b; border: 1px solid #10b981; padding: 10px 14px; border-radius: 8px; margin-bottom: 16px; }}
  </style>
</head>
<body><div class="wrap">{body}</div></body>
</html>"""
    return HTMLResponse(html)


@app.get("/crm", response_class=HTMLResponse)
def crm_home(request: Request, msg: str = ""):
    if not _check_crm_auth(request):
        return _page_shell(
            "Team CRM Login",
            """<div class="card" style="max-width:400px;margin:60px auto;">
              <h2>Lead_Assistant Team CRM</h2>
              <form method="post" action="/crm/login">
                <label>Team Password</label>
                <input type="password" name="password" required autofocus>
                <button type="submit">Login</button>
              </form>
            </div>""",
        )

    conn = open_connection()
    try:
        leads = repo.list_leads(conn, limit=200)
    finally:
        conn.close()

    flash = f'<div class="flash">{escape(msg)}</div>' if msg else ""
    rows = ""
    for l in leads:
        name = escape(l["customer_name"] or "Unknown")
        service = escape(l["service_intent"] or "—")
        cat = escape(l["category"] or "—")
        score = f"{l['score']}/100" if l["score"] is not None else "—"
        status = escape(STAGE_LABELS.get(l["status"], l["status"]))
        auto_stage = l.get("auto_followup_stage", 0)
        manual_cnt = l.get("manual_followup_count", 0)
        last_dt = escape((l["last_contact_date"] or "")[:16].replace("T", " "))
        rows += f"""<tr>
          <td><a href="/crm/lead/{l['id']}">#{l['id']}</a></td>
          <td><a href="/crm/lead/{l['id']}">{name}</a></td>
          <td>{service}</td>
          <td><span class="badge">{cat} · {score}</span></td>
          <td>{status}</td>
          <td>Auto: {auto_stage}/2 · Manual: {manual_cnt}</td>
          <td>{last_dt}</td>
        </tr>"""

    if not rows:
        rows = '<tr><td colspan="7">No leads yet. Send a message to your Telegram bot to create one.</td></tr>'

    body = f"""
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
      <h1>Lead_Assistant Team CRM ({len(leads)})</h1>
      <a href="/crm/logout">Logout</a>
    </div>
    {flash}
    <div class="card">
      <table>
        <thead>
          <tr><th>ID</th><th>Lead</th><th>Service</th><th>Score</th><th>Status</th><th>Follow-ups</th><th>Last Contact (UTC)</th></tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>"""
    return _page_shell("Lead_Assistant CRM", body)


@app.post("/crm/login")
def crm_login(password: str = Form(...)):
    expected = os.getenv("CRM_PASSWORD", "")
    if expected and not hmac.compare_digest(password, expected):
        return _page_shell(
            "Login Failed",
            '<div class="card" style="max-width:400px;margin:60px auto;"><p>Incorrect password.</p><a href="/crm">Try again</a></div>',
        )
    resp = RedirectResponse(url="/crm", status_code=303)
    resp.set_cookie("crm_auth", expected, httponly=True, samesite="lax", secure=True)
    return resp


@app.get("/crm/logout")
def crm_logout():
    resp = RedirectResponse(url="/crm", status_code=303)
    resp.delete_cookie("crm_auth")
    return resp


@app.get("/crm/lead/{lead_id}", response_class=HTMLResponse)
def crm_lead_detail(request: Request, lead_id: int, msg: str = ""):
    if not _check_crm_auth(request):
        return RedirectResponse(url="/crm", status_code=303)

    conn = open_connection()
    try:
        detail = admin_service.lead_detail(conn, lead_id)
    finally:
        conn.close()

    if detail is None:
        raise HTTPException(status_code=404, detail="Lead not found")

    lead = detail["lead"]
    flash = f'<div class="flash">{escape(msg)}</div>' if msg else ""
    status_opts = "".join(
        f'<option value="{s}" {"selected" if s == lead["status"] else ""}>{escape(STAGE_LABELS[s])}</option>'
        for s in STAGES
    )

    conv_html = ""
    for conv in detail["conversations"]:
        for m in conv["messages"]:
            css = "msg-user" if m["sender_role"] == "customer" else "msg-bot"
            who = "Customer" if m["sender_role"] == "customer" else m["sender_role"].title()
            ts = escape((m["sent_at"] or "")[:16].replace("T", " "))
            conv_html += f'<div class="{css}"><strong>{who}</strong> <small>({ts})</small><br>{escape(m["message_text"])}</div>'
    if not conv_html:
        conv_html = "<p>No messages yet.</p>"

    act_html = "".join(
        f"<li><strong>{escape(a['activity_type'])}</strong>: {escape(a['description'])} <small>({escape((a['created_at'] or '')[:16])})</small></li>"
        for a in detail["activities"]
    ) or "<li>No activity logged yet.</li>"

    body = f"""
    <p><a href="/crm">&larr; Back to all leads</a></p>
    {flash}
    <div class="card">
      <h2>#{lead['id']} · {escape(lead['customer_name'] or 'Unknown Customer')}</h2>
      <p>
        <strong>Service:</strong> {escape(lead['service_intent'] or '—')} &nbsp;|&nbsp;
        <strong>Score:</strong> {lead['score'] if lead['score'] is not None else '—'}/100 ({escape(lead['category'] or '—')}) &nbsp;|&nbsp;
        <strong>Status:</strong> {escape(STAGE_LABELS.get(lead['status'], lead['status']))} &nbsp;|&nbsp;
        <strong>Auto Follow-up Stage:</strong> {lead.get('auto_followup_stage', 0)}/2 &nbsp;|&nbsp;
        <strong>Manual Follow-ups:</strong> {lead.get('manual_followup_count', 0)}
      </p>
      <p>
        <strong>Phone:</strong> {escape(lead['phone'] or '—')} &nbsp;|&nbsp;
        <strong>Email:</strong> {escape(lead['email'] or '—')} &nbsp;|&nbsp;
        <strong>Company:</strong> {escape(lead['company'] or '—')} &nbsp;|&nbsp;
        <strong>Budget:</strong> {escape(lead['budget_text'] or '—')} &nbsp;|&nbsp;
        <strong>Timeline:</strong> {escape(lead['timeline'] or '—')}
      </p>
    </div>

    <div class="grid">
      <div class="card">
        <h3>Send Manual Telegram Follow-Up</h3>
        <form method="post" action="/crm/lead/{lead_id}/followup">
          <label>Sent By</label>
          <input type="text" name="sender_name" value="{escape(lead['assigned_salesperson'] or 'Team')}" required>
          <label>Message to Customer on Telegram</label>
          <textarea name="message" rows="4" placeholder="Hi! Checking in on your inquiry..." required></textarea>
          <button type="submit">Send on Telegram</button>
        </form>
      </div>

      <div class="card">
        <h3>Update Lead Status &amp; Salesperson</h3>
        <form method="post" action="/crm/lead/{lead_id}/update">
          <label>Stage</label>
          <select name="status">{status_opts}</select>
          <label>Assigned Salesperson</label>
          <input type="text" name="salesperson" value="{escape(lead['assigned_salesperson'] or '')}" placeholder="e.g. Dakshi">
          <label>Note (optional)</label>
          <input type="text" name="note" placeholder="Status update note">
          <button type="submit">Save Changes</button>
        </form>
      </div>
    </div>

    <div class="card">
      <h3>Conversation History</h3>
      {conv_html}
    </div>

    <div class="card">
      <h3>Activity &amp; Follow-Up Log</h3>
      <ul>{act_html}</ul>
    </div>"""
    return _page_shell(f"Lead #{lead_id}", body)


@app.post("/crm/lead/{lead_id}/followup")
def crm_send_followup(request: Request, lead_id: int, sender_name: str = Form("Team"), message: str = Form(...)):
    if not _check_crm_auth(request):
        return RedirectResponse(url="/crm", status_code=303)

    conn = open_connection()
    try:
        send_manual_followup(conn, lead_id, message.strip(), sender_name.strip() or "Team")
    except Exception as exc:
        return RedirectResponse(url=f"/crm/lead/{lead_id}?msg={quote_plus(f'Error: {exc}')}", status_code=303)
    finally:
        conn.close()

    return RedirectResponse(url=f"/crm/lead/{lead_id}?msg={quote_plus('Manual follow-up sent on Telegram')}", status_code=303)


@app.post("/crm/lead/{lead_id}/update")
def crm_update_lead(
    request: Request,
    lead_id: int,
    status: str = Form(...),
    salesperson: str = Form(""),
    note: str = Form(""),
):
    if not _check_crm_auth(request):
        return RedirectResponse(url="/crm", status_code=303)

    conn = open_connection()
    try:
        admin_service.change_status(conn, lead_id, status, note.strip() or None)
        admin_service.assign_salesperson(conn, lead_id, salesperson.strip())
    finally:
        conn.close()

    return RedirectResponse(url=f"/crm/lead/{lead_id}?msg={quote_plus('Lead updated')}", status_code=303)


# -------------------------------
# Automated Follow-Up Scheduler
# -------------------------------

def scheduled_followup_job():
    conn = None
    try:
        conn = open_connection()
        sent = run_automated_followups(conn)
        if sent:
            logger.info("Sent %d automated Telegram follow-up(s).", sent)
    except Exception:
        logger.exception("Error in scheduled follow-up job")
    finally:
        if conn is not None:
            conn.close()


scheduler = BackgroundScheduler()
scheduler.add_job(scheduled_followup_job, "interval", minutes=15)
scheduler.start()


# -------------------------------
# Entrypoint for Render
# -------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    logger.info("Starting Telegram Lead Assistant webhook on port %s...", port)
    uvicorn.run(app, host="0.0.0.0", port=port)