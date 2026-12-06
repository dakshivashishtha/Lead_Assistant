"""Automated (24h/72h) and manual team Telegram follow-up service."""

import logging
import os
import sqlite3
import requests

from database import repository as repo

log = logging.getLogger("leadbot.followup")


def send_telegram_text(chat_id: int | str, text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not configured.")
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": int(chat_id), "text": text[:4096]},
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("description", "Telegram API error"))


def send_manual_followup(conn: sqlite3.Connection, lead_id: int, text: str, sender_name: str = "Team") -> None:
    """Send a manual Telegram message from the CRM and log it to messages + activities."""
    conv = repo.get_telegram_conversation_for_lead(conn, lead_id)
    if conv is None:
        raise ValueError("This lead does not have an active Telegram conversation.")

    chat_id = conv["session_identifier"].removeprefix("telegram-")
    send_telegram_text(chat_id, text)

    repo.add_message(
        conn,
        conversation_id=conv["id"],
        sender_role="agent",
        text=text,
        processing_status="processed",
    )
    repo.record_manual_telegram_followup(conn, lead_id)
    repo.log_activity(
        conn,
        lead_id=lead_id,
        activity_type="manual_followup",
        description=f"Manual Telegram follow-up sent by {sender_name}: {text[:120]}",
    )


def run_automated_followups(conn: sqlite3.Connection) -> int:
    """Process all due 24h and 72h automated Telegram follow-ups. Returns count sent."""
    due_leads = repo.get_due_telegram_followups(conn)
    sent_count = 0

    for item in due_leads:
        lead_id = item["lead_id"]
        stage = item["auto_followup_stage"]
        name = item["customer_name"] or "there"
        service = item["service_intent"] or "your project"
        chat_id = item["session_identifier"].removeprefix("telegram-")

        if stage == 0:
            msg = (
                f"Hi {name}! Just checking back in regarding {service}. "
                "Let me know if you have any questions or would like to discuss the next steps."
            )
            next_stage = 1
            label = "24-hour automated follow-up"
        else:
            msg = (
                f"Hi {name}, doing one quick final check-in about {service}. "
                "Reply anytime if you'd like to pick things back up—otherwise I'll leave your inquiry paused for now!"
            )
            next_stage = 2
            label = "72-hour final automated follow-up"

        try:
            send_telegram_text(chat_id, msg)
            repo.add_message(
                conn,
                conversation_id=item["conversation_id"],
                sender_role="assistant",
                text=msg,
                processing_status="processed",
            )
            repo.mark_auto_followup_sent(conn, lead_id, next_stage)
            repo.log_activity(conn, lead_id, "auto_followup", f"Sent {label}.")
            sent_count += 1
        except Exception:
            log.exception("Failed sending %s to lead #%s", label, lead_id)

    return sent_count