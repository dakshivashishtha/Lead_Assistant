import os
import logging
import requests
import uvicorn
from fastapi import FastAPI, Request
from apscheduler.schedulers.background import BackgroundScheduler

from core.config import get_settings
from database.connection import open_connection
from database import repository as repo
from services import lead_service, conversation_service
from services.followup_service import run_automated_followups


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

        # Find existing Telegram conversation
        conversation = repo.get_conversation_by_session_identifier(
            conn,
            session_identifier,
        )

        # Create conversation for a new customer
        if conversation is None:
            conversation_id = lead_service.start_conversation(
                conn,
                channel="telegram",
                session_identifier=session_identifier,
                default_country_code=settings.default_country_code,
            )
        else:
            conversation_id = conversation["id"]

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

        # Run existing AI pipeline
        result = conversation_service.process_turn(
            conn,
            conversation_id,
            settings,
        )

        # Send generated AI reply
        if result.reply:
            send_message(chat_id, result.reply.text)
        else:
            logger.error(
                "AI processing failed: %s",
                result.error,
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