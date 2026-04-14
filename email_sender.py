"""
email_sender.py — Sends the HTML digest via Gmail SMTP with App Password auth.
"""

import logging
import smtplib
import os
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime, timezone

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465


def _load_credentials() -> tuple[str, str]:
    """Loads Gmail address and app password from credentials.env."""
    env_path = os.path.join(os.path.dirname(__file__), "credentials.env")
    load_dotenv(env_path)
    address = os.getenv("GMAIL_ADDRESS", "").strip()
    password = os.getenv("GMAIL_APP_PASSWORD", "").strip()
    if not address or not password:
        raise ValueError(
            "Missing GMAIL_ADDRESS or GMAIL_APP_PASSWORD in credentials.env. "
            "See credentials.env for setup instructions."
        )
    if password == "your_app_password_here":
        raise ValueError(
            "Please replace 'your_app_password_here' in credentials.env with "
            "your actual Gmail App Password."
        )
    return address, password


def send_email(html_body: str, recipient: str, subject: str | None = None) -> bool:
    """
    Sends the HTML digest to recipient via Gmail SMTP SSL.
    Returns True on success, False on failure.
    """
    if subject is None:
        now = datetime.now(timezone.utc)
        subject = f"📈 Market Digest — {now.strftime('%A %b %d, %Y')}"

    try:
        sender, password = _load_credentials()
    except ValueError as e:
        logger.error(f"Credential error: {e}")
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"Market Digest <{sender}>"
    msg["To"] = recipient

    # Attach plain-text fallback first, then HTML
    plain = "Your email client does not support HTML. Please view this in an HTML-capable client."
    msg.attach(MIMEText(plain, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    try:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as server:
            server.login(sender, password)
            server.sendmail(sender, recipient, msg.as_string())
        logger.info(f"Email sent successfully to {recipient}")
        return True
    except smtplib.SMTPAuthenticationError:
        logger.error(
            "Gmail authentication failed. Ensure you are using an App Password "
            "(not your regular Gmail password) and that 2-Step Verification is enabled."
        )
        return False
    except smtplib.SMTPException as e:
        logger.error(f"SMTP error while sending email: {e}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error sending email: {e}")
        return False
