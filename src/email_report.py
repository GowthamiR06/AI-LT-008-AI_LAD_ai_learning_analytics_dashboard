"""Email reports (bonus).  Safe by default: writes an .eml file instead of sending.

To actually send, set env vars SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD
(and optionally EMAIL_FROM) and pass send=True.
"""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from pathlib import Path


def build_message(to: str, subject: str, text_body: str, html_body: str | None = None,
                  attachments: list[Path] | None = None) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"], msg["To"] = subject, to
    msg["From"] = os.getenv("EMAIL_FROM", os.getenv("SMTP_USER", "analytics@example.com"))
    msg.set_content(text_body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")
    for p in attachments or []:
        p = Path(p)
        kind = "image" if p.suffix == ".png" else "text"
        sub = "png" if p.suffix == ".png" else "csv" if p.suffix == ".csv" else "plain"
        msg.add_attachment(p.read_bytes(), maintype=kind, subtype=sub, filename=p.name)
    return msg


def deliver(msg: EmailMessage, out_dir: Path, send: bool = False) -> str:
    if not send:
        path = Path(out_dir) / "report_email.eml"
        path.write_bytes(bytes(msg))
        return f"Dry run: email saved to {path} (use --send with SMTP_* env vars to send)"
    host, port = os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587"))
    with smtplib.SMTP(host, port) as s:
        s.starttls()
        s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
        s.send_message(msg)
    return f"Email sent to {msg['To']}"
