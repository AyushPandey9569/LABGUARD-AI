"""Delivery channels: email (SMTP), Telegram, and Teams/Slack-style incoming webhooks.

Secrets (SMTP password, Telegram bot token) are read from environment variables or the git-ignored
.env file in the project root, never from the YAML settings.
"""

from __future__ import annotations

import json
import os
import smtplib
import ssl
import urllib.parse
import urllib.request
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Protocol

from labguard.config import PROJECT_ROOT

ENV_FILE = PROJECT_ROOT / ".env"


def secret(name: str) -> str:
    """Value of ``name`` from the environment or the project's .env file ("" if unset)."""
    if os.environ.get(name):
        return os.environ[name]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def set_secret(name: str, value: str, env_file: Path = ENV_FILE) -> None:
    """Write or replace one KEY=value line in .env (used by the app's Notifications page)."""
    lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []
    lines = [ln for ln in lines if not ln.strip().startswith(f"{name}=")]
    if value:
        lines.append(f"{name}={value}")
    env_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


class Channel(Protocol):
    name: str

    def send(self, address: str, subject: str, body: str) -> None: ...


class EmailChannel:
    name = "email"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.host = str(cfg.get("host", ""))
        self.port = int(cfg.get("port", 587))
        self.security = str(cfg.get("security", "starttls"))  # starttls | ssl | none
        self.username = str(cfg.get("username", ""))
        self.sender = str(cfg.get("sender", "") or self.username)
        self.password = secret("LABGUARD_SMTP_PASSWORD")

    @property
    def configured(self) -> bool:
        return bool(self.host and self.sender)

    def send(self, address: str, subject: str, body: str) -> None:
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = self.sender, address, subject
        msg.set_content(body)
        ctx = ssl.create_default_context()
        if self.security == "ssl":
            with smtplib.SMTP_SSL(self.host, self.port, context=ctx, timeout=20) as s:
                if self.username:
                    s.login(self.username, self.password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(self.host, self.port, timeout=20) as s:
                if self.security == "starttls":
                    s.starttls(context=ctx)
                if self.username:
                    s.login(self.username, self.password)
                s.send_message(msg)


class TelegramChannel:
    name = "telegram"

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.token = secret("LABGUARD_TELEGRAM_TOKEN")

    @property
    def configured(self) -> bool:
        return bool(self.token)

    def send(self, address: str, subject: str, body: str) -> None:
        data = urllib.parse.urlencode({"chat_id": address, "text": f"{subject}\n\n{body}"}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{self.token}/sendMessage", data=data)
        with urllib.request.urlopen(req, timeout=15) as r:
            if json.loads(r.read()).get("ok") is not True:
                raise RuntimeError("Telegram API rejected the message")


class WebhookChannel:
    """Microsoft Teams / Slack / generic incoming webhook: POST {"text": ...} as JSON."""

    name = "webhook"
    configured = True

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        pass

    def send(self, address: str, subject: str, body: str) -> None:
        payload = json.dumps({"text": f"**{subject}**\n\n{body}", "title": subject}).encode()
        req = urllib.request.Request(address, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            if r.status >= 300:
                raise RuntimeError(f"webhook returned HTTP {r.status}")


def build_channels(notify_cfg: dict[str, Any]) -> dict[str, Any]:
    return {"email": EmailChannel(notify_cfg.get("email", {}) or {}), "telegram": TelegramChannel(),
            "webhook": WebhookChannel()}
