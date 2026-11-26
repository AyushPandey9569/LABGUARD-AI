"""Alert channels: local sound and an optional Telegram message.

Network alerts are OFF unless both `privacy.allow_network_alerts` and
`alerts.telegram.enabled` are true, and they carry text only - never images.
Dashboard toasts are handled by the dashboard itself (it polls the database).
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import urllib.parse
import urllib.request
from typing import Any

from labguard.scoring.risk import LEVELS

log = logging.getLogger(__name__)


def _at_least(level: str, minimum: str) -> bool:
    return LEVELS.index(level) >= LEVELS.index(minimum) if level in LEVELS and minimum in LEVELS else False


class Notifier:
    def __init__(self, alerts_cfg: dict[str, Any], allow_network: bool) -> None:
        self.sound = bool(alerts_cfg.get("sound", True))
        self.sound_min = str(alerts_cfg.get("min_level_for_sound", "HIGH"))
        tg = alerts_cfg.get("telegram", {}) or {}
        self.telegram = bool(tg.get("enabled", False)) and allow_network
        self.tg_min = str(tg.get("min_level", "CRITICAL"))
        self.tg_token = str(tg.get("bot_token", ""))
        self.tg_chat = str(tg.get("chat_id", ""))
        if tg.get("enabled") and not allow_network:
            log.warning("Telegram alerts configured but privacy.allow_network_alerts is false - not sending")
        if self.telegram and not (self.tg_token and self.tg_chat):
            log.warning("Telegram alerts enabled but bot_token/chat_id missing - disabled")
            self.telegram = False

    def notify(self, level: str, title: str, text: str) -> None:
        if self.sound and _at_least(level, self.sound_min):
            threading.Thread(target=self._beep, args=(level,), daemon=True).start()
        if self.telegram and _at_least(level, self.tg_min):
            threading.Thread(target=self._send_telegram, args=(f"[{level}] {title}\n{text}",), daemon=True).start()

    @staticmethod
    def _beep(level: str) -> None:
        try:
            if sys.platform == "win32":
                import winsound

                repeats = 3 if level == "CRITICAL" else 1
                for _ in range(repeats):
                    winsound.Beep(1400 if level == "CRITICAL" else 1000, 250)
            else:
                print("\a", end="", flush=True)
        except RuntimeError:
            pass

    def _send_telegram(self, message: str) -> None:
        url = f"https://api.telegram.org/bot{self.tg_token}/sendMessage"
        body = urllib.parse.urlencode({"chat_id": self.tg_chat, "text": message}).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=10) as resp:
                if json.loads(resp.read()).get("ok") is not True:
                    log.warning("Telegram API did not accept the alert")
        except Exception as exc:  # network errors must never affect monitoring
            log.warning("Telegram alert failed: %s", exc)
