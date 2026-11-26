"""Notification service: who is told about which incident, when, and how.

Settings (``notifications`` in configs/local.yaml, edited on the app's Notifications page)::

    notifications:
      enabled: true
      app_url: http://localhost:8501
      escalation:
        levels: [HIGH, CRITICAL]     # which incidents escalate when nobody reviews them
        tier2_after_min: 5
        tier3_after_min: 15
      daily_summary: {enabled: true, time: "18:00"}
      email: {host: smtp.office365.com, port: 587, security: starttls, username: ..., sender: ...}
      recipients:
        - name: Dr. A. Rao
          role: Lab supervisor
          tier: 1                     # 1 = immediately; 2/3 = only if unreviewed after the escalation delay
          min_level: MEDIUM
          cameras: []                 # empty = all cameras
          email: ...
          telegram_chat_id: ...
          webhook_url: ...            # Teams or Slack incoming webhook
          daily_summary: true
          enabled: true

Rules:
* Tier 1 recipients are told as soon as an incident at or above their level is confirmed (or later
  rises to that level).
* Tier 2 / 3 recipients are told only when an escalation-level incident is still not reviewed after
  ``tier2_after_min`` / ``tier3_after_min`` minutes. Reviewing it in the app stops escalation.
* Each (incident, recipient, channel, tier) is sent once; failures are retried up to 3 times.
* Incidents confirmed before the service started are never sent (no flood of history).
* Nothing is sent unless ``privacy.allow_network_alerts`` is true.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from labguard.storage.db import EventStore

log = logging.getLogger(__name__)
LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
MAX_ATTEMPTS = 3


def rank(level: str | None) -> int:
    return LEVELS.index(level) if level in LEVELS else -1


@dataclass
class Recipient:
    name: str
    role: str = ""
    tier: int = 1
    min_level: str = "HIGH"
    cameras: list[str] = field(default_factory=list)
    email: str = ""
    telegram_chat_id: str = ""
    webhook_url: str = ""
    daily_summary: bool = False
    system_alerts: bool = False   # camera offline, automatic restarts, low disk, hot GPU
    enabled: bool = True

    @property
    def key(self) -> str:
        return self.name.strip().lower()

    def addresses(self) -> dict[str, str]:
        return {ch: addr for ch, addr in (("email", self.email), ("telegram", self.telegram_chat_id),
                                           ("webhook", self.webhook_url)) if str(addr or "").strip()}

    def covers(self, camera_id: str | None) -> bool:
        return not self.cameras or (camera_id or "cam1") in self.cameras

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Recipient:
        known = cls.__dataclass_fields__
        r = cls(**{k: v for k, v in d.items() if k in known and v is not None})
        r.tier = int(r.tier or 1)
        r.cameras = [c for c in (r.cameras or []) if c]
        return r


def format_message(ev: dict[str, Any], tier: int, camera_names: dict[str, str], zone_names: dict[str, str],
                   app_url: str, minutes_unreviewed: float = 0) -> tuple[str, str]:
    cam = camera_names.get(ev.get("camera_id") or "cam1", ev.get("camera_id") or "camera")
    label = str(ev["label"]).capitalize()
    when = datetime.fromtimestamp(ev["confirm_ts"])
    zones = ", ".join(zone_names.get(z, z) for z in str(ev.get("zone_ids") or "").split(",") if z) or "-"
    prefix = "ESCALATION - " if tier > 1 else ""
    subject = f"[LabGuard] {prefix}{ev['peak_level']}: {label} - {cam}"
    status = ("still active" if ev["status"] == "ACTIVE"
              else f"resolved after {max(0.0, (ev.get('end_ts') or ev['confirm_ts']) - ev['start_ts']):.0f} s")
    lines = [
        f"{label} detected by camera {cam} at {when:%H:%M:%S} on {when:%a %d %b %Y}.",
        f"Risk {ev['peak_score']}/100 ({ev['peak_level']}). Person {ev['track_id'] if ev['track_id'] >= 0 else '-'}. "
        f"Zone: {zones}. Status: {status}.",
        "",
        str(ev.get("explanation") or ""),
    ]
    if tier > 1:
        lines += ["", f"Escalated to you (tier {tier}): not reviewed for {minutes_unreviewed:.0f} minutes."]
    lines += ["", f"Review it in LabGuard: {app_url.rstrip('/')}/incidents (incident {ev['id']})."]
    return subject, "\n".join(lines)


class NotificationService:
    def __init__(self, store: EventStore, channels: dict[str, Any], settings: dict[str, Any],
                 allow_network: bool, camera_names: dict[str, str] | None = None,
                 zone_names: dict[str, str] | None = None, since_ts: float | None = None) -> None:
        self.store = store
        self.channels = channels
        self.allow_network = allow_network
        self.camera_names = camera_names or {}
        self.zone_names = zone_names or {}
        self.since_ts = since_ts if since_ts is not None else time.time()
        self.update_settings(settings)

    def update_settings(self, settings: dict[str, Any]) -> None:
        self.enabled = bool(settings.get("enabled", False))
        self.app_url = str(settings.get("app_url") or "http://localhost:8501")
        esc = settings.get("escalation") or {}
        self.escalate_levels = set(esc.get("levels") or ["HIGH", "CRITICAL"])
        self.after_min = {2: float(esc.get("tier2_after_min", 5)), 3: float(esc.get("tier3_after_min", 15))}
        ds = settings.get("daily_summary") or {}
        self.summary_enabled = bool(ds.get("enabled", False))
        self.summary_time = str(ds.get("time") or "18:00")
        self.recipients = [Recipient.from_dict(r) for r in settings.get("recipients") or []
                           if (r or {}).get("name")]

    # ------------------------------------------------------------------ core
    def _deliver(self, event_id: int, r: Recipient, tier: int, subject: str, body: str) -> int:
        sent = 0
        for ch_name, address in r.addresses().items():
            ch = self.channels.get(ch_name)
            if ch is None or not getattr(ch, "configured", True):
                continue
            if self.store.attempts(event_id, r.key, ch_name, tier) >= MAX_ATTEMPTS:
                continue
            row = self.store._conn().execute(
                "SELECT ok FROM notifications WHERE event_id=? AND recipient=? AND channel=? AND tier=?",
                (event_id, r.key, ch_name, tier)).fetchone()
            if row is not None and row["ok"]:
                continue
            try:
                ch.send(address, subject, body)
                self.store.log_notification(event_id, r.key, ch_name, tier, True, subject, address)
                sent += 1
                log.info("Notified %s (%s, tier %d) about event %s", r.name, ch_name, tier, event_id)
            except Exception as exc:  # a failing channel must not stop the others
                self.store.log_notification(event_id, r.key, ch_name, tier, False, subject, f"{address}: {exc}")
                log.warning("Notification to %s via %s failed: %s", r.name, ch_name, exc)
        return sent

    def step(self, now: float | None = None) -> int:
        """Send everything that is due. Returns the number of messages sent."""
        now = now if now is not None else time.time()
        if not self.enabled or not self.allow_network or not self.recipients:
            return 0
        sent = 0
        for ev in self.store.events(since=self.since_ts):
            for r in self.recipients:
                if not r.enabled or not r.covers(ev.get("camera_id")) or rank(ev["peak_level"]) < rank(r.min_level):
                    continue
                if r.tier <= 1:
                    tier, due, unreviewed = 1, True, 0.0
                else:
                    tier = min(r.tier, 3)
                    unreviewed = (now - ev["confirm_ts"]) / 60
                    due = (ev["peak_level"] in self.escalate_levels and not ev.get("reviewed_ts")
                           and unreviewed >= self.after_min.get(tier, 15))
                if not due:
                    continue
                subject, body = format_message(ev, tier, self.camera_names, self.zone_names, self.app_url, unreviewed)
                sent += self._deliver(ev["id"], r, tier, subject, body)
        sent += self._daily_summary(now)
        sent += self._system_events()
        return sent

    def _system_events(self) -> int:
        """Warnings from the watchdog go to recipients who opted in to system alerts."""
        sent = 0
        targets = [r for r in self.recipients if r.enabled and r.system_alerts]
        for ev in reversed(self.store.system_events(since=self.since_ts, unnotified=True)):
            if ev["severity"] in ("warning", "critical"):
                subject = f"[LabGuard] System {ev['severity'].upper()}: {ev['kind'].replace('_', ' ')}"
                body = (f"{ev['message']}\n\nTime: {datetime.fromtimestamp(ev['ts']):%H:%M:%S %a %d %b %Y}"
                        f"\nSystem status: {self.app_url.rstrip('/')}/cameras")
                for r in targets:
                    sent += self._deliver(-(10**9 + ev["id"]), r, 1, subject, body)
            self.store.mark_system_event_notified(ev["id"])
        return sent

    def _daily_summary(self, now: float) -> int:
        if not self.summary_enabled:
            return 0
        dt = datetime.fromtimestamp(now)
        hh, mm = (int(x) for x in self.summary_time.split(":"))
        if (dt.hour, dt.minute) < (hh, mm):
            return 0
        day_id = -int(dt.strftime("%Y%m%d"))  # one summary per day, stored under a negative pseudo-event id
        start = datetime.combine(dt.date(), datetime.min.time()).timestamp()
        events = self.store.events(since=start)
        by_type: dict[str, int] = {}
        for e in events:
            by_type[str(e["label"]).capitalize()] = by_type.get(str(e["label"]).capitalize(), 0) + 1
        crit = sum(1 for e in events if e["peak_level"] == "CRITICAL")
        unreviewed = sum(1 for e in events if not e.get("reviewed_ts") and e["peak_level"] in ("HIGH", "CRITICAL"))
        subject = f"[LabGuard] Daily safety summary - {dt:%a %d %b %Y}"
        body = "\n".join([f"Incidents today: {len(events)} ({crit} critical, {unreviewed} high/critical not reviewed).",
                          ""] + [f"- {k}: {v}" for k, v in sorted(by_type.items(), key=lambda kv: -kv[1])]
                         + ["", f"Details: {self.app_url.rstrip('/')}/analytics"])
        sent = 0
        for r in self.recipients:
            if r.enabled and r.daily_summary:
                sent += self._deliver(day_id, r, 0, subject, body)
        return sent

    def send_test(self, r: Recipient) -> dict[str, str]:
        """Send a test message to one recipient on every configured channel; returns channel -> result."""
        out = {}
        for ch_name, address in r.addresses().items():
            ch = self.channels.get(ch_name)
            if ch is None or not getattr(ch, "configured", True):
                out[ch_name] = "channel not configured"
                continue
            try:
                ch.send(address, "[LabGuard] Test notification",
                        f"This is a test from LabGuard AI for {r.name} ({r.role or 'no role'}). "
                        "If you received it, notifications to this address work.")
                out[ch_name] = "sent"
            except Exception as exc:
                out[ch_name] = f"failed: {exc}"
        return out
