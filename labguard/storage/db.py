"""SQLite event store.

Uses the standard-library sqlite3 module (no ORM) with WAL mode, so the
monitor can write while the Streamlit dashboard reads. All timestamps are
Unix epoch seconds.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ts        REAL NOT NULL,
    end_ts          REAL,
    source          TEXT,
    config_hash     TEXT,
    frame_by_frame  INTEGER DEFAULT 0,
    frames          INTEGER DEFAULT 0,
    person_seconds  REAL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL REFERENCES sessions(id),
    engine_event_id INTEGER NOT NULL,
    rule_id         TEXT NOT NULL,
    label           TEXT,
    track_id        INTEGER,
    zone_ids        TEXT,
    start_ts        REAL NOT NULL,
    confirm_ts      REAL NOT NULL,
    end_ts          REAL,
    end_reason      TEXT,
    status          TEXT NOT NULL,
    score           INTEGER,
    level           TEXT,
    peak_score      INTEGER,
    peak_level      TEXT,
    mean_conf       REAL,
    reopen_count    INTEGER DEFAULT 0,
    detail          TEXT,
    explanation     TEXT,
    foot_x          REAL,
    foot_y          REAL,
    UNIQUE(session_id, engine_event_id)
);
CREATE INDEX IF NOT EXISTS idx_events_confirm ON events(confirm_ts);
CREATE TABLE IF NOT EXISTS event_samples (
    event_id   INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    ts         REAL NOT NULL,
    confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_event ON event_samples(event_id);
CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    display_name  TEXT,
    role          TEXT NOT NULL,            -- viewer | operator | admin
    password_hash TEXT NOT NULL,
    created_ts    REAL NOT NULL,
    last_login_ts REAL,
    active        INTEGER DEFAULT 1
);
CREATE TABLE IF NOT EXISTS audit_log (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL NOT NULL,
    username TEXT,
    action   TEXT NOT NULL,
    detail   TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts);
CREATE TABLE IF NOT EXISTS system_events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,
    camera_id TEXT,
    kind      TEXT NOT NULL,               -- camera_offline | camera_restarted | low_fps | disk_low | gpu_hot | recovered
    severity  TEXT NOT NULL,               -- info | warning | critical
    message   TEXT NOT NULL,
    notified  INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_sysev_ts ON system_events(ts);
CREATE TABLE IF NOT EXISTS notifications (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id   INTEGER NOT NULL,          -- -1 for daily summaries
    recipient  TEXT NOT NULL,
    channel    TEXT NOT NULL,
    tier       INTEGER NOT NULL,          -- 1 = immediate, 2/3 = escalation, 0 = daily summary
    ts         REAL NOT NULL,
    ok         INTEGER NOT NULL,
    subject    TEXT,
    detail     TEXT,
    UNIQUE(event_id, recipient, channel, tier)
);
CREATE INDEX IF NOT EXISTS idx_notifications_ts ON notifications(ts);
CREATE TABLE IF NOT EXISTS evidence (
    event_id      INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
    snapshot_path TEXT,
    clip_path     TEXT,
    blurred       INTEGER DEFAULT 1,
    created_ts    REAL
);
"""

EVENT_FIELDS = (
    "rule_id", "label", "track_id", "zone_ids", "start_ts", "confirm_ts", "end_ts", "end_reason", "status",
    "score", "level", "peak_score", "peak_level", "mean_conf", "reopen_count", "detail", "explanation",
    "foot_x", "foot_y", "camera_id",
)


class EventStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._conn() as c:
            c.executescript(SCHEMA)
            # Migrations for databases created by earlier versions.
            have = {r["name"] for r in c.execute("PRAGMA table_info(events)")}
            for col, typ in (("reviewed_ts", "REAL"), ("review_note", "TEXT"), ("camera_id", "TEXT"),
                             ("verdict", "TEXT"), ("reviewed_by", "TEXT")):
                if col not in have:
                    c.execute(f"ALTER TABLE events ADD COLUMN {col} {typ}")
            if "camera_id" not in {r["name"] for r in c.execute("PRAGMA table_info(sessions)")}:
                c.execute("ALTER TABLE sessions ADD COLUMN camera_id TEXT")

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ------------------------------------------------------------------ sessions
    def start_session(self, source: str, config_hash: str, frame_by_frame: bool = False,
                      start_ts: float | None = None, camera_id: str | None = None) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO sessions(start_ts, source, config_hash, frame_by_frame, camera_id) VALUES (?,?,?,?,?)",
                (start_ts if start_ts is not None else time.time(), source, config_hash, int(frame_by_frame),
                 camera_id),
            )
            return int(cur.lastrowid)

    def update_session(self, session_id: int, frames: int, person_seconds: float, ended: bool = False,
                       end_ts: float | None = None) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE sessions SET frames=?, person_seconds=?, end_ts=CASE WHEN ? THEN ? ELSE end_ts END "
                "WHERE id=?",
                (frames, person_seconds, int(ended), end_ts if end_ts is not None else time.time(), session_id),
            )

    # ------------------------------------------------------------------ events
    def upsert_event(self, session_id: int, engine_event_id: int, fields: dict[str, Any]) -> int:
        # UPDATE first, INSERT only if the row is new: SQLite checks NOT NULL constraints on the
        # INSERT half of an upsert, which would reject partial updates.
        cols = [f for f in EVENT_FIELDS if f in fields]
        values = [fields[f] for f in cols]
        with self._conn() as c:
            cur = c.execute(
                f"UPDATE events SET {', '.join(f'{f}=?' for f in cols)} WHERE session_id=? AND engine_event_id=?",
                (*values, session_id, engine_event_id),
            )
            if cur.rowcount == 0:
                c.execute(
                    f"INSERT INTO events(session_id, engine_event_id, {', '.join(cols)}) "
                    f"VALUES (?, ?, {', '.join('?' * len(cols))})",
                    (session_id, engine_event_id, *values),
                )
            row = c.execute(
                "SELECT id FROM events WHERE session_id=? AND engine_event_id=?", (session_id, engine_event_id)
            ).fetchone()
        return int(row["id"])

    def replace_samples(self, event_id: int, samples: Iterable[tuple[float, float]]) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM event_samples WHERE event_id=?", (event_id,))
            c.executemany(
                "INSERT INTO event_samples(event_id, ts, confidence) VALUES (?,?,?)",
                [(event_id, ts, conf) for ts, conf in samples],
            )

    def set_evidence(self, event_id: int, snapshot_path: str | None = None, clip_path: str | None = None,
                     blurred: bool = True) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO evidence(event_id, snapshot_path, clip_path, blurred, created_ts) VALUES (?,?,?,?,?) "
                "ON CONFLICT(event_id) DO UPDATE SET "
                "snapshot_path=COALESCE(excluded.snapshot_path, snapshot_path), "
                "clip_path=COALESCE(excluded.clip_path, clip_path), blurred=excluded.blurred",
                (event_id, snapshot_path, clip_path, int(blurred), time.time()),
            )

    def set_review(self, event_id: int, note: str = "", reviewed: bool = True, verdict: str | None = "confirmed",
                   reviewer: str | None = None) -> None:
        """Mark an incident as reviewed (or undo it).

        ``verdict`` is the reviewer's judgement: "confirmed" (a real violation) or "false_alarm".
        False alarms are the feedback used to measure and improve detection accuracy.
        """
        if verdict not in (None, "confirmed", "false_alarm"):
            raise ValueError(f"unknown verdict {verdict!r}")
        with self._conn() as c:
            c.execute("UPDATE events SET reviewed_ts=?, review_note=?, verdict=?, reviewed_by=? WHERE id=?",
                      (time.time() if reviewed else None, (note or None) if reviewed else None,
                       verdict if reviewed else None, reviewer if reviewed else None, event_id))

    # ------------------------------------------------------------------ notifications
    def was_notified(self, event_id: int, recipient: str, tier: int) -> bool:
        row = self._conn().execute(
            "SELECT 1 FROM notifications WHERE event_id=? AND recipient=? AND tier=? AND ok=1 LIMIT 1",
            (event_id, recipient, tier)).fetchone()
        return row is not None

    def attempts(self, event_id: int, recipient: str, channel: str, tier: int) -> int:
        row = self._conn().execute(
            "SELECT COUNT(*) AS n FROM notifications WHERE event_id=? AND recipient=? AND channel=? AND tier=?",
            (event_id, recipient, channel, tier)).fetchone()
        return int(row["n"])

    def log_notification(self, event_id: int, recipient: str, channel: str, tier: int, ok: bool,
                         subject: str, detail: str = "") -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO notifications(event_id, recipient, channel, tier, ts, ok, subject, detail) "
                "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(event_id, recipient, channel, tier) DO UPDATE SET "
                "ts=excluded.ts, ok=excluded.ok, detail=excluded.detail",
                (event_id, recipient, channel, tier, time.time(), int(ok), subject, detail))

    def notifications(self, limit: int = 200) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn().execute(
            "SELECT * FROM notifications ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()]

    # ------------------------------------------------------------------ users and audit
    def add_user(self, username: str, display_name: str, role: str, password_hash: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO users(username, display_name, role, password_hash, created_ts) VALUES (?,?,?,?,?)",
                      (username, display_name, role, password_hash, time.time()))

    def get_user(self, username: str) -> dict[str, Any] | None:
        row = self._conn().execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        return dict(row) if row else None

    def users(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn().execute("SELECT * FROM users ORDER BY username").fetchall()]

    def update_user(self, username: str, **fields: Any) -> None:
        allowed = {"display_name", "role", "password_hash", "last_login_ts", "active"}
        cols = [k for k in fields if k in allowed]
        if not cols:
            return
        with self._conn() as c:
            c.execute(f"UPDATE users SET {', '.join(f'{k}=?' for k in cols)} WHERE username=?",
                      (*[fields[k] for k in cols], username))

    def audit(self, username: str | None, action: str, detail: str = "") -> None:
        with self._conn() as c:
            c.execute("INSERT INTO audit_log(ts, username, action, detail) VALUES (?,?,?,?)",
                      (time.time(), username, action, detail))

    def audit_log(self, limit: int = 500) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn().execute(
            "SELECT * FROM audit_log ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()]

    # ------------------------------------------------------------------ system health events
    def add_system_event(self, kind: str, severity: str, message: str, camera_id: str | None = None) -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO system_events(ts, camera_id, kind, severity, message) VALUES (?,?,?,?,?)",
                            (time.time(), camera_id, kind, severity, message))
            return int(cur.lastrowid)

    def system_events(self, since: float | None = None, unnotified: bool = False, limit: int = 300
                      ) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM system_events WHERE 1=1", []
        if since is not None:
            sql += " AND ts >= ?"
            args.append(since)
        if unnotified:
            sql += " AND notified = 0"
        return [dict(r) for r in self._conn().execute(sql + " ORDER BY ts DESC LIMIT ?", (*args, limit)).fetchall()]

    def mark_system_event_notified(self, event_id: int) -> None:
        with self._conn() as c:
            c.execute("UPDATE system_events SET notified=1 WHERE id=?", (event_id,))

    def close_dangling(self) -> int:
        """Mark events left ACTIVE by a crashed run as resolved."""
        with self._conn() as c:
            cur = c.execute(
                "UPDATE events SET status='RESOLVED', end_reason='monitor_stopped', "
                "end_ts=COALESCE(end_ts, confirm_ts) WHERE status='ACTIVE'"
            )
            return cur.rowcount

    # ------------------------------------------------------------------ queries
    def events(
        self,
        since: float | None = None,
        until: float | None = None,
        rule_ids: list[str] | None = None,
        levels: list[str] | None = None,
        status: str | None = None,
        zone_id: str | None = None,
        limit: int = 5000,
        reviewed: bool | None = None,
        camera_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = ("SELECT e.*, v.snapshot_path, v.clip_path FROM events e "
               "LEFT JOIN evidence v ON v.event_id = e.id WHERE 1=1")
        args: list[Any] = []
        if since is not None:
            sql += " AND e.confirm_ts >= ?"
            args.append(since)
        if until is not None:
            sql += " AND e.confirm_ts < ?"
            args.append(until)
        if rule_ids:
            sql += f" AND e.rule_id IN ({','.join('?' * len(rule_ids))})"
            args += rule_ids
        if levels:
            sql += f" AND e.peak_level IN ({','.join('?' * len(levels))})"
            args += levels
        if status:
            sql += " AND e.status = ?"
            args.append(status)
        if zone_id:
            sql += " AND (',' || e.zone_ids || ',') LIKE ?"
            args.append(f"%,{zone_id},%")
        if reviewed is not None:
            sql += " AND e.reviewed_ts IS NOT NULL" if reviewed else " AND e.reviewed_ts IS NULL"
        if camera_id:
            sql += " AND e.camera_id = ?"
            args.append(camera_id)
        sql += " ORDER BY e.confirm_ts DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self._conn().execute(sql, args).fetchall()]

    def samples(self, event_id: int) -> list[tuple[float, float]]:
        rows = self._conn().execute(
            "SELECT ts, confidence FROM event_samples WHERE event_id=? ORDER BY ts", (event_id,)
        ).fetchall()
        return [(r["ts"], r["confidence"]) for r in rows]

    def sessions(self, since: float | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM sessions", []
        if since is not None:
            sql += " WHERE COALESCE(end_ts, ?) >= ?"
            args = [time.time(), since]
        return [dict(r) for r in self._conn().execute(sql + " ORDER BY start_ts DESC", args).fetchall()]

    def latest_event_id(self) -> int:
        row = self._conn().execute("SELECT MAX(id) AS m FROM events").fetchone()
        return int(row["m"] or 0)

    # ------------------------------------------------------------------ retention
    def purge_older_than(self, days: float) -> list[str]:
        """Delete events (and their samples/evidence rows) older than ``days``.

        Returns the evidence file paths so the caller can delete the files.
        """
        cutoff = time.time() - days * 86400
        with self._conn() as c:
            rows = c.execute(
                "SELECT v.snapshot_path, v.clip_path FROM evidence v JOIN events e ON e.id = v.event_id "
                "WHERE e.confirm_ts < ? AND e.status = 'RESOLVED'",
                (cutoff,),
            ).fetchall()
            c.execute("DELETE FROM events WHERE confirm_ts < ? AND status = 'RESOLVED'", (cutoff,))
            c.execute("DELETE FROM sessions WHERE end_ts IS NOT NULL AND end_ts < ? AND id NOT IN "
                      "(SELECT DISTINCT session_id FROM events)", (cutoff,))
        return [p for r in rows for p in (r["snapshot_path"], r["clip_path"]) if p]
