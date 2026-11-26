"""Incident manager: turns pipeline output into stored, evidenced, alerted incidents.

Per frame it:
  * feeds the (anonymised, annotated) frame to the evidence ring buffer
  * on CONFIRMED: writes the event, saves a snapshot, starts a clip, raises an alert
  * on REOPENED / RESOLVED: updates the event (no duplicate alert)
  * once a second: refreshes active events' risk/duration and the session stats
  * publishes the live frame + status for the dashboard and applies its control changes
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from labguard.alerts.notifier import Notifier
from labguard.config import AppConfig
from labguard.evidence.explain import explain
from labguard.evidence.recorder import EvidenceRecorder
from labguard.pipeline import FrameResult, LabGuardPipeline
from labguard.reasoning.temporal import EngineEvent, EngineEventKind, ViolationEvent
from labguard.storage.db import EventStore
from labguard.storage.live_state import LiveState
from labguard.types import SCENE_TRACK_ID
from labguard.zones import ZoneManager

log = logging.getLogger(__name__)
MAX_SAMPLES = 300


def config_hash(cfg: AppConfig) -> str:
    h = hashlib.sha1()
    for key in ("rules_file", "zones_file"):
        p = cfg.path(key)
        if p and p.exists():
            h.update(p.read_bytes())
    h.update(repr(sorted(cfg.raw.items(), key=lambda kv: kv[0])).encode())
    return h.hexdigest()[:12]


def _downsample(samples: list[tuple[float, float]], n: int) -> list[tuple[float, float]]:
    if len(samples) <= n:
        return samples
    step = len(samples) / n
    return [samples[int(i * step)] for i in range(n)]


class IncidentManager:
    def __init__(
        self,
        cfg: AppConfig,
        pipeline: LabGuardPipeline,
        source_desc: str,
        ts_offset: float = 0.0,
        frame_by_frame: bool = False,
        store: EventStore | None = None,
        recorder: EvidenceRecorder | None = None,
        notifier: Notifier | None = None,
        live: LiveState | None = None,
        close_dangling: bool = True,
    ) -> None:
        self.cfg = cfg
        self.pipeline = pipeline
        self.ts_offset = ts_offset  # file sources use file time; add the wall-clock start
        self.store = store or EventStore(cfg.path("storage.db_path") or Path("data/labguard.db"))
        self.recorder = recorder or EvidenceRecorder(
            cfg.path("evidence.dir") or Path("data/evidence"),
            pre_s=float(cfg.get("evidence.clip_pre_s", 5)),
            post_s=float(cfg.get("evidence.clip_post_s", 5)),
            fps=float(cfg.get("evidence.fps", 10)),
        )
        self.notifier = notifier or Notifier(cfg.get("alerts", {}) or {},
                                             bool(cfg.get("privacy.allow_network_alerts", False)))
        self.live = live or LiveState(cfg.path("live_dir") or Path("data/live"))
        self.labels = {r.rule_id: r.label for r in pipeline.rules}

        self._apply_retention()
        # Events left open by a crashed run. Off for tools running beside a live monitor (demo data),
        # which would otherwise close the monitor's genuinely active incidents.
        dangling = self.store.close_dangling() if close_dangling else 0
        if dangling:
            log.info("Closed %d events left open by a previous run", dangling)
        # File/simulated sources carry their own clock (ts_offset); live sessions use the wall clock.
        self.camera_id = str(cfg.get("camera.id") or "cam1")
        self.camera_name = str(cfg.get("camera.name") or self.camera_id)
        self.session_id = self.store.start_session(source_desc, config_hash(cfg), frame_by_frame,
                                                   start_ts=ts_offset or None, camera_id=self.camera_id)
        self.db_ids: dict[int, int] = {}
        self.frames = 0
        self.person_seconds = 0.0
        self._prev_ts: float | None = None
        self._last_sync = 0.0
        self._last_purge = time.time()
        self._zones_mtime: float | None = None
        self.stream_url: str | None = None
        self.started_wall = time.time()
        self.session_incidents = 0
        self.recent: deque[dict[str, Any]] = deque(maxlen=60)  # live event stream for the Activity page

    # ------------------------------------------------------------------ helpers
    def _apply_retention(self) -> None:
        days = float(self.cfg.get("privacy.retention_days", 30))
        removed = 0
        for p in self.store.purge_older_than(days):
            try:
                Path(p).unlink(missing_ok=True)
                removed += 1
            except OSError:
                log.warning("Could not delete expired evidence %s", p)
        if removed:
            log.info("Retention: deleted %d evidence files older than %.0f days", removed, days)

    def _reload_zones_if_changed(self) -> None:
        """Pick up zone edits from the dashboard without restarting the monitor."""
        path = self.cfg.path("zones_file")
        if path is None or not path.exists():
            return
        mtime = path.stat().st_mtime
        if self._zones_mtime is None:
            self._zones_mtime = mtime
        elif mtime != self._zones_mtime:
            self._zones_mtime = mtime
            try:
                new = ZoneManager.from_file(path)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                log.error("zones.json changed but is invalid, keeping old zones: %s", exc)
                return
            self.pipeline.zones = new
            log.info("Reloaded %d zones from %s", len(new.zones), path)

    def _zone_names(self, ev: ViolationEvent) -> list[str]:
        names = []
        for zid in sorted(ev.zone_ids):
            z = self.pipeline.zones.by_id(zid)
            names.append(z.name if z else zid)
        return names

    def _fields(self, ev: ViolationEvent, now: float) -> dict[str, Any]:
        off = self.ts_offset
        return {
            "rule_id": ev.rule_id,
            "label": self.labels.get(ev.rule_id, ev.rule_id),
            "track_id": ev.track_id,
            "zone_ids": ",".join(sorted(ev.zone_ids)),
            "start_ts": ev.start_ts + off,
            "confirm_ts": ev.confirm_ts + off,
            "end_ts": None if ev.end_ts is None else ev.end_ts + off,
            "end_reason": ev.end_reason,
            "status": "ACTIVE" if ev.is_active else "RESOLVED",
            "score": ev.score,
            "level": ev.level,
            "peak_score": ev.peak_score,
            "peak_level": self.pipeline.scorer.level_for(ev.peak_score),
            "mean_conf": round(ev.mean_confidence(), 3),
            "reopen_count": ev.reopen_count,
            "detail": ev.detail,
            "explanation": explain(ev, self._zone_names(ev), now),
            "camera_id": self.camera_id,
        }

    def _save(self, ev: ViolationEvent, now: float, extra: dict[str, Any] | None = None) -> int:
        db_id = self.store.upsert_event(self.session_id, ev.event_id, {**self._fields(ev, now), **(extra or {})})
        self.db_ids[ev.event_id] = db_id
        return db_id

    # ------------------------------------------------------------------ main hook
    def on_frame(self, result: FrameResult, evidence_frame: np.ndarray, fps: float) -> None:
        now = result.ts
        wall = now + self.ts_offset
        if self._prev_ts is not None:
            self.person_seconds += len(result.persons) * min(max(now - self._prev_ts, 0.0), 1.0)
        self._prev_ts = now
        self.frames += 1

        self.recorder.push(wall, evidence_frame)
        for e in result.engine_events:
            self._handle(e, result, evidence_frame, now, wall)

        if time.time() - self._last_sync >= 1.0:
            self._last_sync = time.time()
            for ev in result.active_events:
                self._save(ev, now)
            self.store.update_session(self.session_id, self.frames, self.person_seconds)
            self._reload_zones_if_changed()
            if time.time() - self._last_purge > 3600:
                self._last_purge = time.time()
                self._apply_retention()

        self.live.publish(evidence_frame, self._status(result, fps))
        control = self.live.read_control()
        if control:
            self._apply_control(control)

    def _handle(self, e: EngineEvent, result: FrameResult, frame: np.ndarray, now: float, wall: float) -> None:
        ev = e.event
        self.recent.appendleft({
            "ts": wall, "kind": e.kind.value, "rule": self.labels.get(ev.rule_id, ev.rule_id),
            "camera": self.camera_name,
            "person": "scene" if ev.track_id == SCENE_TRACK_ID else ev.track_id, "level": ev.level,
            "score": ev.score, "detail": ev.detail, "duration_s": round(ev.duration(now), 1),
        })
        if e.kind is EngineEventKind.CONFIRMED:
            self.session_incidents += 1
        if e.kind is EngineEventKind.CONFIRMED:
            extra: dict[str, Any] = {}
            person = next((p for p in result.persons if p.track_id == ev.track_id), None)
            if person is not None:
                h, w = frame.shape[:2]
                extra = {"foot_x": person.foot_point[0] / w, "foot_y": person.foot_point[1] / h}
            db_id = self._save(ev, now, extra)
            stem = f"evt{db_id:06d}_{ev.rule_id}"
            self.store.set_evidence(db_id, snapshot_path=self.recorder.snapshot(stem, frame),
                                    blurred=bool(self.cfg.get("privacy.blur_faces", True)))
            self.recorder.start_clip(db_id, stem, wall,
                                     lambda event_db_id, path: self.store.set_evidence(event_db_id, clip_path=path))
            who = "Scene" if ev.track_id == SCENE_TRACK_ID else f"Person #{ev.track_id}"
            self.notifier.notify(ev.level, f"{self.labels.get(ev.rule_id, ev.rule_id)} - {who}",
                                 explain(ev, self._zone_names(ev), now))
        elif e.kind is EngineEventKind.REOPENED:
            self._save(ev, now)
        elif e.kind is EngineEventKind.RESOLVED:
            db_id = self._save(ev, now)
            self.store.replace_samples(db_id, [(t + self.ts_offset, c)
                                               for t, c in _downsample(ev.confidences, MAX_SAMPLES)])

    def _status(self, result: FrameResult, fps: float) -> dict[str, Any]:
        return {
            "running": True,
            "session_id": self.session_id,
            "fps": round(fps, 1),
            "persons": len(result.persons),
            "practical_session": self.pipeline.practical_session,
            "after_hours_mode": self.pipeline.after_hours_mode,
            "after_hours": self.pipeline.is_after_hours(),
            "active": [
                {
                    "event_id": self.db_ids.get(ev.event_id),
                    "rule": self.labels.get(ev.rule_id, ev.rule_id),
                    "track": "scene" if ev.track_id == SCENE_TRACK_ID else ev.track_id,
                    "level": ev.level,
                    "score": ev.score,
                    "duration_s": round(ev.duration(result.ts), 1),
                    "detail": ev.detail,
                }
                for ev in sorted(result.active_events, key=lambda e: -e.score)
            ],
            "timings_ms": {k: round(v, 1) for k, v in result.timings_ms.items()},
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "people": self._people(result),
            "events": list(self.recent)[:30],
            "stream_url": self.stream_url,
            "started": self.started_wall,
            "session_incidents": self.session_incidents,
        }

    def _people(self, result: FrameResult) -> list[dict[str, Any]]:
        """Per-person live state: activity, zone, PPE seen, items held, active violations."""
        active_by_track: dict[int, list[ViolationEvent]] = {}
        for ev in result.active_events:
            active_by_track.setdefault(ev.track_id, []).append(ev)
        ppe_classes = {"goggles": ("goggles", "no_goggles"), "lab coat": ("lab_coat", "no_lab_coat"),
                       "gloves": ("gloves", "no_gloves")}
        available = {it_cls for src in self.pipeline.item_sources for it_cls in src.canonical_classes}
        out = []
        for p in sorted(result.persons, key=lambda p: p.track_id):
            seen = {it.detection.cls for it in p.items}
            ppe = {}
            for name, (yes, no) in ppe_classes.items():
                if yes not in available and no not in available:
                    ppe[name] = "not checked"
                elif no in seen:
                    ppe[name] = "missing"
                elif yes in seen:
                    ppe[name] = "worn"
                else:
                    ppe[name] = "not visible"
            zones = [self.pipeline.zones.by_id(z) for z in sorted(p.zones | p.hand_zones)]
            evs = sorted(active_by_track.get(p.track_id, []), key=lambda e: -e.score)
            out.append({
                "track": p.track_id,
                "activity": p.activity or "In view",
                "zones": [f"{z.name} ({z.type})" for z in zones if z is not None],
                "holding": sorted(c.replace("_", "/") for c in seen & {"phone", "cup_bottle", "food"}),
                "ppe": ppe,
                "violations": [{"rule": self.labels.get(e.rule_id, e.rule_id), "level": e.level, "score": e.score,
                                "duration_s": round(e.duration(result.ts), 1)} for e in evs],
                "confidence": round(p.conf, 2),
            })
        return out

    def _apply_control(self, control: dict[str, Any]) -> None:
        if "practical_session" in control:
            self.pipeline.practical_session = bool(control["practical_session"])
        if control.get("after_hours_mode") in ("auto", "on", "off"):
            self.pipeline.after_hours_mode = control["after_hours_mode"]
        log.info("Dashboard control applied: session=%s after_hours=%s",
                 self.pipeline.practical_session, self.pipeline.after_hours_mode)

    # ------------------------------------------------------------------ shutdown
    def close(self, final_events: list[EngineEvent], ts: float) -> None:
        for e in final_events:
            self._save(e.event, ts)
            db_id = self.db_ids[e.event.event_id]
            self.store.replace_samples(db_id, [(t + self.ts_offset, c)
                                               for t, c in _downsample(e.event.confidences, MAX_SAMPLES)])
        self.recorder.flush()
        self.store.update_session(self.session_id, self.frames, self.person_seconds, ended=True,
                                  end_ts=(ts + self.ts_offset) if self.ts_offset else None)
        self.live.mark_stopped()
