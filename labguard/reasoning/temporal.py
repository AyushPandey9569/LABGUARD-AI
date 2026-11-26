"""Temporal Reasoning Engine - the core of LabGuard.

Turns noisy per-frame rule signals into verified violation events with one
state machine per (rule, track):

    IDLE -> SUSPECTED -> (CONFIRMED) -> ACTIVE -> RESOLVED -> IDLE

* Confirmation: the violation must last >= t_confirm_s AND at least K of the
  last N *observable* frames must be positive. A single false detection is
  rejected as soon as more than N-K negatives arrive.
* Hysteresis: an active violation resolves only after t_clear_s of continuous
  compliance, so one good frame does not end it.
* Cooldown: if the same violation re-confirms within t_cooldown_s of being
  resolved, the old event is *reopened* instead of raising a duplicate alert.
* Occlusion grace: when a track disappears for < t_grace_s its state is kept;
  frames where the rule cannot be observed (signal None) are skipped, not
  counted as compliance.

CONFIRMED is a transition, not a resting state: it is the moment an alert is
emitted (EngineEventKind.CONFIRMED) before the event becomes ACTIVE.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from labguard.reasoning.rules import Signal
from labguard.types import SCENE_TRACK_ID

MAX_HISTORY = 900  # confidence samples kept per event (~1 min at 15 FPS)


class State(Enum):
    IDLE = "IDLE"
    SUSPECTED = "SUSPECTED"
    CONFIRMED = "CONFIRMED"
    ACTIVE = "ACTIVE"
    RESOLVED = "RESOLVED"


@dataclass(frozen=True)
class TemporalParams:
    window_frames: int = 15
    min_positive_frames: int = 10
    t_confirm_s: float = 2.0
    t_clear_s: float = 3.0
    t_cooldown_s: float = 60.0
    t_grace_s: float = 2.0
    t_unobservable_s: float = 15.0

    def __post_init__(self) -> None:
        if not 1 <= self.min_positive_frames <= self.window_frames:
            raise ValueError("need 1 <= min_positive_frames <= window_frames")

    @classmethod
    def from_config(cls, global_cfg: dict[str, Any], rule_cfg: dict[str, Any] | None = None) -> TemporalParams:
        merged = {**(global_cfg or {}), **(rule_cfg or {})}
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: type(getattr(cls, k))(merged[k]) for k in names if k in merged})

    @classmethod
    def frame_by_frame(cls) -> TemporalParams:
        """Baseline for the ablation study: alert on the first positive frame."""
        return cls(window_frames=1, min_positive_frames=1, t_confirm_s=0.0, t_clear_s=0.0,
                   t_cooldown_s=0.0, t_grace_s=0.0)


@dataclass
class ViolationEvent:
    event_id: int
    rule_id: str
    track_id: int
    start_ts: float  # first positive frame (when the violation began)
    confirm_ts: float  # when the alert was raised
    end_ts: float | None = None
    end_reason: str | None = None
    reopen_count: int = 0
    confidences: list[tuple[float, float]] = field(default_factory=list)  # (ts, conf)
    detail: str = ""
    zone_ids: set[str] = field(default_factory=set)
    score: int = 0
    level: str = "LOW"
    peak_score: int = 0

    @property
    def is_active(self) -> bool:
        return self.end_ts is None

    def duration(self, now: float) -> float:
        return max(0.0, (self.end_ts if self.end_ts is not None else now) - self.start_ts)

    def mean_confidence(self) -> float:
        if not self.confidences:
            return 0.0
        return sum(c for _, c in self.confidences) / len(self.confidences)


class EngineEventKind(Enum):
    CONFIRMED = "CONFIRMED"  # new alert
    REOPENED = "REOPENED"  # same violation came back within cooldown (no new alert)
    RESOLVED = "RESOLVED"


@dataclass(frozen=True)
class EngineEvent:
    kind: EngineEventKind
    event: ViolationEvent


@dataclass
class _Tracker:
    params: TemporalParams
    state: State = State.IDLE
    window: deque[bool] = field(default_factory=deque)
    suspect_start: float = 0.0
    pending_conf: list[tuple[float, float]] = field(default_factory=list)
    compliance_start: float | None = None
    last_seen_ts: float = 0.0
    last_observed_ts: float = 0.0
    resolved_ts: float = -math.inf
    from_resolved: bool = False
    event: ViolationEvent | None = None

    def in_cooldown(self, ts: float) -> bool:
        return ts - self.resolved_ts < self.params.t_cooldown_s


class TemporalReasoningEngine:
    def __init__(self, params_by_rule: dict[str, TemporalParams], default: TemporalParams | None = None) -> None:
        self.params_by_rule = params_by_rule
        self.default = default or TemporalParams()
        self._trackers: dict[tuple[str, int], _Tracker] = {}
        self._ids = itertools.count(1)
        self.history: list[ViolationEvent] = []  # every confirmed event, in order

    # ------------------------------------------------------------------ public
    def state_of(self, rule_id: str, track_id: int) -> State:
        t = self._trackers.get((rule_id, track_id))
        return t.state if t else State.IDLE

    def active_events(self) -> list[ViolationEvent]:
        return [t.event for t in self._trackers.values() if t.state is State.ACTIVE and t.event is not None]

    def update(self, rule_id: str, track_id: int, signal: Signal, ts: float) -> list[EngineEvent]:
        key = (rule_id, track_id)
        t = self._trackers.get(key)
        if t is None:
            t = self._trackers[key] = _Tracker(self.params_by_rule.get(rule_id, self.default))
        t.last_seen_ts = ts
        p = t.params

        if signal.positive is None:  # cannot observe this rule right now
            if t.state is State.ACTIVE and ts - t.last_observed_ts >= p.t_unobservable_s:
                return [self._resolve(t, t.last_observed_ts, "unobservable")]
            return []
        t.last_observed_ts = ts

        if t.state is State.RESOLVED and not t.in_cooldown(ts):
            t.state, t.event = State.IDLE, None

        if t.state in (State.IDLE, State.RESOLVED):
            if not signal.positive:
                return []
            t.from_resolved = t.state is State.RESOLVED
            t.state = State.SUSPECTED
            t.suspect_start = ts
            t.window = deque(maxlen=p.window_frames)
            t.pending_conf = []

        t.window.append(bool(signal.positive))

        if t.state is State.SUSPECTED:
            return self._step_suspected(t, rule_id, track_id, signal, ts)
        if t.state is State.ACTIVE:
            return self._step_active(t, signal, ts)
        return []

    def end_frame(self, ts: float, visible_track_ids: set[int]) -> list[EngineEvent]:
        """Handle tracks that were not seen this frame (lost / occluded) and free memory."""
        out: list[EngineEvent] = []
        for key, t in list(self._trackers.items()):
            _, track_id = key
            if track_id == SCENE_TRACK_ID or track_id in visible_track_ids:
                continue
            lost_for = ts - t.last_seen_ts
            if lost_for <= t.params.t_grace_s:
                continue  # occlusion grace: freeze state
            if t.state is State.ACTIVE:
                out.append(self._resolve(t, t.last_seen_ts, "track_lost"))
            elif t.state is State.SUSPECTED:
                t.state = State.IDLE
            if t.state is State.IDLE or (t.state is State.RESOLVED and not t.in_cooldown(ts)):
                del self._trackers[key]
        return out

    def close_all(self, ts: float, reason: str = "shutdown") -> list[EngineEvent]:
        return [self._resolve(t, ts, reason) for t in self._trackers.values() if t.state is State.ACTIVE]

    # ------------------------------------------------------------------ steps
    def _step_suspected(
        self, t: _Tracker, rule_id: str, track_id: int, signal: Signal, ts: float
    ) -> list[EngineEvent]:
        p = t.params
        if signal.positive:
            t.pending_conf.append((ts, signal.confidence))
        positives = sum(t.window)
        negatives = len(t.window) - positives
        if negatives > p.window_frames - p.min_positive_frames:
            # K of N can no longer be reached: it was noise.
            t.state = State.RESOLVED if (t.from_resolved and t.in_cooldown(ts)) else State.IDLE
            return []

        required = max(1, math.ceil(p.min_positive_frames * len(t.window) / p.window_frames))
        if ts - t.suspect_start < p.t_confirm_s or positives < required:
            return []

        t.state = State.ACTIVE
        t.compliance_start = None
        if t.from_resolved and t.event is not None and t.in_cooldown(ts):
            ev = t.event
            ev.end_ts, ev.end_reason = None, None
            ev.reopen_count += 1
            ev.detail = signal.detail
            self._add_conf(ev, t.pending_conf)
            return [EngineEvent(EngineEventKind.REOPENED, ev)]

        ev = ViolationEvent(next(self._ids), rule_id, track_id, start_ts=t.suspect_start, confirm_ts=ts,
                            detail=signal.detail)
        self._add_conf(ev, t.pending_conf)
        t.event = ev
        self.history.append(ev)
        return [EngineEvent(EngineEventKind.CONFIRMED, ev)]

    def _step_active(self, t: _Tracker, signal: Signal, ts: float) -> list[EngineEvent]:
        assert t.event is not None
        if signal.positive:
            t.compliance_start = None
            self._add_conf(t.event, [(ts, signal.confidence)])
            if signal.detail:
                t.event.detail = signal.detail
            return []
        if t.compliance_start is None:
            t.compliance_start = ts
        if ts - t.compliance_start >= t.params.t_clear_s:
            return [self._resolve(t, t.compliance_start, "compliant")]
        return []

    def _resolve(self, t: _Tracker, end_ts: float, reason: str) -> EngineEvent:
        assert t.event is not None
        t.state = State.RESOLVED
        t.resolved_ts = end_ts
        t.compliance_start = None
        t.event.end_ts = end_ts
        t.event.end_reason = reason
        return EngineEvent(EngineEventKind.RESOLVED, t.event)

    @staticmethod
    def _add_conf(ev: ViolationEvent, samples: list[tuple[float, float]]) -> None:
        ev.confidences.extend(samples)
        if len(ev.confidences) > MAX_HISTORY:
            del ev.confidences[: len(ev.confidences) - MAX_HISTORY]
