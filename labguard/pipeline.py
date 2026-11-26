"""Per-frame orchestration: perception -> association -> rules -> temporal engine -> risk."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from typing import Protocol

import numpy as np

from labguard.association.ppe import associate
from labguard.config import AppConfig
from labguard.pose import geometry as geo
from labguard.pose.activity import classify as classify_activity
from labguard.pose.kinematics import KinematicsTracker
from labguard.reasoning.rules import Rule, SceneContext, build_rules
from labguard.reasoning.temporal import (
    EngineEvent,
    EngineEventKind,
    TemporalParams,
    TemporalReasoningEngine,
    ViolationEvent,
)
from labguard.scoring.risk import RiskConfig, RiskScorer
from labguard.types import SCENE_TRACK_ID, Box, Detection, PersonObservation
from labguard.zones import ZoneManager

log = logging.getLogger(__name__)


class PersonSource(Protocol):
    def track(self, frame: np.ndarray) -> list[PersonObservation]: ...


class ItemSource(Protocol):
    @property
    def canonical_classes(self) -> frozenset[str]: ...

    def detect(self, frame: np.ndarray, person_boxes: list[Box] | None = None) -> list[Detection]: ...


@dataclass
class FrameResult:
    ts: float
    persons: list[PersonObservation]
    detections: list[Detection]
    unassigned: list[Detection]
    engine_events: list[EngineEvent]
    active_events: list[ViolationEvent]
    timings_ms: dict[str, float] = field(default_factory=dict)


ABLATION_MODES = {
    "A": "Frame-by-frame detection (alert on every positive frame)",
    "B": "+ Tracking (a track's positive frames merged into one event)",
    "C": "+ Temporal reasoning (K-of-N confirmation, hysteresis, cooldown, occlusion grace)",
    "D": "+ Context rules (session mode, schedule, hazard-zone requirements) = full LabGuard",
}


def _parse_hhmm(s: str) -> dtime:
    h, m = str(s).split(":")
    return dtime(int(h), int(m))


class LabGuardPipeline:
    def __init__(
        self,
        cfg: AppConfig,
        person_source: PersonSource,
        item_sources: list[ItemSource],
        zones: ZoneManager | None = None,
        frame_by_frame: bool = False,
        mode: str = "D",
    ) -> None:
        """``mode`` selects the ablation variant (see ABLATION_MODES); D is the full system."""
        if frame_by_frame:
            mode = "A"
        if mode not in ABLATION_MODES:
            raise ValueError(f"mode must be one of {list(ABLATION_MODES)}")
        self.mode = mode
        self.context_enabled = mode == "D"
        self.cfg = cfg
        self.person_source = person_source
        self.item_sources = item_sources
        self.zones = zones if zones is not None else ZoneManager.from_file(cfg.path("zones_file"))
        self.kp_thr = float(cfg.get("models.pose.keypoint_conf", 0.5))
        self.min_overlap = float(cfg.get("association.min_overlap", 0.3))

        available = frozenset().union(*(s.canonical_classes for s in item_sources)) if item_sources else frozenset()
        self.rules: list[Rule] = build_rules(cfg.rules, available, self.kp_thr)
        log.info("Active rules: %s", [r.rule_id for r in self.rules])

        global_t = cfg.get("temporal", {}) or {}
        if mode == "A":  # every positive frame is its own alert
            params = {r.rule_id: TemporalParams.frame_by_frame() for r in self.rules}
        elif mode == "B":  # tracking only: merge a track's positive frames, no confirmation/hysteresis
            unobs = float(global_t.get("t_unobservable_s", 15.0))
            params = {r.rule_id: TemporalParams(window_frames=1, min_positive_frames=1, t_confirm_s=0.0,
                                                t_clear_s=1.0, t_cooldown_s=0.0, t_grace_s=2.0,
                                                t_unobservable_s=unobs) for r in self.rules}
        else:
            params = {r.rule_id: TemporalParams.from_config(global_t, cfg.rules.get(r.rule_id)) for r in self.rules}
        self.engine = TemporalReasoningEngine(params, TemporalParams.from_config(global_t))

        self.scorer = RiskScorer(
            RiskConfig.from_config(cfg.get("risk", {}) or {}),
            {r.rule_id: r.severity for r in self.rules},
            {r.rule_id: r.force_level for r in self.rules if r.force_level},
        )
        self._repeats: dict[int, int] = {}  # event_id -> earlier confirmations

        speed_window = float((cfg.rules.get("V9_running") or {}).get("speed_window_s", 0.5))
        self.kinematics = KinematicsTracker(window_s=speed_window)
        self._run_speed = float((cfg.rules.get("V9_running") or {}).get("speed_body_heights_per_s", 1.5))
        self._frame_index = 0
        self._last_items: dict[int, list[Detection]] = {}

        self.practical_session = bool(cfg.get("context.practical_session_mode", True))
        self.after_hours_mode = str(cfg.get("context.after_hours.mode", "auto"))
        self._ah_start = _parse_hhmm(cfg.get("context.after_hours.start", "19:00"))
        self._ah_end = _parse_hhmm(cfg.get("context.after_hours.end", "07:00"))

    # ------------------------------------------------------------------ context
    def is_after_hours(self, now: datetime | None = None) -> bool:
        if self.after_hours_mode in ("on", "off"):
            return self.after_hours_mode == "on"
        t = (now or datetime.now()).time()
        if self._ah_start <= self._ah_end:
            return self._ah_start <= t < self._ah_end
        return t >= self._ah_start or t < self._ah_end  # window wraps midnight

    # ------------------------------------------------------------------ main step
    def process(self, frame: np.ndarray, ts: float) -> FrameResult:
        import time

        timings: dict[str, float] = {}
        h, w = frame.shape[:2]
        self.zones.set_frame_size(w, h)

        t0 = time.perf_counter()
        persons = self.person_source.track(frame)
        timings["pose_track"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        person_boxes = [p.box for p in persons]
        detections: list[Detection] = []
        for i, src in enumerate(self.item_sources):
            # Optional frame skipping per detector: phones, cups and PPE barely move between frames,
            # so reusing the previous result frees GPU time for the person/pose model.
            every = max(1, int(getattr(src, "every_n_frames", 1)))
            if self._frame_index % every == 0 or i not in self._last_items:
                self._last_items[i] = src.detect(frame, person_boxes)
            detections.extend(self._last_items[i])
        self._frame_index += 1
        timings["detect"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        result = self.process_observations(persons, detections, ts)
        timings["reason"] = (time.perf_counter() - t0) * 1000
        result.timings_ms = timings
        return result

    def process_observations(
        self, persons: list[PersonObservation], detections: list[Detection], ts: float
    ) -> FrameResult:
        """Everything after the neural networks. Pure Python, so it is unit-testable."""
        thr = self.kp_thr
        excluded = self.zones.ids_of_type("excluded")
        if excluded:
            # Exclusion zones: anything standing in them is ignored entirely (posters, toys, mannequins, a
            # rest area). Uses the box bottom-centre so it also works when no ankles are visible.
            persons = [p for p in persons
                       if not (self.zones.ids_at(((p.box[0] + p.box[2]) / 2, p.box[3])) & excluded)]
        for p in persons:
            p.regions, p.body_scale = geo.all_regions(p.keypoints, p.kp_conf, p.box, thr)
            p.foot_point = geo.foot_point(p.keypoints, p.kp_conf, p.box, thr)
            p.zones = self.zones.ids_at(p.foot_point)
            p.hand_zones = set()
            for pt in geo.wrist_points(p.keypoints, p.kp_conf, thr).values():
                p.hand_zones |= self.zones.ids_at(pt)
            p.speed_bh_per_s = self.kinematics.update(
                p.track_id, ts, geo.hip_center(p.keypoints, p.kp_conf, p.box, thr), p.box_height
            )
            p.activity = classify_activity(p, thr, self._run_speed)
        unassigned = associate(persons, detections, self.min_overlap)

        scene = SceneContext(ts, persons, self.zones, self.practical_session, self.is_after_hours(),
                             context_enabled=self.context_enabled)
        events: list[EngineEvent] = []
        for rule in self.rules:
            if rule.scope == "scene":
                events += self.engine.update(rule.rule_id, SCENE_TRACK_ID, rule.evaluate(None, scene), ts)
            else:
                for p in persons:
                    events += self.engine.update(rule.rule_id, p.track_id, rule.evaluate(p, scene), ts)

        visible = {p.track_id for p in persons}
        events += self.engine.end_frame(ts, visible)
        self.kinematics.prune(visible)

        for e in events:
            if e.kind is EngineEventKind.CONFIRMED:
                self._repeats[e.event.event_id] = self.scorer.register_confirmation(
                    e.event.rule_id, e.event.track_id, e.event.confirm_ts
                )

        by_track = {p.track_id: p for p in persons}
        hazard_ids = self.zones.ids_of_type("hazard")
        active = self.engine.active_events()
        for ev in active + [e.event for e in events if e.kind is EngineEventKind.RESOLVED]:
            person = by_track.get(ev.track_id)
            if person is not None and ev.is_active:
                ev.zone_ids |= person.zones | person.hand_zones
            in_hazard = person is not None and bool((person.zones | person.hand_zones) & hazard_ids)
            ev.score, ev.level = self.scorer.score(
                ev.rule_id, ev.duration(ts), in_hazard, self._repeats.get(ev.event_id, 0)
            )
            ev.peak_score = max(ev.peak_score, ev.score)

        return FrameResult(ts, persons, detections, unassigned, events, active)

    def shutdown(self, ts: float) -> list[EngineEvent]:
        return self.engine.close_all(ts)

    def rule_label(self, rule_id: str) -> str:
        return next((r.label for r in self.rules if r.rule_id == rule_id), rule_id)


def build_models(cfg: AppConfig) -> tuple[PersonSource, list[ItemSource]]:
    """Load the pose tracker and item detectors (shared by the live monitor and evaluation)."""
    pl = build_pipeline(cfg)
    return pl.person_source, pl.item_sources


def build_pipeline(cfg: AppConfig, frame_by_frame: bool = False, mode: str = "D") -> LabGuardPipeline:
    """Create the pipeline with real YOLO models (needs ultralytics + weights)."""
    from labguard.detection.models import ObjectDetector, PoseTracker, resolve_device

    device = resolve_device(str(cfg.get("device", "auto")))
    half = bool(cfg.get("half_precision", True))
    log.info("Device: %s (half=%s)", device, half and device != "cpu")

    tracker_path = cfg.path("tracking.tracker")
    tracker = str(tracker_path) if tracker_path and tracker_path.exists() else "bytetrack.yaml"
    pose = PoseTracker(
        str(cfg.get("models.pose.weights")),
        int(cfg.get("models.pose.imgsz", 960)),
        float(cfg.get("models.pose.conf", 0.35)),
        device,
        half,
        tracker,
    )

    items: list[ItemSource] = []
    for name in ("objects", "ppe"):
        m = cfg.get(f"models.{name}") or {}
        if not m.get("weights"):
            log.warning("models.%s.weights not set - rules needing it will be disabled", name)
            continue
        weights = cfg.path(f"models.{name}.weights")
        weights_arg = str(weights) if weights and weights.exists() else str(m["weights"])  # hub names download
        items.append(
            ObjectDetector(
                name,
                weights_arg,
                int(m.get("imgsz", 640)),
                float(m.get("conf", 0.3)),
                device,
                half,
                cfg.class_map(str(m.get("class_map", name))),
                mode=str(m.get("mode", "full")),
                crop_padding=float(m.get("crop_padding", 0.15)),
            )
        )
        items[-1].every_n_frames = int(m.get("every_n_frames", 1))
    return LabGuardPipeline(cfg, pose, items, frame_by_frame=frame_by_frame, mode=mode)
