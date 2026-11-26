"""Violation rules and the rule registry.

A rule looks at ONE frame and returns a Signal:
    positive=True   violation visible in this frame
    positive=False  compliant in this frame (or the rule's context gate is off)
    positive=None   cannot be observed (e.g. head turned away) - skipped by the
                    temporal engine instead of being counted as compliance

Rules never decide alerts themselves; the temporal engine does. To add a
rule: subclass Rule, decorate it with @register_rule, add it to rules.yaml.
"""

from __future__ import annotations

import logging
import math
from abc import ABC
from dataclasses import dataclass
from typing import Any, ClassVar

from labguard.types import BODY, HANDS, HEAD, TORSO, PersonObservation
from labguard.zones import ZoneManager

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Signal:
    positive: bool | None
    confidence: float = 0.0
    detail: str = ""


NOT_OBSERVABLE = Signal(None)
COMPLIANT = Signal(False)


@dataclass
class SceneContext:
    ts: float
    persons: list[PersonObservation]
    zones: ZoneManager
    practical_session: bool
    after_hours: bool
    # Ablation switch: False ignores context (session mode, schedule, hazard-zone requirements),
    # so every rule applies everywhere, all the time.
    context_enabled: bool = True

    def zone_name(self, zone_id: str) -> str:
        z = self.zones.by_id(zone_id)
        return z.name if z else zone_id

    def zones_of_type(self, ids: set[str], zone_type: str) -> set[str]:
        return {zid for zid in ids if (z := self.zones.by_id(zid)) is not None and z.type == zone_type}


RULE_REGISTRY: dict[str, type[Rule]] = {}


def register_rule(cls: type[Rule]) -> type[Rule]:
    RULE_REGISTRY[cls.rule_id] = cls
    return cls


class Rule(ABC):
    rule_id: ClassVar[str]
    label: ClassVar[str]  # short text for overlays, e.g. "NO GOGGLES"
    scope: ClassVar[str] = "person"  # "person" or "scene"
    # Rule is usable only if the detectors provide at least one of these classes.
    required_any: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.severity = float(params.get("severity", 0.5))
        self.force_level: str | None = params.get("force_level")

    def is_available(self, available_classes: frozenset[str]) -> bool:
        return not self.required_any or bool(self.required_any & available_classes)

    def gate_open(self, scene: SceneContext) -> bool:
        if not scene.context_enabled:
            return True
        requires = self.params.get("requires")
        if requires == "practical_session_mode":
            return scene.practical_session
        if requires == "after_hours":
            return scene.after_hours
        return True

    def evaluate(self, person: PersonObservation | None, scene: SceneContext) -> Signal:
        if not self.gate_open(scene):
            return COMPLIANT
        if self.scope == "scene":
            return self.check_scene(scene)
        assert person is not None
        return self.check(person, scene)

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        raise NotImplementedError

    def check_scene(self, scene: SceneContext) -> Signal:
        raise NotImplementedError


def _ppe_signal(
    person: PersonObservation,
    regions: tuple[str, ...],
    present_cls: str,
    missing_cls: str,
    observable: bool,
    absence_as_violation: bool,
    what: str,
) -> Signal:
    """Shared logic for 'wearing X?' rules."""
    if not observable:
        return NOT_OBSERVABLE
    present = person.best(present_cls, regions)
    missing = person.best(missing_cls, regions)
    if missing > 0 and missing >= present:
        return Signal(True, missing, f"{what} missing (detected, conf {missing:.2f})")
    if present > 0:
        return Signal(False, present)
    if absence_as_violation:
        return Signal(True, 0.3, f"{what} not detected")
    return NOT_OBSERVABLE


# --------------------------------------------------------------------- PPE
@register_rule
class NoGoggles(Rule):
    rule_id = "V1_no_goggles"
    label = "NO GOGGLES"
    required_any = frozenset({"goggles", "no_goggles"})

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        return _ppe_signal(person, (HEAD,), "goggles", "no_goggles", HEAD in person.regions,
                           bool(self.params.get("absence_as_violation", True)), "Goggles")


@register_rule
class NoLabCoat(Rule):
    rule_id = "V2_no_lab_coat"
    label = "NO LAB COAT"
    required_any = frozenset({"lab_coat", "no_lab_coat"})

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        return _ppe_signal(person, (TORSO, BODY), "lab_coat", "no_lab_coat", TORSO in person.regions,
                           bool(self.params.get("absence_as_violation", True)), "Lab coat")


@register_rule
class NoGloves(Rule):
    rule_id = "V3_no_gloves"
    label = "NO GLOVES"
    required_any = frozenset({"gloves", "no_gloves"})

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        # Context: gloves are only required when a hand is inside a hazard zone.
        hazard = scene.zones_of_type(person.hand_zones, "hazard")
        if not hazard and scene.context_enabled:
            return COMPLIANT
        hands = tuple(h for h in HANDS if h in person.regions)
        sig = _ppe_signal(person, hands, "gloves", "no_gloves", bool(hands),
                          bool(self.params.get("absence_as_violation", False)), "Gloves")
        if sig.positive and hazard:
            names = ", ".join(sorted(scene.zone_name(z) for z in hazard))
            return Signal(True, sig.confidence, f"{sig.detail} at {names}")
        return sig


# --------------------------------------------------------------------- zones
@register_rule
class RestrictedZone(Rule):
    rule_id = "V4_restricted_zone"
    label = "RESTRICTED ZONE"

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        inside = scene.zones_of_type(person.zones, "restricted")
        if not inside:
            return COMPLIANT
        names = ", ".join(sorted(scene.zone_name(z) for z in inside))
        return Signal(True, person.conf, f"Entered restricted zone {names}")


@register_rule
class LoneWorker(Rule):
    rule_id = "V5_lone_worker"
    label = "LONE WORKER"
    scope = "scene"

    def check_scene(self, scene: SceneContext) -> Signal:
        if len(scene.persons) == 1:
            return Signal(True, scene.persons[0].conf, "Only one person in the lab after hours")
        return COMPLIANT


# --------------------------------------------------------------------- behaviour
@register_rule
class EatDrink(Rule):
    rule_id = "V6_eat_drink"
    label = "EATING/DRINKING"
    required_any = frozenset({"cup_bottle", "food"})

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        from labguard.pose.geometry import mouth_point, wrist_points

        thr = float(self.params.get("keypoint_conf", 0.5))
        ratio = float(self.params.get("hand_mouth_ratio", 0.6))
        best_item = max(person.best("cup_bottle"), person.best("food"))

        mouth = mouth_point(person.keypoints, person.kp_conf, thr)
        wrists = wrist_points(person.keypoints, person.kp_conf, thr)

        # Bottle/food held up to the face often hides the mouth keypoints - but it must be *held*:
        # close to a camera the head region is large and background objects overlap it.
        reach = float(self.params.get("hold_distance_ratio", 1.0)) * max(person.body_scale, 1.0)
        for it in person.items:
            d = it.detection
            if d.cls in ("cup_bottle", "food") and it.region == HEAD:
                cx, cy = (d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2
                if any(math.hypot(wx - cx, wy - cy) <= reach for wx, wy in wrists.values()):
                    return Signal(True, d.conf, "Food/drink at mouth")

        if mouth is None or not wrists:
            return NOT_OBSERVABLE
        for hand, (wx, wy) in wrists.items():
            near = math.hypot(wx - mouth[0], wy - mouth[1]) / max(person.body_scale, 1.0) < ratio
            held = max(person.best("cup_bottle", (hand,)), person.best("food", (hand,)))
            if near and held > 0:
                return Signal(True, held, "Hand-to-mouth with food/drink")
        return Signal(False, best_item)


@register_rule
class PhoneAtHazard(Rule):
    rule_id = "V7_phone_hazard"
    label = "PHONE AT HAZARD"
    required_any = frozenset({"phone"})

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        hazard = scene.zones_of_type(person.zones | person.hand_zones, "hazard")
        if not hazard and scene.context_enabled:
            return COMPLIANT
        conf = person.best("phone")
        if conf > 0:
            where = f" at {', '.join(sorted(scene.zone_name(z) for z in hazard))}" if hazard else ""
            return Signal(True, conf, f"Phone in use{where}")
        return COMPLIANT


@register_rule
class Fall(Rule):
    rule_id = "V8_fall"
    label = "PERSON DOWN"

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        from labguard.pose.geometry import torso_angle_deg

        thr = float(self.params.get("keypoint_conf", 0.5))
        x1, y1, x2, y2 = person.box
        aspect = (x2 - x1) / max(1.0, y2 - y1)
        angle = torso_angle_deg(person.keypoints, person.kp_conf, thr)
        if angle is None:
            # Box shape alone is only trusted when the lower body is visible. A head-and-shoulders
            # close-up (e.g. someone sitting at a laptop webcam) is also wider than tall.
            from labguard.pose.geometry import L_ANKLE, L_HIP, L_KNEE, R_ANKLE, R_HIP, R_KNEE, visible

            lower = visible(person.kp_conf, (L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE), thr)
            if len(lower) >= 2 and aspect >= float(self.params.get("fallback_aspect_ratio", 1.5)):
                return Signal(True, 0.5, f"Person lying down (box w/h {aspect:.1f})")
            return NOT_OBSERVABLE
        if angle >= float(self.params.get("torso_angle_deg", 60)) and aspect >= float(
            self.params.get("aspect_ratio", 1.2)
        ):
            return Signal(True, person.conf, f"Person down (torso {angle:.0f} deg from vertical)")
        return Signal(False, person.conf)


@register_rule
class Running(Rule):
    rule_id = "V9_running"
    label = "RUNNING"

    def check(self, person: PersonObservation, scene: SceneContext) -> Signal:
        from labguard.pose.geometry import L_ANKLE, L_HIP, L_KNEE, R_ANKLE, R_HIP, R_KNEE, visible

        if person.speed_bh_per_s is None:
            return NOT_OBSERVABLE
        # Running is judged only with the legs in view. For an upper-body close-up (someone seated at a
        # laptop camera) the box is partial, so ordinary leaning reads as a large speed.
        kthr = float(self.params.get("keypoint_conf", 0.5))
        hips = visible(person.kp_conf, (L_HIP, R_HIP), kthr)
        legs = visible(person.kp_conf, (L_KNEE, R_KNEE, L_ANKLE, R_ANKLE), kthr)
        if not hips or len(legs) < 2:
            return NOT_OBSERVABLE
        thr = float(self.params.get("speed_body_heights_per_s", 1.5))
        if person.speed_bh_per_s > thr:
            return Signal(True, min(1.0, person.speed_bh_per_s / (2 * thr)),
                          f"Running ({person.speed_bh_per_s:.1f} body-heights/s)")
        return Signal(False, 1.0)


def build_rules(rules_cfg: dict[str, dict[str, Any]], available_classes: frozenset[str],
                keypoint_conf: float = 0.5) -> list[Rule]:
    """Instantiate enabled rules from rules.yaml, skipping ones the detectors cannot support."""
    rules: list[Rule] = []
    for rule_id, params in rules_cfg.items():
        params = dict(params or {})
        if not params.get("enabled", True):
            continue
        cls = RULE_REGISTRY.get(rule_id)
        if cls is None:
            log.warning("rules.yaml: unknown rule %s (registered: %s)", rule_id, sorted(RULE_REGISTRY))
            continue
        params.setdefault("keypoint_conf", keypoint_conf)
        rule = cls(params)
        if not rule.is_available(available_classes):
            log.warning("%s disabled: no detector provides any of %s", rule_id, sorted(cls.required_any))
            continue
        rules.append(rule)
    return rules
