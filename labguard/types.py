"""Core data types shared across modules."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
Point = tuple[float, float]

# Canonical classes LabGuard reasons about (detector names are mapped onto these).
PPE_CLASSES = ("goggles", "no_goggles", "lab_coat", "no_lab_coat", "gloves", "no_gloves")
OBJECT_CLASSES = ("phone", "cup_bottle", "food")

# Body regions produced from pose keypoints.
HEAD, TORSO, LEFT_HAND, RIGHT_HAND, BODY = "head", "torso", "left_hand", "right_hand", "body"
HANDS = (LEFT_HAND, RIGHT_HAND)

# Track id used for scene-level rules (e.g. lone worker) that are not tied to a person.
SCENE_TRACK_ID = -1


@dataclass(frozen=True)
class Detection:
    """One object/PPE detection, already mapped to a canonical class."""

    cls: str
    conf: float
    box: Box


@dataclass(frozen=True)
class AssignedItem:
    """A detection attached to a person, with the body region it matched."""

    detection: Detection
    region: str
    overlap: float


@dataclass
class PersonObservation:
    """Everything known about one tracked person in the current frame."""

    track_id: int
    box: Box
    conf: float
    keypoints: np.ndarray  # (17, 2) COCO order, pixels
    kp_conf: np.ndarray  # (17,)
    regions: dict[str, Box] = field(default_factory=dict)
    items: list[AssignedItem] = field(default_factory=list)
    foot_point: Point = (0.0, 0.0)
    zones: set[str] = field(default_factory=set)  # zone ids containing the foot point
    hand_zones: set[str] = field(default_factory=set)  # zone ids containing a visible wrist
    body_scale: float = 1.0  # shoulder width (or fraction of box height) in pixels
    speed_bh_per_s: float | None = None  # hip speed in body-heights per second
    activity: str = ""  # coarse label for the live view (see labguard.pose.activity)

    @property
    def box_height(self) -> float:
        return max(1.0, self.box[3] - self.box[1])

    def best(self, cls: str, regions: tuple[str, ...] | None = None) -> float:
        """Highest confidence of ``cls`` assigned to this person (optionally only in ``regions``)."""
        confs = [
            it.detection.conf
            for it in self.items
            if it.detection.cls == cls and (regions is None or it.region in regions)
        ]
        return max(confs, default=0.0)
