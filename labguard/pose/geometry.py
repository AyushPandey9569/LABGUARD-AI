"""Body geometry from COCO-17 keypoints.

Region boxes (head, torso, hands) are what make PPE association precise:
goggles are matched to the *head* of a person, not to whichever person box
happens to contain them.
"""

from __future__ import annotations

import math

import numpy as np

from labguard.types import HEAD, LEFT_HAND, RIGHT_HAND, TORSO, Box, Point
from labguard.utils.boxes import square_around

# COCO keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16

HEAD_KPS = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)
TORSO_KPS = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)

SKELETON = (
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST), (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE), (NOSE, L_EYE), (NOSE, R_EYE),
    (L_EYE, L_EAR), (R_EYE, R_EAR),
)


def visible(kp_conf: np.ndarray, idxs: tuple[int, ...], thr: float) -> list[int]:
    return [i for i in idxs if kp_conf[i] >= thr]


def _mean(kps: np.ndarray, idxs: list[int]) -> Point:
    pts = kps[idxs]
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def body_scale(kps: np.ndarray, kp_conf: np.ndarray, box: Box, thr: float) -> float:
    """Reference length for size-independent thresholds.

    Shoulder width when it is reliable; otherwise 22 % of box height
    (shoulder width collapses when a person is seen side-on).
    """
    box_h = max(1.0, box[3] - box[1])
    fallback = 0.22 * box_h
    if kp_conf[L_SHOULDER] >= thr and kp_conf[R_SHOULDER] >= thr:
        sw = float(np.linalg.norm(kps[L_SHOULDER] - kps[R_SHOULDER]))
        if sw > 0.1 * box_h:
            return sw
    return fallback


def head_region(kps: np.ndarray, kp_conf: np.ndarray, box: Box, thr: float) -> Box | None:
    """Square around the visible face keypoints; None if the head is not observable."""
    vis = visible(kp_conf, HEAD_KPS, thr)
    if len(vis) < 2:
        return None
    pts = kps[vis]
    spread = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    side = max(2.2 * spread, 0.13 * (box[3] - box[1]))
    cx, cy = _mean(kps, vis)
    return square_around(cx, cy, side)


def torso_region(kps: np.ndarray, kp_conf: np.ndarray, thr: float) -> Box | None:
    vis = visible(kp_conf, TORSO_KPS, thr)
    if len(vis) < 3:
        return None
    pts = kps[vis]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    pad = 0.15 * max(x2 - x1, 1.0)
    return (float(x1 - pad), float(y1), float(x2 + pad), float(y2))


def hand_regions(kps: np.ndarray, kp_conf: np.ndarray, box: Box, scale: float, thr: float) -> dict[str, Box]:
    """Square around each visible wrist, pushed slightly past the wrist toward the hand."""
    out: dict[str, Box] = {}
    side = max(0.6 * scale, 0.1 * (box[3] - box[1]))
    for name, wrist, elbow in ((LEFT_HAND, L_WRIST, L_ELBOW), (RIGHT_HAND, R_WRIST, R_ELBOW)):
        if kp_conf[wrist] < thr:
            continue
        cx, cy = float(kps[wrist][0]), float(kps[wrist][1])
        if kp_conf[elbow] >= thr:
            dx, dy = kps[wrist] - kps[elbow]
            cx += 0.3 * float(dx)
            cy += 0.3 * float(dy)
        out[name] = square_around(cx, cy, side)
    return out


def all_regions(kps: np.ndarray, kp_conf: np.ndarray, box: Box, thr: float) -> tuple[dict[str, Box], float]:
    scale = body_scale(kps, kp_conf, box, thr)
    regions: dict[str, Box] = {}
    head = head_region(kps, kp_conf, box, thr)
    if head is not None:
        regions[HEAD] = head
    torso = torso_region(kps, kp_conf, thr)
    if torso is not None:
        regions[TORSO] = torso
    regions.update(hand_regions(kps, kp_conf, box, scale, thr))
    return regions, scale


def foot_point(kps: np.ndarray, kp_conf: np.ndarray, box: Box, thr: float) -> Point:
    """Ground contact point: ankle midpoint, else bottom-centre of the box."""
    vis = visible(kp_conf, (L_ANKLE, R_ANKLE), thr)
    if vis:
        return _mean(kps, vis)
    return ((box[0] + box[2]) / 2.0, box[3])


def hip_center(kps: np.ndarray, kp_conf: np.ndarray, box: Box, thr: float) -> Point:
    vis = visible(kp_conf, (L_HIP, R_HIP), thr)
    if vis:
        return _mean(kps, vis)
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def torso_angle_deg(kps: np.ndarray, kp_conf: np.ndarray, thr: float) -> float | None:
    """Angle of the shoulder->hip line from vertical (0 = upright, 90 = lying)."""
    sh = visible(kp_conf, (L_SHOULDER, R_SHOULDER), thr)
    hp = visible(kp_conf, (L_HIP, R_HIP), thr)
    if not sh or not hp:
        return None
    sx, sy = _mean(kps, sh)
    hx, hy = _mean(kps, hp)
    dx, dy = hx - sx, hy - sy
    if dx == 0 and dy == 0:
        return None
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def mouth_point(kps: np.ndarray, kp_conf: np.ndarray, thr: float) -> Point | None:
    if kp_conf[NOSE] >= thr:
        return float(kps[NOSE][0]), float(kps[NOSE][1])
    vis = visible(kp_conf, (L_EYE, R_EYE), thr)
    return _mean(kps, vis) if vis else None


def wrist_points(kps: np.ndarray, kp_conf: np.ndarray, thr: float) -> dict[str, Point]:
    out: dict[str, Point] = {}
    for name, idx in ((LEFT_HAND, L_WRIST), (RIGHT_HAND, R_WRIST)):
        if kp_conf[idx] >= thr:
            out[name] = (float(kps[idx][0]), float(kps[idx][1]))
    return out
