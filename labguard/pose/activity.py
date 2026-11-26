"""Coarse per-person activity from pose and motion, for the live Activity view."""

from __future__ import annotations

import math

from labguard.pose import geometry as geo
from labguard.types import PersonObservation

LYING, RUNNING, WALKING, SEATED, STANDING, IN_VIEW = (
    "Lying down", "Running", "Walking", "Seated", "Standing", "In view")


def classify(p: PersonObservation, kp_thr: float = 0.5, run_speed: float = 1.5, walk_speed: float = 0.25) -> str:
    """Best-effort label. Motion labels need the legs in view (a close-up upper body cannot run or walk)."""
    x1, y1, x2, y2 = p.box
    aspect = (x2 - x1) / max(1.0, y2 - y1)
    angle = geo.torso_angle_deg(p.keypoints, p.kp_conf, kp_thr)
    hips = geo.visible(p.kp_conf, (geo.L_HIP, geo.R_HIP), kp_thr)
    knees = geo.visible(p.kp_conf, (geo.L_KNEE, geo.R_KNEE), kp_thr)
    legs = geo.visible(p.kp_conf, (geo.L_KNEE, geo.R_KNEE, geo.L_ANKLE, geo.R_ANKLE), kp_thr)
    if angle is not None and angle >= 60 and aspect >= 1.2:
        return LYING
    if hips and len(legs) >= 2 and p.speed_bh_per_s is not None:
        if p.speed_bh_per_s >= run_speed:
            return RUNNING
        if p.speed_bh_per_s >= walk_speed:
            return WALKING
    if hips and knees:
        # thigh close to horizontal -> seated
        hx = sum(p.keypoints[i][0] for i in hips) / len(hips)
        hy = sum(p.keypoints[i][1] for i in hips) / len(hips)
        kx = sum(p.keypoints[i][0] for i in knees) / len(knees)
        ky = sum(p.keypoints[i][1] for i in knees) / len(knees)
        thigh_from_vertical = math.degrees(math.atan2(abs(kx - hx), abs(ky - hy) + 1e-6))
        return SEATED if thigh_from_vertical > 55 else STANDING
    return IN_VIEW
