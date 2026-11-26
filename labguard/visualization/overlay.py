"""Draw zones, people, PPE and active violations on a frame (BGR)."""

from __future__ import annotations

import cv2
import numpy as np

from labguard.pipeline import FrameResult
from labguard.pose.geometry import SKELETON
from labguard.reasoning.temporal import ViolationEvent
from labguard.types import SCENE_TRACK_ID
from labguard.zones import ZoneManager

LEVEL_COLORS = {
    "OK": (80, 200, 80),
    "LOW": (0, 220, 255),
    "MEDIUM": (0, 140, 255),
    "HIGH": (0, 0, 255),
    "CRITICAL": (200, 0, 255),
}
ZONE_COLORS = {"restricted": (0, 0, 255), "hazard": (0, 165, 255), "general": (200, 200, 200),
               "excluded": (120, 120, 120)}
ITEM_COLORS = {
    "goggles": (80, 200, 80), "lab_coat": (80, 200, 80), "gloves": (80, 200, 80),
    "no_goggles": (0, 0, 255), "no_lab_coat": (0, 0, 255), "no_gloves": (0, 0, 255),
    "phone": (255, 120, 0), "cup_bottle": (255, 0, 160), "food": (255, 0, 160),
}
LEVEL_ORDER = ("OK", "LOW", "MEDIUM", "HIGH", "CRITICAL")
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float = 0.55) -> None:
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - base + 1), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)


def draw_zones(img: np.ndarray, zones: ZoneManager) -> None:
    overlay = img.copy()
    for z in zones.zones:
        pts = z.scaled.astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], ZONE_COLORS.get(z.type, (200, 200, 200)))
    cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)
    for z in zones.zones:
        pts = z.scaled.astype(np.int32).reshape(-1, 1, 2)
        color = ZONE_COLORS.get(z.type, (200, 200, 200))
        cv2.polylines(img, [pts], True, color, 2)
        x, y = z.scaled[0]
        _label(img, f"{z.name} ({z.type})", (int(x), int(y) - 4), color, 0.5)


def render(
    frame: np.ndarray,
    result: FrameResult,
    zones: ZoneManager,
    labels: dict[str, str],
    fps: float,
    practical_session: bool,
    show_zones: bool = True,
    show_skeleton: bool = True,
) -> np.ndarray:
    img = frame.copy()
    if show_zones:
        draw_zones(img, zones)

    events_by_track: dict[int, list[ViolationEvent]] = {}
    for ev in result.active_events:
        events_by_track.setdefault(ev.track_id, []).append(ev)

    flash = int(result.ts * 4) % 2 == 0
    for p in result.persons:
        evs = events_by_track.get(p.track_id, [])
        level = max((e.level for e in evs), key=LEVEL_ORDER.index, default="OK")
        color = LEVEL_COLORS[level]
        thick = 4 if level == "CRITICAL" and flash else 2
        x1, y1, x2, y2 = (int(v) for v in p.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)

        if show_skeleton:
            for a, b in SKELETON:
                if p.kp_conf[a] >= 0.5 and p.kp_conf[b] >= 0.5:
                    pa = tuple(int(v) for v in p.keypoints[a])
                    pb = tuple(int(v) for v in p.keypoints[b])
                    cv2.line(img, pa, pb, (255, 255, 255), 1, cv2.LINE_AA)
            cx, cy = (int(v) for v in p.foot_point)
            cv2.circle(img, (cx, cy), 5, color, -1)

        for it in p.items:
            d = it.detection
            c = ITEM_COLORS.get(d.cls, (255, 255, 255))
            bx1, by1, bx2, by2 = (int(v) for v in d.box)
            cv2.rectangle(img, (bx1, by1), (bx2, by2), c, 1)
            cv2.putText(img, f"{d.cls} {d.conf:.2f}", (bx1, by2 + 12), FONT, 0.4, c, 1, cv2.LINE_AA)

        _label(img, f"ID {p.track_id}" + (f" | {p.activity}" if p.activity else ""), (x1, y1 - 2), color)
        for i, ev in enumerate(sorted(evs, key=lambda e: -e.score)):
            _label(img, f"{labels.get(ev.rule_id, ev.rule_id)} {ev.score}", (x1, y2 + 22 + 22 * i),
                   LEVEL_COLORS[ev.level], 0.5)

    _draw_panel(img, result, labels, fps, practical_session)
    return img


def _draw_panel(img: np.ndarray, result: FrameResult, labels: dict[str, str], fps: float,
                practical_session: bool) -> None:
    lines = [(f"LabGuard AI  |  {fps:4.1f} FPS  |  session mode: {'ON' if practical_session else 'OFF'}",
              (255, 255, 255))]
    if not result.active_events:
        lines.append(("No active violations", LEVEL_COLORS["OK"]))
    for ev in sorted(result.active_events, key=lambda e: -e.score)[:8]:
        who = "scene" if ev.track_id == SCENE_TRACK_ID else f"ID {ev.track_id}"
        dur = ev.duration(result.ts)
        lines.append((f"[{ev.level:8s}] {labels.get(ev.rule_id, ev.rule_id):16s} {who:7s} "
                      f"{dur:5.0f}s  risk {ev.score}", LEVEL_COLORS[ev.level]))
    h = 22 * len(lines) + 12
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (620, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, (text, color) in enumerate(lines):
        cv2.putText(img, text, (10, 24 + 22 * i), FONT, 0.55, color, 1, cv2.LINE_AA)
