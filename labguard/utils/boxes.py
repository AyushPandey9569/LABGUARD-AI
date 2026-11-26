"""Axis-aligned box helpers. Boxes are (x1, y1, x2, y2)."""

from __future__ import annotations

from labguard.types import Box


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def iou(a: Box, b: Box) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def overlap_min(a: Box, b: Box) -> float:
    """Intersection over the smaller box.

    Works for both small-in-large (goggles inside a head region) and
    large-over-small (a lab-coat box covering the torso region).
    """
    smaller = min(area(a), area(b))
    return intersection(a, b) / smaller if smaller > 0 else 0.0


def center(b: Box) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def contains_point(b: Box, x: float, y: float) -> bool:
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def square_around(cx: float, cy: float, side: float) -> Box:
    h = side / 2.0
    return (cx - h, cy - h, cx + h, cy + h)


def expand(b: Box, frac: float) -> Box:
    dw = (b[2] - b[0]) * frac
    dh = (b[3] - b[1]) * frac
    return (b[0] - dw, b[1] - dh, b[2] + dw, b[3] + dh)


def clip(b: Box, width: int, height: int) -> Box:
    return (
        min(max(0.0, b[0]), width - 1.0),
        min(max(0.0, b[1]), height - 1.0),
        min(max(0.0, b[2]), width - 1.0),
        min(max(0.0, b[3]), height - 1.0),
    )
