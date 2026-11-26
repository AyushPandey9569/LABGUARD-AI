"""Per-track motion estimates (used by the running rule)."""

from __future__ import annotations

import math
from collections import deque

from labguard.types import Point


class KinematicsTracker:
    """Hip speed in body-heights per second.

    Dividing by the person's box height makes the threshold independent of
    distance from the camera: 1.5 body-heights/s means the same at 2 m and 6 m.
    """

    def __init__(self, window_s: float = 0.5, min_dt_s: float = 0.25) -> None:
        self.window_s = window_s
        self.min_dt_s = min_dt_s
        self._hist: dict[int, deque[tuple[float, Point, float]]] = {}

    def update(self, track_id: int, ts: float, point: Point, box_h: float) -> float | None:
        hist = self._hist.setdefault(track_id, deque())
        hist.append((ts, point, box_h))
        while len(hist) > 2 and ts - hist[1][0] >= self.window_s:
            hist.popleft()
        t0, p0, _ = hist[0]
        dt = ts - t0
        if dt < self.min_dt_s:
            return None
        heights = sorted(h for _, _, h in hist)
        median_h = max(1.0, heights[len(heights) // 2])
        dist = math.hypot(point[0] - p0[0], point[1] - p0[1])
        return dist / median_h / dt

    def prune(self, visible_ids: set[int]) -> None:
        for tid in list(self._hist):
            if tid not in visible_ids:
                del self._hist[tid]
