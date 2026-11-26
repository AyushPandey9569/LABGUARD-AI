"""Facility floor plan and camera-to-floor mapping.

The plan is a set of rectangular rooms in metres (origin top-left, y downwards, as on a drawing).
Each camera is calibrated with four floor points visible in its image: their position in the
image (normalised 0-1) and on the plan (metres). A perspective transform (homography) then maps
any floor point in the image - such as a person's feet when an incident is confirmed - onto the
plan. Zone polygons drawn on the camera image are projected the same way.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOM_TYPES = ("lab", "storage", "corridor", "office", "utility", "exit")


@dataclass
class Room:
    name: str
    x: float
    y: float
    w: float
    h: float
    type: str = "lab"

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    def outline(self) -> list[tuple[float, float]]:
        return [(self.x, self.y), (self.x + self.w, self.y), (self.x + self.w, self.y + self.h),
                (self.x, self.y + self.h), (self.x, self.y)]

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


@dataclass
class Camera:
    id: str
    name: str
    x: float
    y: float
    # four calibration correspondences: image (u, v in 0-1) -> floor (metres)
    image_points: list[list[float]] = field(default_factory=lambda: [[0, 1], [1, 1], [1, 0.3], [0, 0.3]])
    floor_points: list[list[float]] = field(default_factory=lambda: [[1, 1], [3, 1], [4, 6], [0, 6]])

    def homography(self) -> np.ndarray:
        src = np.asarray(self.image_points, np.float32).reshape(4, 2)
        dst = np.asarray(self.floor_points, np.float32).reshape(4, 2)
        return cv2.getPerspectiveTransform(src, dst)

    def to_floor(self, uv: np.ndarray) -> np.ndarray:
        """Map (N, 2) normalised image points to (N, 2) floor points in metres."""
        pts = np.asarray(uv, np.float32).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2), np.float32)
        return cv2.perspectiveTransform(pts, self.homography()).reshape(-1, 2)

    def view_polygon(self) -> np.ndarray:
        """Floor area covered by the calibrated part of the image (for drawing the field of view)."""
        v_top = min(p[1] for p in self.image_points)
        return self.to_floor(np.array([[0, 1], [1, 1], [1, v_top], [0, v_top], [0, 1]], np.float32))


@dataclass
class FloorPlan:
    name: str
    width_m: float
    height_m: float
    rooms: list[Room]
    cameras: list[Camera]

    @classmethod
    def load(cls, path: str | Path) -> FloorPlan:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d.get("name", "Facility"), float(d.get("width_m", 30)), float(d.get("height_m", 20)),
                   [Room(**r) for r in d.get("rooms", [])], [Camera(**c) for c in d.get("cameras", [])])

    def save(self, path: str | Path) -> None:
        d = {"name": self.name, "width_m": self.width_m, "height_m": self.height_m,
             "rooms": [asdict(r) for r in self.rooms], "cameras": [asdict(c) for c in self.cameras]}
        Path(path).write_text(json.dumps(d, indent=2), encoding="utf-8")

    def room_at(self, x: float, y: float) -> Room | None:
        # smallest room containing the point (corridors are large and drawn underneath)
        hits = [r for r in self.rooms if r.contains(x, y)]
        return min(hits, key=lambda r: r.w * r.h) if hits else None

    def camera(self, camera_id: str | None) -> Camera | None:
        if not self.cameras:
            return None
        return next((c for c in self.cameras if c.id == camera_id), self.cameras[0])

    def project(self, camera: Camera, uv: np.ndarray) -> np.ndarray:
        """Image -> floor, kept inside the camera's own room (a camera cannot see through walls)."""
        xy = camera.to_floor(uv)
        room = self.room_at(camera.x, camera.y)
        if room is not None and len(xy):
            xy[:, 0] = np.clip(xy[:, 0], room.x, room.x + room.w)
            xy[:, 1] = np.clip(xy[:, 1], room.y, room.y + room.h)
        return xy

    def project_zone(self, camera: Camera, polygon_px: list[list[float]], frame_size: tuple[int, int]) -> np.ndarray:
        w, h = frame_size
        uv = np.asarray(polygon_px, np.float32) / np.array([w, h], np.float32)
        return self.project(camera, np.vstack([uv, uv[:1]]))
