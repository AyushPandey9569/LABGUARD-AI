"""Polygon zones (restricted / hazard / general).

Polygons are stored at a reference resolution and rescaled automatically if
the camera delivers a different frame size.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from labguard.types import Point

ZONE_TYPES = ("restricted", "hazard", "general", "excluded")  # excluded: ignored (toys, posters, rest areas)


@dataclass
class Zone:
    id: str
    name: str
    type: str
    polygon: np.ndarray  # (N, 2) float32 at the reference size
    scaled: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.type not in ZONE_TYPES:
            raise ValueError(f"Zone {self.id}: unknown type {self.type!r} (use {ZONE_TYPES})")
        self.polygon = np.asarray(self.polygon, dtype=np.float32).reshape(-1, 2)
        self.scaled = self.polygon.copy()

    def contains(self, point: Point) -> bool:
        return cv2.pointPolygonTest(self.scaled.reshape(-1, 1, 2), (float(point[0]), float(point[1])), False) >= 0


class ZoneManager:
    def __init__(self, zones: list[Zone], ref_size: tuple[int, int]) -> None:
        self.zones = zones
        self.ref_size = ref_size
        self.frame_size = ref_size

    @classmethod
    def from_file(cls, path: str | Path | None) -> ZoneManager:
        if path is None or not Path(path).exists():
            return cls([], (1, 1))
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        zones = [Zone(z["id"], z.get("name", z["id"]), z["type"], z["polygon"]) for z in data.get("zones", [])]
        w, h = data.get("frame_size", [1920, 1080])
        return cls(zones, (int(w), int(h)))

    def save(self, path: str | Path, camera_id: str = "cam1") -> None:
        data = {
            "camera_id": camera_id,
            "frame_size": list(self.ref_size),
            "zones": [
                {"id": z.id, "name": z.name, "type": z.type, "polygon": z.polygon.round(1).tolist()}
                for z in self.zones
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def set_frame_size(self, width: int, height: int) -> None:
        if (width, height) == self.frame_size:
            return
        sx, sy = width / self.ref_size[0], height / self.ref_size[1]
        for z in self.zones:
            z.scaled = z.polygon * np.array([sx, sy], dtype=np.float32)
        self.frame_size = (width, height)

    def zones_at(self, point: Point) -> list[Zone]:
        return [z for z in self.zones if z.contains(point)]

    def ids_at(self, point: Point, zone_type: str | None = None) -> set[str]:
        return {z.id for z in self.zones_at(point) if zone_type is None or z.type == zone_type}

    def by_id(self, zone_id: str) -> Zone | None:
        return next((z for z in self.zones if z.id == zone_id), None)

    def ids_of_type(self, zone_type: str) -> set[str]:
        return {z.id for z in self.zones if z.type == zone_type}
