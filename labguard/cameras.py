"""Camera registry.

Each camera runs in its own monitor process (``python main.py --camera <id>``) with its own video
source, zones file, live-state folder and video-stream port, so cameras are isolated from each
other and can be started, stopped and restarted independently.

Config (configs/default.yaml or configs/local.yaml)::

    cameras:
      - id: cam1
        name: Chemistry Lab A
        source: 1                    # webcam index, video file or rtsp:// URL
        width: 1280
        height: 720
        zones_file: configs/zones.json
        stream_port: 8765
        enabled: true

Without a ``cameras`` list, a single camera is derived from ``source`` (backwards compatible).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

from labguard.config import AppConfig


@dataclass(frozen=True)
class CameraConfig:
    id: str
    name: str
    source: str | int
    width: int
    height: int
    zones_file: str
    stream_port: int
    enabled: bool = True

    @property
    def source_type(self) -> str:
        s = str(self.source)
        if s.isdigit():
            return "webcam"
        if s.lower().startswith(("rtsp://", "http://", "https://")):
            return "rtsp"
        return "file"

    @property
    def stream_url(self) -> str:
        return f"http://127.0.0.1:{self.stream_port}/stream.mjpg"

    def live_dir(self, root: Path) -> Path:
        return root / "data" / "live" / self.id


def camera_list(cfg: AppConfig) -> list[CameraConfig]:
    raw = cfg.get("cameras") or []
    base_port = int(cfg.get("streaming.port", 8765))
    if not raw:
        raw = [{"id": "cam1", "name": "Camera 1", "source": cfg.get("source.uri", 0),
                "width": cfg.get("source.width", 1280), "height": cfg.get("source.height", 720),
                "zones_file": cfg.get("zones_file", "configs/zones.json")}]
    cams = []
    for i, c in enumerate(raw):
        cid = str(c.get("id") or f"cam{i + 1}").strip()
        cams.append(CameraConfig(
            id=cid,
            name=str(c.get("name") or cid),
            source=int(c["source"]) if str(c.get("source", 0)).isdigit() else str(c.get("source")),
            width=int(c.get("width") or 1280),
            height=int(c.get("height") or 720),
            zones_file=str(c.get("zones_file") or ("configs/zones.json" if i == 0 else f"configs/zones_{cid}.json")),
            stream_port=int(c.get("stream_port") or base_port + i),
            enabled=bool(c.get("enabled", True)),
        ))
    ids = [c.id for c in cams]
    if len(set(ids)) != len(ids):
        raise ValueError(f"camera ids must be unique: {ids}")
    return cams


def get_camera(cfg: AppConfig, camera_id: str | None) -> CameraConfig:
    cams = camera_list(cfg)
    if camera_id is None:
        return cams[0]
    for c in cams:
        if c.id == camera_id:
            return c
    raise KeyError(f"unknown camera {camera_id!r}; configured: {[c.id for c in cams]}")


def apply_camera(cfg: AppConfig, cam: CameraConfig) -> AppConfig:
    """A copy of the config that a monitor process for ``cam`` should use."""
    out = copy.deepcopy(cfg)
    out.raw.setdefault("source", {}).update(
        {"type": cam.source_type, "uri": cam.source, "width": cam.width, "height": cam.height})
    out.raw["zones_file"] = cam.zones_file
    out.raw["live_dir"] = str(cam.live_dir(cfg.root).relative_to(cfg.root)).replace("\\", "/")
    out.raw.setdefault("streaming", {})["port"] = cam.stream_port
    out.raw["camera"] = {"id": cam.id, "name": cam.name}
    return out
