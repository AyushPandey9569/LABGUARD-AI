"""File-based link between the monitor process and the dashboard.

monitor -> dashboard: data/live/frame.jpg (latest blurred, annotated frame)
                      data/live/status.json (FPS, modes, active violations)
dashboard -> monitor: data/live/control.json (practical-session / after-hours modes)

Files are written atomically (write temp + os.replace) so the reader never
sees half a file. Keeping the processes apart means a dashboard crash or
reload never interrupts monitoring.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    for _ in range(5):  # Windows: the reader may briefly hold the file open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.01)


class LiveState:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frame_path = self.dir / "frame.jpg"
        self.status_path = self.dir / "status.json"
        self.control_path = self.dir / "control.json"
        self._last_frame_write = 0.0
        self._control_mtime = 0.0

    # ------------------------------------------------------------------ monitor side
    def publish(self, frame: np.ndarray, status: dict[str, Any], max_fps: float = 5.0, max_width: int = 1280) -> None:
        now = time.time()
        if now - self._last_frame_write < 1.0 / max_fps:
            return
        self._last_frame_write = now
        h, w = frame.shape[:2]
        if w > max_width:
            frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            _atomic_write(self.frame_path, buf.tobytes())
        _atomic_write(self.status_path, json.dumps({**status, "updated": now}).encode("utf-8"))

    def read_control(self) -> dict[str, Any] | None:
        """Return the control dict if it changed since the last call, else None."""
        try:
            mtime = self.control_path.stat().st_mtime
        except FileNotFoundError:
            return None
        if mtime <= self._control_mtime:
            return None
        self._control_mtime = mtime
        try:
            return json.loads(self.control_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def mark_stopped(self) -> None:
        try:
            status = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            status = {}
        status.update(running=False, active=[], updated=time.time())
        _atomic_write(self.status_path, json.dumps(status).encode("utf-8"))

    # ------------------------------------------------------------------ dashboard side
    def read_status(self) -> dict[str, Any]:
        try:
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {}

    def read_frame(self) -> bytes | None:
        try:
            return self.frame_path.read_bytes()
        except (FileNotFoundError, OSError):
            return None

    def write_control(self, control: dict[str, Any]) -> None:
        _atomic_write(self.control_path, json.dumps(control).encode("utf-8"))
