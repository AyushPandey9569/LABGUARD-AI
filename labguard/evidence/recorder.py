"""Evidence capture: snapshot at confirmation + a clip from clip_pre_s before to clip_post_s after.

Frames are kept JPEG-encoded in a ring buffer: 5 s of 1080p raw frames would
take ~900 MB, JPEG takes ~10-20 MB. Clips are written on a background thread
so the monitoring loop never waits on disk.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# All browser-playable except the last resort. Measured on a 10 s 1280x720 clip:
# VP8/WebM ~0.3 MB; H.264 via Windows Media Foundation ~10 MB (fixed bitrate, quality ignored).
CODECS = (("VP80", ".webm"), ("avc1", ".mp4"), ("mp4v", ".mp4"))


@dataclass
class _ClipJob:
    event_key: int
    path_stem: Path
    end_ts: float
    frames: list[tuple[float, bytes]] = field(default_factory=list)
    on_done: Callable[[int, str], None] | None = None


class EvidenceRecorder:
    def __init__(self, directory: str | Path, pre_s: float = 5.0, post_s: float = 5.0, fps: float = 10.0,
                 max_width: int = 1280, jpeg_quality: int = 85) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pre_s = pre_s
        self.post_s = post_s
        self.fps = fps
        self.max_width = max_width
        self.quality = jpeg_quality
        self._ring: deque[tuple[float, bytes]] = deque()
        self._last_push = -1e9
        self._jobs: list[_ClipJob] = []
        self._queue: queue.Queue[_ClipJob | None] = queue.Queue()
        self._writer = threading.Thread(target=self._write_loop, daemon=True)
        self._writer.start()
        self._codec: tuple[str, str] | None = None

    # ------------------------------------------------------------------ per frame
    def _encode(self, frame: np.ndarray) -> bytes | None:
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return buf.tobytes() if ok else None

    def push(self, ts: float, frame: np.ndarray) -> None:
        """Add an (already anonymised, annotated) frame. Rate-limited to ``fps``."""
        if ts - self._last_push < 1.0 / self.fps - 1e-6:
            return
        self._last_push = ts
        data = self._encode(frame)
        if data is None:
            return
        self._ring.append((ts, data))
        while self._ring and ts - self._ring[0][0] > self.pre_s:
            self._ring.popleft()
        still_open = []
        for job in self._jobs:
            job.frames.append((ts, data))
            if ts >= job.end_ts:
                self._queue.put(job)
            else:
                still_open.append(job)
        self._jobs = still_open

    # ------------------------------------------------------------------ per event
    def snapshot(self, stem: str, frame: np.ndarray) -> str | None:
        path = self.dir / f"{stem}.jpg"
        data = self._encode(frame)
        if data is None:
            return None
        path.write_bytes(data)
        return str(path)

    def start_clip(self, event_key: int, stem: str, ts: float, on_done: Callable[[int, str], None]) -> None:
        job = _ClipJob(event_key, self.dir / stem, ts + self.post_s, list(self._ring), on_done)
        self._jobs.append(job)

    def flush(self, timeout: float = 10.0) -> None:
        """Write unfinished clips with what they have and wait for the writer."""
        for job in self._jobs:
            self._queue.put(job)
        self._jobs = []
        self._queue.put(None)
        self._writer.join(timeout)

    # ------------------------------------------------------------------ writer thread
    def _write_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            try:
                path = self._write_clip(job)
                if path and job.on_done:
                    job.on_done(job.event_key, path)
            except Exception:  # never let a bad clip kill the writer
                log.exception("Failed to write clip %s", job.path_stem)

    def _open_writer(self, stem: Path, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path] | None:
        codecs = [self._codec] if self._codec else list(CODECS)
        for fourcc, ext in codecs:
            path = stem.with_suffix(ext)
            if fourcc == "avc1" and sys.platform == "win32":
                # Windows Media Foundation has a built-in H.264 encoder; OpenCV's FFmpeg build
                # usually lacks a working openh264 and only logs errors before falling back.
                vw = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*fourcc), self.fps, size)
            else:
                # FFmpeg warns that 'VP80' is not the WebM tag, then picks VP8 anyway - hide the noise.
                old = cv2.utils.logging.getLogLevel()
                cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
                try:
                    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), self.fps, size)
                finally:
                    cv2.utils.logging.setLogLevel(old)
            if vw.isOpened():
                if self._codec is None:
                    log.info("Evidence clips use codec %s (%s)", fourcc, ext)
                self._codec = (fourcc, ext)
                return vw, path
            vw.release()
        log.error("No working video codec for evidence clips")
        return None

    def _write_clip(self, job: _ClipJob) -> str | None:
        if not job.frames:
            return None
        first = cv2.imdecode(np.frombuffer(job.frames[0][1], np.uint8), cv2.IMREAD_COLOR)
        h, w = first.shape[:2]
        opened = self._open_writer(job.path_stem, (w, h))
        if opened is None:
            return None
        vw, path = opened
        for _, data in job.frames:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            vw.write(img)
        vw.release()
        return str(path)
