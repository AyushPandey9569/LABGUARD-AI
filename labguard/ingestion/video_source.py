"""Video ingestion for webcam, RTSP and video files.

Live sources (webcam/RTSP) use a background reader thread and a
"latest frame wins" slot, so a slow inference step drops frames instead of
building up lag. File sources are read sequentially and timestamped from
the file's own FPS, which makes evaluation runs reproducible.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FramePacket:
    index: int  # index of the frame in the source (not the processed count)
    ts: float  # seconds: wall clock for live sources, file time for files
    frame: np.ndarray


class VideoSource:
    def __init__(
        self,
        source_type: str,
        uri: str | int,
        width: int | None = None,
        height: int | None = None,
        process_every_n: int = 1,
        reconnect_s: float = 5.0,
    ) -> None:
        self.source_type = source_type
        self.uri = uri
        self.width = width
        self.height = height
        self.every_n = max(1, int(process_every_n))
        self.reconnect_s = reconnect_s
        self.fps: float = 0.0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ open
    def _open(self) -> cv2.VideoCapture:
        if self.source_type == "webcam":
            index = int(self.uri)
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            cap = cv2.VideoCapture(index, backend)
            # MJPG is needed by most USB webcams to deliver 1080p at 30 FPS.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if self.width and self.height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(str(self.uri))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source {self.source_type}:{self.uri}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info("Opened %s:%s at %dx%d @ %.1f FPS", self.source_type, self.uri, w, h, self.fps)
        if self.width and self.height and (w, h) != (self.width, self.height):
            log.warning("Requested %dx%d but camera gives %dx%d", self.width, self.height, w, h)
        return cap

    # ------------------------------------------------------------------ iterate
    def __iter__(self) -> Iterator[FramePacket]:
        if self.source_type == "file":
            yield from self._iter_file()
        else:
            yield from self._iter_live()

    def _iter_file(self) -> Iterator[FramePacket]:
        cap = self._open()
        idx = 0
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % self.every_n == 0:
                    yield FramePacket(idx, idx / self.fps, frame)
                idx += 1
        finally:
            cap.release()

    def _iter_live(self) -> Iterator[FramePacket]:
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        last_index = -self.every_n
        try:
            while not self._stop.is_set():
                with self._lock:
                    pkt = self._latest
                if pkt is None or pkt.index < last_index + self.every_n:
                    time.sleep(0.002)
                    continue
                last_index = pkt.index
                yield pkt
        finally:
            self.stop()

    def _reader(self) -> None:
        idx = 0
        while not self._stop.is_set():
            try:
                cap = self._open()
            except RuntimeError as exc:
                log.error("%s - retrying in %.0f s", exc, self.reconnect_s)
                self._stop.wait(self.reconnect_s)
                continue
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    log.warning("Frame grab failed - reconnecting")
                    break
                with self._lock:
                    self._latest = FramePacket(idx, time.time(), frame)
                idx += 1
            cap.release()
            if not self._stop.is_set():
                self._stop.wait(self.reconnect_s)

    def stop(self) -> None:
        self._stop.set()
