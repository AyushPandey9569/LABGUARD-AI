"""Live MJPEG video stream of the annotated monitor output.

Browsers play ``multipart/x-mixed-replace`` JPEG streams natively in an ``<img>`` tag, so the app
shows the monitor at its full processing frame rate instead of polling a snapshot file. The server
binds to 127.0.0.1 only: the video never leaves this computer. Frames are JPEG-encoded once per
update and only while at least one viewer is connected.
"""

from __future__ import annotations

import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

log = logging.getLogger(__name__)
BOUNDARY = b"labguardframe"


class MJPEGServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765, quality: int = 75, max_width: int = 1280) -> None:
        self.host, self.port = host, port
        self.quality, self.max_width = quality, max_width
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._viewers = 0
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/stream.mjpg"

    def start(self) -> bool:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep the monitor log clean
                pass

            def do_GET(self) -> None:
                if self.path.startswith("/snapshot.jpg"):
                    with server._cond:
                        data = server._jpeg
                    if data is None:
                        self.send_error(503, "no frame yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if not self.path.startswith("/stream.mjpg"):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY.decode()}")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with server._cond:
                    server._viewers += 1
                last = -1
                try:
                    while True:
                        with server._cond:
                            server._cond.wait_for(lambda: server._seq != last, timeout=5.0)
                            data, last = server._jpeg, server._seq
                        if data is None:
                            continue
                        self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass  # viewer closed the page
                finally:
                    with server._cond:
                        server._viewers -= 1

        try:
            self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        except OSError as exc:
            log.warning("Live video stream not started (%s:%d busy?): %s", self.host, self.port, exc)
            return False
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        log.info("Live video stream at %s", self.url)
        return True

    @property
    def viewers(self) -> int:
        return self._viewers

    def update(self, frame: np.ndarray) -> None:
        """Publish a new frame (encoded only if someone is watching, or once for snapshots)."""
        if self._httpd is None or (self._viewers == 0 and self._jpeg is not None and self._seq % 15):
            self._seq += 1
            return
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._cond.notify_all()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def wait_for_frame(url: str, timeout: float = 3.0) -> bool:
    """True once the stream serves a snapshot (used by tests)."""
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url.replace("stream.mjpg", "snapshot.jpg"), timeout=1) as r:
                return r.status == 200
        except OSError:
            time.sleep(0.1)
    return False
