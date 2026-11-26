"""Background clip recorder controlled by the LabGuard app (Record Clips page).

The app starts this process, sends commands as small JSON files in data/live/rec_cmds/
(processed in order, then deleted), and reads the preview frame and status it publishes:
    data/live/rec_frame.jpg    latest camera frame with a REC overlay (~10 FPS)
    data/live/rec_status.json  recording?, clip name, elapsed time, violations marked ON

Commands: {"cmd": "start", "scenario": "...", "session": true, "after_hours": false}
          {"cmd": "toggle", "rule": "V1_no_goggles"}   {"cmd": "stop"}   {"cmd": "quit"}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.config import load_config  # noqa: E402
from labguard.recording import ClipSession  # noqa: E402
from labguard.storage.live_state import _atomic_write  # noqa: E402
from tools.record_clips import open_camera  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(cfg.get("source.uri", 1)))
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    live = cfg.path("live_dir") or Path("data/live")
    cmd_dir = live / "rec_cmds"
    cmd_dir.mkdir(parents=True, exist_ok=True)
    for old in cmd_dir.glob("*.json"):
        old.unlink(missing_ok=True)
    frame_path, status_path = live / "rec_frame.jpg", live / "rec_status.json"

    cap = open_camera(args.source, int(cfg.get("source.width", 1280)), int(cfg.get("source.height", 720)))
    if not cap.isOpened():
        _atomic_write(status_path, json.dumps({"running": False, "error": f"Cannot open camera {args.source}",
                                               "updated": time.time()}).encode())
        sys.exit(1)

    rec: ClipSession | None = None
    last_msg = "Ready"
    last_preview = 0.0
    frame = None
    try:
        while True:
            ok, new_frame = cap.read()
            if ok:
                frame = new_frame
                if rec is not None:
                    rec.write(frame)
            else:
                # Keep handling commands even with no frames (camera unplugged, file ended),
                # so a clip can always be stopped and saved.
                last_msg = "No frames from the camera"
                time.sleep(0.05)

            for cmd_file in sorted(cmd_dir.glob("*.json")):
                try:
                    cmd = json.loads(cmd_file.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue  # half-written; try again next frame
                cmd_file.unlink(missing_ok=True)
                c = cmd.get("cmd")
                if c == "start" and frame is None:
                    last_msg = "Cannot start: no camera frames yet"
                elif c == "start" and (rec is None or not rec.recording):
                    rec = ClipSession(str(cmd.get("scenario") or "clip"), args.fps,
                                      bool(cmd.get("session", True)), bool(cmd.get("after_hours", False)))
                    last_msg = f"Recording {rec.start(frame.shape).name}"
                elif c == "toggle" and rec is not None and rec.recording:
                    on = rec.toggle(str(cmd.get("rule")))
                    last_msg = f"{cmd.get('rule')} {'ON' if on else 'OFF'} at {rec.t:.1f}s"
                elif c == "stop" and rec is not None and rec.recording:
                    meta = rec.stop()
                    last_msg = f"Saved {meta['clip']} ({meta['duration_s']}s, {len(meta['ground_truth'])} interval(s))"
                elif c == "quit":
                    if rec is not None and rec.recording:
                        rec.stop()
                    return

            now = time.time()
            if frame is not None and now - last_preview >= 0.1:
                last_preview = now
                vis = frame.copy()
                if rec is not None and rec.recording:
                    cv2.circle(vis, (30, 30), 12, (0, 0, 255), -1)
                    cv2.putText(vis, f"REC {rec.t:5.1f}s", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    for i, rid in enumerate(rec.open_marks):
                        cv2.putText(vis, f"GT ON: {rid}", (20, 80 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    (0, 200, 255), 2)
                h, w = vis.shape[:2]
                vis = cv2.resize(vis, (960, int(h * 960 / w)))
                ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    _atomic_write(frame_path, buf.tobytes())
                _atomic_write(status_path, json.dumps({
                    "running": True,
                    "recording": bool(rec and rec.recording),
                    "clip": rec.path.name if rec and rec.path else None,
                    "t": round(rec.t, 1) if rec else 0.0,
                    "open": list(rec.open_marks) if rec else [],
                    "message": last_msg,
                    "updated": now,
                }).encode())
    finally:
        cap.release()
        _atomic_write(status_path, json.dumps({"running": False, "recording": False, "message": "Recorder stopped",
                                               "updated": time.time()}).encode())


if __name__ == "__main__":
    main()
