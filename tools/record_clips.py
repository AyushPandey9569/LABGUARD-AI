"""Record evaluation clips and mark ground truth live (keyboard version).

The LabGuard app has the same recorder with on-screen buttons (Record Clips page).

    python tools/record_clips.py --scenario goggles_removed
    python tools/record_clips.py --scenario lone_worker --after-hours
    python tools/record_clips.py --scenario compliant_work --session off

Keys (in the preview window):
    r        start / stop recording a clip
    1 .. 9   toggle a ground-truth violation V1..V9 ON/OFF while recording
    q        quit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.config import load_config  # noqa: E402
from labguard.recording import RULES, ClipSession  # noqa: E402

KEYS = {ord(str(i + 1)): rid for i, rid in enumerate(RULES)}


def open_camera(source: str, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(int(source), backend) if source.isdigit() else cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, help="short name, e.g. goggles_removed")
    ap.add_argument("--source", default=str(cfg.get("source.uri", 1)))
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate written to the file")
    ap.add_argument("--session", choices=["on", "off"], default="on", help="practical-session mode in this clip")
    ap.add_argument("--after-hours", action="store_true", help="clip is recorded 'after hours' (lone-worker rule)")
    args = ap.parse_args()

    cap = open_camera(args.source, int(cfg.get("source.width", 1280)), int(cfg.get("source.height", 720)))
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.source}")
    rec = ClipSession(args.scenario, args.fps, args.session == "on", args.after_hours)
    print(__doc__)
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed")
            break
        rec.write(frame)
        vis = frame.copy()
        if rec.recording:
            cv2.circle(vis, (30, 30), 12, (0, 0, 255), -1)
            cv2.putText(vis, f"REC {rec.path.name}  {rec.t:5.1f}s", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2)
            for i, rid in enumerate(rec.open_marks):
                cv2.putText(vis, f"GT ON: {rid}", (20, 80 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        else:
            cv2.putText(vis, f"[{args.scenario}] press r to record", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
        help_line = "  ".join(f"{i + 1}:{r.split('_', 1)[0]}" for i, r in enumerate(RULES))
        cv2.putText(vis, help_line, (20, vis.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("LabGuard clip recorder", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            if rec.recording:
                meta = rec.stop()
                print(f"Saved {meta['clip']}")
            break
        if key == ord("r"):
            if rec.recording:
                meta = rec.stop()
                print(f"Saved {meta['clip']}: {meta['duration_s']}s, {len(meta['ground_truth'])} interval(s)")
            else:
                print(f"Recording {rec.start(frame.shape).name} ...")
        if key in KEYS and rec.recording:
            on = rec.toggle(KEYS[key])
            print(f"  {KEYS[key]} {'ON ' if on else 'OFF'} at {rec.t:.1f}s")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
