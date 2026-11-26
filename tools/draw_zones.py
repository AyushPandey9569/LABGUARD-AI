"""Draw zone polygons on a frame from your camera and save them to configs/zones.json.

    python tools/draw_zones.py                 # grab a frame from the configured camera
    python tools/draw_zones.py --source 0
    python tools/draw_zones.py --source lab_clip.mp4

Mouse: left-click adds a point, right-click removes the last point.
Keys:  r = finish as RESTRICTED   h = finish as HAZARD   g = finish as GENERAL
       u = undo last zone   s = save and quit   q = quit without saving
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.config import PROJECT_ROOT, load_config  # noqa: E402
from labguard.zones import Zone, ZoneManager  # noqa: E402
from labguard.zones.zone_manager import ZONE_TYPES  # noqa: E402

COLORS = {"restricted": (0, 0, 255), "hazard": (0, 165, 255), "general": (200, 200, 200)}


def grab_frame(source: str, width: int, height: int) -> np.ndarray:
    if source.isdigit():
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(source), backend)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        time.sleep(1.0)  # let auto-exposure settle
        for _ in range(10):
            cap.read()
    else:
        cap = cv2.VideoCapture(source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read a frame from {source}")
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    cfg = load_config()
    ap.add_argument("--source", default=str(cfg.get("source.uri", 0)), help="default: source.uri from config")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "configs" / "zones.json"))
    ap.add_argument("--width", type=int, default=int(cfg.get("source.width", 1280)))
    ap.add_argument("--height", type=int, default=int(cfg.get("source.height", 720)))
    args = ap.parse_args()

    frame = grab_frame(args.source, args.width, args.height)
    h, w = frame.shape[:2]
    zones: list[Zone] = []
    points: list[tuple[int, int]] = []

    # Show at most 1280 px wide; map clicks back to full resolution.
    scale = min(1.0, 1280 / w)

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((int(x / scale), int(y / scale)))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow("zones")
    cv2.setMouseCallback("zones", on_mouse)
    keys = {ord(t[0]): t for t in ZONE_TYPES}

    while True:
        vis = frame.copy()
        for z in zones:
            pts = z.polygon.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, COLORS[z.type], 3)
            cv2.putText(vis, f"{z.id} {z.name} ({z.type})", tuple(pts[0][0]), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        COLORS[z.type], 2)
        for i, p in enumerate(points):
            cv2.circle(vis, p, 6, (0, 255, 0), -1)
            if i:
                cv2.line(vis, points[i - 1], p, (0, 255, 0), 2)
        cv2.putText(vis, "click points | r/h/g finish zone | u undo | s save | q quit", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imshow("zones", cv2.resize(vis, None, fx=scale, fy=scale) if scale < 1 else vis)
        key = cv2.waitKey(30) & 0xFF
        if key in keys and len(points) >= 3:
            zid = f"Z{len(zones) + 1}"
            name = input(f"Name for {zid} ({keys[key]}) [Enter = {zid}]: ").strip() or zid
            zones.append(Zone(zid, name, keys[key], np.array(points, dtype=np.float32)))
            points.clear()
        elif key == ord("u") and zones:
            zones.pop()
        elif key == ord("s"):
            ZoneManager(zones, (w, h)).save(args.out)
            print(f"Saved {len(zones)} zones to {args.out}")
            break
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
