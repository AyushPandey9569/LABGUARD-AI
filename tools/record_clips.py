"""Record evaluation clips and mark ground truth live.

    python tools/record_clips.py --scenario goggles_removed
    python tools/record_clips.py --scenario lone_worker --after-hours
    python tools/record_clips.py --scenario compliant_work --session off

Keys (in the preview window):
    r        start / stop recording a clip
    1 .. 9   toggle a ground-truth violation V1..V9 ON/OFF while recording
             (press when the violation starts, press again when it ends)
    q        quit

Each clip is saved to data/clips/<scenario>_<n>.mp4 with a sidecar <clip>.json holding the
context (practical-session mode, after-hours) and its ground-truth intervals; every interval
is also appended to data/clips/ground_truth.csv (clip, rule_id, start_s, end_s).
Times are frame_index / fps, exactly how the evaluator timestamps video files.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.config import PROJECT_ROOT, load_config  # noqa: E402
from labguard.reasoning.rules import RULE_REGISTRY  # noqa: E402

CLIPS = PROJECT_ROOT / "data" / "clips"
RULES = sorted(RULE_REGISTRY)  # V1_... V9_...
KEYS = {ord(str(i + 1)): rid for i, rid in enumerate(RULES)}


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, help="short name, e.g. goggles_removed")
    ap.add_argument("--source", default=str(cfg.get("source.uri", 1)))
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate written to the file")
    ap.add_argument("--session", choices=["on", "off"], default="on", help="practical-session mode in this clip")
    ap.add_argument("--after-hours", action="store_true", help="clip is recorded 'after hours' (lone-worker rule)")
    args = ap.parse_args()

    CLIPS.mkdir(parents=True, exist_ok=True)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(int(args.source), backend) if args.source.isdigit() else cv2.VideoCapture(args.source)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg.get("source.width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg.get("source.height", 720)))
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.source}")

    writer = None
    clip_path: Path | None = None
    frame_idx = 0
    open_marks: dict[str, float] = {}
    intervals: list[tuple[str, float, float]] = []
    started = 0.0

    def finish_clip() -> None:
        nonlocal writer, clip_path, intervals, open_marks
        assert writer is not None and clip_path is not None
        end_s = frame_idx / args.fps
        for rid, s in open_marks.items():  # close marks still open at the end
            intervals.append((rid, s, end_s))
        writer.release()
        meta = {
            "clip": clip_path.name,
            "scenario": args.scenario,
            "fps": args.fps,
            "frames": frame_idx,
            "duration_s": round(end_s, 2),
            "practical_session": args.session == "on",
            "after_hours": args.after_hours,
            "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ground_truth": [{"rule_id": r, "start_s": round(s, 2), "end_s": round(e, 2)} for r, s, e in intervals],
        }
        clip_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        gt = CLIPS / "ground_truth.csv"
        new = not gt.exists()
        with open(gt, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["clip", "rule_id", "start_s", "end_s"])
            for r, s, e in intervals:
                w.writerow([clip_path.name, r, f"{s:.2f}", f"{e:.2f}"])
        print(f"Saved {clip_path.name}: {end_s:.1f}s, {len(intervals)} ground-truth interval(s)")
        writer, clip_path, intervals, open_marks = None, None, [], {}

    print(__doc__)
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed")
            break
        if writer is not None:
            writer.write(frame)
            frame_idx += 1
        vis = frame.copy()
        if writer is not None:
            t = frame_idx / args.fps
            cv2.circle(vis, (30, 30), 12, (0, 0, 255), -1)
            cv2.putText(vis, f"REC {clip_path.name}  {t:5.1f}s", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2)
            for i, rid in enumerate(open_marks):
                cv2.putText(vis, f"GT ON: {rid}", (20, 80 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        else:
            cv2.putText(vis, f"[{args.scenario}] press r to record", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
        help_line = "  ".join(f"{i + 1}:{r.split('_', 1)[0]}" for i, r in enumerate(RULES))
        cv2.putText(vis, help_line, (20, vis.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("LabGuard clip recorder", vis)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            if writer is not None:
                finish_clip()
            break
        if key == ord("r"):
            if writer is None:
                n = len(list(CLIPS.glob(f"{args.scenario}_*.mp4"))) + 1
                clip_path = CLIPS / f"{args.scenario}_{n:02d}.mp4"
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                frame_idx, started = 0, time.time()
                print(f"Recording {clip_path.name} ...")
            else:
                real_fps = frame_idx / max(time.time() - started, 1e-6)
                if abs(real_fps - args.fps) > 3:
                    print(f"Note: camera delivered {real_fps:.1f} FPS (file says {args.fps}); "
                          f"ground truth uses file time, so it stays consistent with the evaluator.")
                finish_clip()
        if key in KEYS and writer is not None:
            rid, t = KEYS[key], frame_idx / args.fps
            if rid in open_marks:
                intervals.append((rid, open_marks.pop(rid), t))
                print(f"  {rid} OFF at {t:.1f}s")
            else:
                open_marks[rid] = t
                print(f"  {rid} ON  at {t:.1f}s")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
