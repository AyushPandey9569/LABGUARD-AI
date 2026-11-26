"""Evaluation-clip recording with live ground-truth marking (shared by the CLI recorder and the app).

A clip is saved as data/clips/<scenario>_<nn>.mp4 plus a sidecar <clip>.json (context and
ground-truth intervals); every interval is also appended to data/clips/ground_truth.csv.
Times are frame_index / fps - the same clock the evaluator uses for video files.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from labguard.config import PROJECT_ROOT
from labguard.reasoning.rules import RULE_REGISTRY

CLIPS_DIR = PROJECT_ROOT / "data" / "clips"
RULES = sorted(RULE_REGISTRY)  # V1_no_goggles ... V9_running


@dataclass
class ClipSession:
    scenario: str
    fps: float = 30.0
    practical_session: bool = True
    after_hours: bool = False
    clips_dir: Path = CLIPS_DIR
    path: Path | None = None
    frames: int = 0
    open_marks: dict[str, float] = field(default_factory=dict)
    intervals: list[tuple[str, float, float]] = field(default_factory=list)
    _writer: cv2.VideoWriter | None = None
    _started_wall: float = 0.0

    @property
    def recording(self) -> bool:
        return self._writer is not None

    @property
    def t(self) -> float:
        return self.frames / self.fps

    def start(self, frame_shape: tuple[int, ...]) -> Path:
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        n = len(list(self.clips_dir.glob(f"{self.scenario}_*.mp4"))) + 1
        self.path = self.clips_dir / f"{self.scenario}_{n:02d}.mp4"
        h, w = frame_shape[:2]
        self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self.frames, self.open_marks, self.intervals = 0, {}, []
        self._started_wall = time.time()
        return self.path

    def write(self, frame: np.ndarray) -> None:
        if self._writer is not None:
            self._writer.write(frame)
            self.frames += 1

    def toggle(self, rule_id: str) -> bool:
        """Start or end a ground-truth interval. Returns True if the violation is now ON."""
        if rule_id not in RULE_REGISTRY:
            raise ValueError(f"unknown rule {rule_id}")
        if rule_id in self.open_marks:
            self.intervals.append((rule_id, self.open_marks.pop(rule_id), self.t))
            return False
        self.open_marks[rule_id] = self.t
        return True

    def stop(self) -> dict:
        """Close the clip, write sidecar JSON and ground-truth rows. Returns the clip metadata."""
        assert self._writer is not None and self.path is not None
        end = self.t
        for rid, s in self.open_marks.items():
            self.intervals.append((rid, s, end))
        self._writer.release()
        self._writer = None
        real_fps = self.frames / max(time.time() - self._started_wall, 1e-6)
        meta = {
            "clip": self.path.name,
            "scenario": self.scenario,
            "fps": self.fps,
            "camera_fps": round(real_fps, 1),
            "frames": self.frames,
            "duration_s": round(end, 2),
            "practical_session": self.practical_session,
            "after_hours": self.after_hours,
            "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ground_truth": [{"rule_id": r, "start_s": round(s, 2), "end_s": round(e, 2)}
                             for r, s, e in self.intervals],
        }
        self.path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        gt = self.clips_dir / "ground_truth.csv"
        new = not gt.exists()
        with open(gt, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["clip", "rule_id", "start_s", "end_s"])
            for r, s, e in self.intervals:
                w.writerow([self.path.name, r, f"{s:.2f}", f"{e:.2f}"])
        self.open_marks, self.intervals = {}, []
        return meta


def delete_clip(clip_name: str, clips_dir: Path = CLIPS_DIR) -> None:
    """Remove a clip, its sidecar, its cached detections and its ground-truth rows."""
    clip = clips_dir / clip_name
    for p in (clip, clip.with_suffix(".json")):
        p.unlink(missing_ok=True)
    for cache in (PROJECT_ROOT / "data" / "eval_cache").glob(f"{clip.stem}_*.pkl"):
        cache.unlink(missing_ok=True)
    gt = clips_dir / "ground_truth.csv"
    if gt.exists():
        with open(gt, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        keep = [r for r in rows if not r or r[0] != clip_name]
        with open(gt, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(keep)


def list_clips(clips_dir: Path = CLIPS_DIR) -> list[dict]:
    out = []
    for side in sorted(clips_dir.glob("*.json")):
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if (clips_dir / meta.get("clip", "")).exists():
            out.append(meta)
    return out
