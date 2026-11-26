"""Fill the database with a simulated lab session so the dashboard can be demoed without a camera.

    python tools/demo_data.py            # writes to data/labguard.db and data/evidence/
    streamlit run dashboard/app.py

Runs the real pipeline, temporal engine, evidence recorder and database code
on synthetic people (no neural networks), so everything except detection is
exercised exactly as in a live run. Synthetic frames are labelled "SIMULATED".
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from conftest import make_person, upright_keypoints  # noqa: E402

from labguard.config import PROJECT_ROOT, load_config  # noqa: E402
from labguard.zones import ZoneManager  # noqa: E402
from labguard.incidents import IncidentManager  # noqa: E402
from labguard.storage.live_state import LiveState  # noqa: E402
from labguard.pipeline import LabGuardPipeline  # noqa: E402
from labguard.privacy.blur import blur_faces  # noqa: E402
from labguard.types import Detection  # noqa: E402
from labguard.visualization.overlay import render  # noqa: E402


class Scripted:
    def __init__(self) -> None:
        self.persons: list = []
        self.items: list = []

    def track(self, frame):
        return self.persons

    @property
    def canonical_classes(self):
        return frozenset({"goggles", "no_goggles", "lab_coat", "no_lab_coat", "phone", "cup_bottle", "food"})

    def detect(self, frame, person_boxes=None):
        return self.items


def goggles_for(box):
    x1, y1, x2, _ = box
    cx = (x1 + x2) / 2
    w = x2 - x1
    return Detection("goggles", 0.88, (cx - 0.12 * w, y1 + 0.03 * (box[3] - y1), cx + 0.12 * w,
                                        y1 + 0.07 * (box[3] - y1)))


def coat_for(box):
    x1, y1, x2, y2 = box
    return Detection("lab_coat", 0.9, (x1, y1 + 0.18 * (y2 - y1), x2, y1 + 0.6 * (y2 - y1)))


ALL_EVENTS = frozenset({"goggles", "phone", "restricted", "running", "drink", "fall"})


def scene(t: float, on: frozenset[str] = ALL_EVENTS):
    """Return (persons, items) at time t (seconds) of a scripted 3-minute session.

    ``on`` selects which scripted violations happen, so simulated days differ from each other.
    """
    persons, items = [], []
    # Person 1 works at the hazard bench; removes goggles 20-50 s, uses phone 90-110 s.
    b1 = (300.0, 380.0, 520.0, 1000.0)
    persons.append(make_person(1, b1))
    if not ("goggles" in on and 20 <= t < 50):
        items.append(goggles_for(b1))
    items.append(coat_for(b1))
    if "phone" in on and 90 <= t < 110:
        wx, wy = upright_keypoints(b1)[9]
        items.append(Detection("phone", 0.8, (wx - 15, wy - 25, wx + 15, wy + 25)))
    # Person 2 walks over, enters the restricted cabinet 60-75 s, runs 130-134 s.
    x = 1100.0 + (500.0 if "restricted" in on and 60 <= t < 75 else 0.0)
    if "running" in on and 130 <= t < 134:
        x = 1100.0 - (t - 130) * 1000  # 1000 px/s / 600 px tall = 1.7 body-heights/s
    b2 = (x, 250.0, x + 200.0, 850.0)
    persons.append(make_person(2, b2))
    items += [goggles_for(b2), coat_for(b2)]
    # Person 3 drinks from a bottle 140-150 s, no lab coat throughout.
    if t >= 120:
        b3 = (800.0, 300.0, 980.0, 860.0)
        drinking = "drink" in on and 140 <= t < 150
        kps3 = upright_keypoints(b3)
        cx = (b3[0] + b3[2]) / 2
        if drinking:
            kps3[10] = (cx + 5, b3[1] + 85)  # hand raised, holding the bottle at the mouth
        persons.append(make_person(3, b3, kps=kps3))
        items.append(goggles_for(b3))
        if drinking:
            items.append(Detection("cup_bottle", 0.75, (cx - 12, b3[1] + 30, cx + 12, b3[1] + 80)))
    # Person 1 collapses at 160 s.
    if "fall" in on and t >= 160:
        up = upright_keypoints((0, 0, 220, 620))
        kps = np.stack([up[:, 1] + 300, up[:, 0] + 780], axis=1).astype(np.float32)
        persons[0] = make_person(1, (300.0, 780.0, 920.0, 1000.0), kps=kps)
        nx, ny = kps[0]
        sx = (kps[5][0] + kps[11][0]) / 2
        items = [i for i in items if not (b1[0] <= i.box[0] <= b1[2])]  # drop the upright-pose PPE
        items += [Detection("goggles", 0.7, (nx - 15, ny - 15, nx + 15, ny + 15)),
                  Detection("lab_coat", 0.8, (sx - 80, 800.0, sx + 80, 990.0))]
    return persons, items


def simulate_session(cfg, start_wall: float, on: frozenset[str], label: str) -> tuple[int, int]:
    src = Scripted()
    # The scripted scenes are laid out for the example zones, not your own camera's zones.
    zones = ZoneManager.from_file(PROJECT_ROOT / "configs" / "zones.example.json")
    pipeline = LabGuardPipeline(cfg, src, [src], zones=zones)
    pipeline.after_hours_mode = "off"
    labels = {r.rule_id: r.label for r in pipeline.rules}
    # Own live folder: the simulation must never replace the real monitor's live view in the app.
    mgr = IncidentManager(cfg, pipeline, label, ts_offset=start_wall,
                          live=LiveState(PROJECT_ROOT / "data" / "live_demo"), close_dangling=False)
    mgr.notifier.sound = False
    bg = np.full((1080, 1920, 3), 55, np.uint8)
    cv2.putText(bg, "SIMULATED DEMO DATA", (650, 540), cv2.FONT_HERSHEY_SIMPLEX, 2, (90, 90, 90), 4)
    fps = 10
    ts = 0.0
    for _ in range(180 * fps):
        src.persons, src.items = scene(ts, on)
        result = pipeline.process(bg, ts)
        frame = bg.copy()
        for p in result.persons:
            x1, y1, x2, y2 = (int(v) for v in p.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (150, 150, 150), -1)
        base = blur_faces(frame, result.persons) if cfg.get("privacy.blur_faces", False) else frame
        vis = render(base, result, pipeline.zones, labels, 15.0, True)
        mgr.on_frame(result, vis, 15.0)
        ts += 1 / fps
    # Then 20 minutes of normal, compliant work (two people wearing PPE). Real sessions are mostly
    # compliant; without this, compliance and incident-rate figures would be unrealistically poor.
    # Simulated at 1 FPS to keep generation fast - the temporal engine works on timestamps.
    for _ in range(20 * 60):
        src.persons, src.items = scene(100.0, frozenset())
        result = pipeline.process(bg, ts)
        mgr.on_frame(result, render(bg, result, pipeline.zones, labels, 1.0, True), 1.0)
        ts += 1.0
    mgr.close(pipeline.shutdown(ts), ts)
    n = len(mgr.store.events(since=start_wall - 1, until=start_wall + ts + 1))
    return mgr.session_id, n


def main() -> None:
    import argparse
    import random
    from datetime import datetime, timedelta

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=1, help="simulate one session per day for the last N days")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = load_config()
    rng = random.Random(args.seed)
    today = datetime.now().replace(minute=0, second=0, microsecond=0)
    for d in range(args.days - 1, -1, -1):
        if d == 0:
            start = time.time() - 1500  # scripted 3 min + 20 min compliant, ending now
        else:
            start = (today - timedelta(days=d)).replace(hour=rng.randint(9, 16), minute=rng.randint(0, 50)).timestamp()
        # most violations are common, falls are rare
        on = frozenset(e for e in ALL_EVENTS if rng.random() < (0.15 if e == "fall" else 0.6)) if d else ALL_EVENTS
        sid, n = simulate_session(cfg, start, on, "simulated demo")
        print(f"  {datetime.fromtimestamp(start):%a %d %b %H:%M}  session {sid}: {n} incidents  ({', '.join(sorted(on))})")


if __name__ == "__main__":
    main()
