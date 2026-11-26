import json
from pathlib import Path

from evaluation.ablation import run
from evaluation.cache import CachedPerson, ClipCache
from evaluation.event_eval import GTEvent, PredEvent, match, summarize
from labguard.config import PROJECT_ROOT, load_config
from labguard.types import Detection

from conftest import upright_keypoints
import numpy as np


def test_matching_counts_tp_duplicates_fp_fn():
    gts = [GTEvent("c", "V4", 10, 30), GTEvent("c", "V4", 50, 55)]
    preds = [
        PredEvent("c", "V4", 10.5, 11.5, 30),   # TP
        PredEvent("c", "V4", 20.0, 20.0, 21),   # duplicate of the same interval -> FP
        PredEvent("c", "V4", 80.0, 81.0, 82),   # unrelated -> FP
        PredEvent("c", "V1", 10.0, 12.0, 20),   # wrong rule -> FP
    ]
    per_rule = match(preds, gts, tol_s=2)
    v4 = per_rule["V4"]
    assert (v4.tp, v4.fp, v4.duplicates, v4.fn) == (1, 2, 1, 1)
    assert per_rule["V1"].fp == 1
    s = summarize(per_rule, hours=0.5)
    assert s["tp"] == 1 and s["fp"] == 3 and s["false_alarms_per_hour"] == 6.0
    assert abs(s["latency_mean_s"] - 1.5) < 1e-9


def _person(tid, box):
    kps = upright_keypoints(box)
    return CachedPerson(tid, box, 0.9, kps, np.full(17, 0.9, np.float32))


def synthetic_clip() -> ClipCache:
    """60 s at 10 FPS on the example zones (1920x1080).

    - person 1 is inside the restricted cabinet 10-30 s, but missed by the detector every 4th frame
    - person 2 is a one-frame ghost detection inside the cabinet at 45 s
    - person 3 uses a phone 50-56 s OUTSIDE any hazard zone (not a violation)
    """
    frames = []
    cabinet = (1600.0, 300.0, 1800.0, 800.0)
    phone_box = (1150.0, 50.0, 1350.0, 500.0)
    for i in range(600):
        t = i / 10
        persons, dets = [], []
        if 10 <= t < 30 and i % 4 != 0:
            persons.append(_person(1, cabinet))
        if i == 450:
            persons.append(_person(2, cabinet))
        if 50 <= t < 56:
            persons.append(_person(3, phone_box))
            wx, wy = upright_keypoints(phone_box)[9]
            dets.append(Detection("phone", 0.8, (wx - 10, wy - 10, wx + 10, wy + 10)))
        frames.append((t, persons, dets))
    return ClipCache("synthetic.mp4", 10.0, 1920, 1080, frozenset({"phone"}), frames)


def test_ablation_each_layer_removes_its_failure_mode(tmp_path):
    clip = tmp_path / "synthetic.mp4"
    clip.with_suffix(".json").write_text(json.dumps({
        "practical_session": True, "after_hours": False,
        "zones_file": str(PROJECT_ROOT / "configs" / "zones.example.json")}), encoding="utf-8")
    gts = [GTEvent("synthetic.mp4", "V4_restricted_zone", 10, 30)]
    results, _ = run([clip], gts, load_config(), ["A", "B", "C", "D"], tol=2.0,
                     caches={"synthetic.mp4": synthetic_clip()})
    s = {m: results[m][1] for m in results}
    # A: every detector dropout restarts the alert -> many duplicates
    assert s["A"]["duplicates"] == 49  # 50 dropouts in 20 s -> 1 TP + 49 restarts
    # B: tracking merges the flicker, but the ghost and the phone are still alarms
    assert s["B"]["duplicates"] == 0 and s["B"]["fp"] >= 2
    # C: temporal confirmation rejects the one-frame ghost; phone outside hazard still flagged
    assert s["C"]["fp"] == 1 and results["C"][0]["V7_phone_hazard"].fp == 1
    # D: context rules know a phone away from the hazard bench is fine -> perfect
    assert (s["D"]["tp"], s["D"]["fp"], s["D"]["fn"]) == (1, 0, 0)
    assert s["A"]["false_alarms_per_hour"] > s["B"]["false_alarms_per_hour"] > s["C"]["false_alarms_per_hour"] \
        > s["D"]["false_alarms_per_hour"] == 0
    assert s["D"]["latency_mean_s"] >= 1.0  # V4 needs t_confirm_s = 1 s
