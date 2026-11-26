import copy
import time
from pathlib import Path

import numpy as np

from labguard.config import load_config
from labguard.evidence.explain import explain
from labguard.evidence.recorder import EvidenceRecorder
from labguard.incidents import IncidentManager
from labguard.pipeline import LabGuardPipeline
from labguard.pose import geometry as geo
from labguard.privacy.blur import blur_faces
from labguard.reasoning.temporal import ViolationEvent
from labguard.reports import analytics as an
from labguard.reports.pdf_report import build_pdf
from labguard.storage.db import EventStore
from labguard.storage.live_state import LiveState
from labguard.types import Detection

from conftest import make_person
from test_rules_pipeline import FakeItems, FakePersons


def tmp_cfg(tmp_path: Path):
    cfg = load_config()
    raw = copy.deepcopy(cfg.raw)
    raw["storage"]["db_path"] = str(tmp_path / "t.db")
    raw["evidence"]["dir"] = str(tmp_path / "evidence")
    raw["evidence"]["clip_pre_s"] = 1
    raw["evidence"]["clip_post_s"] = 1
    raw["live_dir"] = str(tmp_path / "live")
    raw["alerts"]["sound"] = False
    cfg.raw = raw
    return cfg


def test_store_upsert_query_and_purge(tmp_path):
    s = EventStore(tmp_path / "a.db")
    sid = s.start_session("test", "abc")
    now = time.time()
    eid = s.upsert_event(sid, 1, {"rule_id": "V4_restricted_zone", "label": "RESTRICTED ZONE", "track_id": 3,
                                  "zone_ids": "Z1", "start_ts": now - 5, "confirm_ts": now, "status": "ACTIVE",
                                  "peak_level": "LOW", "peak_score": 10})
    assert s.upsert_event(sid, 1, {"status": "RESOLVED", "end_ts": now + 3}) == eid  # same row updated
    rows = s.events(zone_id="Z1")
    assert len(rows) == 1 and rows[0]["status"] == "RESOLVED" and rows[0]["track_id"] == 3
    assert s.events(zone_id="Z2") == []
    s.set_evidence(eid, snapshot_path="snap.jpg")
    s.set_evidence(eid, clip_path="clip.mp4")  # does not wipe the snapshot
    assert s.events()[0]["snapshot_path"] == "snap.jpg" and s.events()[0]["clip_path"] == "clip.mp4"
    assert s.events(reviewed=False)[0]["id"] == eid and s.events(reviewed=True) == []
    s.set_review(eid, "Spoke to the student")
    r = s.events(reviewed=True)[0]
    assert r["reviewed_ts"] is not None and r["review_note"] == "Spoke to the student"
    s.set_review(eid, reviewed=False)
    assert s.events()[0]["reviewed_ts"] is None
    s.replace_samples(eid, [(now, 0.8), (now + 1, 0.9)])
    assert len(s.samples(eid)) == 2
    assert s.purge_older_than(1) == []  # too recent
    with s._conn() as c:
        c.execute("UPDATE events SET confirm_ts = confirm_ts - 5 * 86400")
    assert sorted(s.purge_older_than(1)) == ["clip.mp4", "snap.jpg"]
    assert s.events() == [] and s.samples(eid) == []


def test_blur_changes_only_face_region():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    p = make_person(1, (800, 200, 1000, 800))
    p.regions, p.body_scale = geo.all_regions(p.keypoints, p.kp_conf, p.box, 0.5)
    out = blur_faces(frame, [p])
    diff = np.abs(out.astype(int) - frame.astype(int)).sum(axis=2) > 0
    ys, xs = np.nonzero(diff)
    assert diff.sum() > 500
    assert ys.max() < 320 and xs.min() > 820 and xs.max() < 980  # inside the head area only


def test_blur_falls_back_to_box_top_when_face_hidden():
    frame = np.random.default_rng(1).integers(0, 255, (600, 600, 3), dtype=np.uint8)
    p = make_person(1, (100, 100, 300, 500), hidden=(0, 1, 2, 3, 4))
    out = blur_faces(frame, [p])
    assert not np.array_equal(out[100:170, 100:300], frame[100:170, 100:300])
    assert np.array_equal(out[200:, :], frame[200:, :])


def test_recorder_writes_snapshot_and_clip(tmp_path):
    rec = EvidenceRecorder(tmp_path, pre_s=1, post_s=1, fps=10)
    done = {}
    for i in range(15):
        rec.push(i / 10, np.full((240, 320, 3), i * 10, np.uint8))
    snap = rec.snapshot("evt1", np.zeros((240, 320, 3), np.uint8))
    rec.start_clip(1, "evt1", 1.5, lambda k, p: done.setdefault(k, p))
    for i in range(15, 30):
        rec.push(i / 10, np.full((240, 320, 3), i * 5, np.uint8))
    rec.flush()
    assert Path(snap).exists()
    assert 1 in done and Path(done[1]).stat().st_size > 0


def test_explanation_text():
    ev = ViolationEvent(1, "V1_no_goggles", 4, start_ts=0, confirm_ts=3, confidences=[(1, 0.8), (2, 0.9)],
                        peak_score=35)
    text = explain(ev, ["Workstation B"], now=12)
    assert text.startswith("Person #4 was not wearing safety goggles at Workstation B for 12 s")
    assert "0.85" in text and "35/100" in text


def test_incident_manager_end_to_end(tmp_path, zones):
    cfg = tmp_cfg(tmp_path)
    persons, items = FakePersons(), FakeItems({"goggles", "no_goggles"})
    pl = LabGuardPipeline(cfg, persons, [items], zones=zones)
    pl.after_hours_mode = "off"
    mgr = IncidentManager(cfg, pl, "test", ts_offset=1_700_000_000)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    ts = 0.0
    for i in range(80):  # 8 s: person inside restricted zone with goggles on
        persons.next = [make_person(7, (1600, 300, 1800, 900))]
        items.next = [Detection("goggles", 0.9, (1680, 320, 1720, 345))]
        res = pl.process(frame, ts)
        mgr.on_frame(res, frame, 15.0)
        ts += 0.1
    for i in range(50):  # leaves the zone -> resolves after t_clear
        persons.next = [make_person(7, (1000, 100, 1200, 500))]
        items.next = [Detection("goggles", 0.9, (1080, 120, 1120, 145))]
        mgr.on_frame(pl.process(frame, ts), frame, 15.0)
        ts += 0.1
    mgr.close(pl.shutdown(ts), ts)

    rows = mgr.store.events()
    assert [r["rule_id"] for r in rows] == ["V4_restricted_zone"]
    r = rows[0]
    assert r["status"] == "RESOLVED" and r["end_reason"] == "compliant"
    assert r["confirm_ts"] > 1_700_000_000 and 0 < r["foot_x"] < 1
    assert "restricted zone Cabinet" in r["explanation"]
    assert Path(r["snapshot_path"]).exists() and Path(r["clip_path"]).exists()
    assert len(mgr.store.samples(r["id"])) > 10
    sess = mgr.store.sessions()[0]
    assert sess["end_ts"] is not None and sess["person_seconds"] > 10

    status = LiveState(tmp_path / "live").read_status()
    assert status["running"] is False

    df = an.events_frame(rows)
    k = an.kpis(df, mgr.store.sessions())
    assert k["total"] == 1 and 0 < k["compliance_pct"] < 100
    assert b"RESTRICTED ZONE" in an.to_csv(df)
    pdf = build_pdf(rows, mgr.store.sessions(), {"Z1": "Cabinet"}, (df["confirm_time"].min(),
                                                                     df["confirm_time"].max()))
    assert pdf[:4] == b"%PDF" and len(pdf) > 5000


def test_dashboard_control_changes_pipeline_modes(tmp_path, zones):
    cfg = tmp_cfg(tmp_path)
    persons, items = FakePersons(), FakeItems(set())
    pl = LabGuardPipeline(cfg, persons, [items], zones=zones)
    mgr = IncidentManager(cfg, pl, "test")
    time.sleep(0.02)
    LiveState(tmp_path / "live").write_control({"practical_session": False, "after_hours_mode": "on"})
    mgr.on_frame(pl.process(np.zeros((1080, 1920, 3), np.uint8), 0.0), np.zeros((10, 10, 3), np.uint8), 1.0)
    assert pl.practical_session is False and pl.after_hours_mode == "on"
    mgr.close([], 0.0)
