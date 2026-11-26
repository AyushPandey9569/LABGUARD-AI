import time

from labguard.notify.channels import secret, set_secret
from labguard.notify.service import NotificationService, Recipient, format_message
from labguard.storage.db import EventStore


class FakeChannel:
    configured = True

    def __init__(self, name, fail=False):
        self.name, self.fail, self.sent = name, fail, []

    def send(self, address, subject, body):
        if self.fail:
            raise RuntimeError("smtp down")
        self.sent.append((address, subject, body))


def add_event(store, sid, eid, level, score, t, camera="cam1", label="PERSON DOWN"):
    return store.upsert_event(sid, eid, {
        "rule_id": "V8_fall", "label": label, "track_id": 1, "zone_ids": "Z1", "start_ts": t - 3, "confirm_ts": t,
        "status": "ACTIVE", "score": score, "level": level, "peak_score": score, "peak_level": level,
        "explanation": "Person #1 appears to have fallen.", "camera_id": camera})


SETTINGS = {
    "enabled": True,
    "escalation": {"levels": ["HIGH", "CRITICAL"], "tier2_after_min": 5, "tier3_after_min": 15},
    "recipients": [
        {"name": "Supervisor", "role": "Lab supervisor", "tier": 1, "min_level": "MEDIUM", "email": "sup@lab.test"},
        {"name": "Safety Manager", "role": "Safety manager", "tier": 2, "min_level": "HIGH",
         "email": "safety@lab.test", "webhook_url": "https://hooks.example.test/x"},
        {"name": "Director", "tier": 3, "min_level": "CRITICAL", "telegram_chat_id": "42"},
        {"name": "Store keeper", "tier": 1, "min_level": "LOW", "cameras": ["cam2"], "email": "store@lab.test"},
    ],
}


def setup(tmp_path, allow=True):
    store = EventStore(tmp_path / "n.db")
    sid = store.start_session("test", "x", camera_id="cam1")
    chans = {"email": FakeChannel("email"), "telegram": FakeChannel("telegram"), "webhook": FakeChannel("webhook")}
    t0 = time.time()
    svc = NotificationService(store, chans, SETTINGS, allow_network=allow, camera_names={"cam1": "Lab A"},
                              zone_names={"Z1": "Cabinet"}, since_ts=t0 - 1)
    return store, sid, chans, svc, t0


def test_tier1_immediate_and_sent_once(tmp_path):
    store, sid, chans, svc, t0 = setup(tmp_path)
    add_event(store, sid, 1, "CRITICAL", 80, t0)
    assert svc.step(t0) == 1  # supervisor only; store keeper watches cam2
    assert chans["email"].sent[0][0] == "sup@lab.test"
    assert "CRITICAL: Person down - Lab A" in chans["email"].sent[0][1]
    assert svc.step(t0 + 1) == 0  # never twice


def test_escalation_until_reviewed(tmp_path):
    store, sid, chans, svc, t0 = setup(tmp_path)
    eid = add_event(store, sid, 1, "CRITICAL", 80, t0)
    svc.step(t0)
    assert svc.step(t0 + 4 * 60) == 0                    # before 5 min: no escalation
    assert svc.step(t0 + 5 * 60 + 1) == 2                # tier 2: email + webhook
    assert "ESCALATION" in chans["webhook"].sent[0][1] and "not reviewed for 5 minutes" in chans["webhook"].sent[0][2]
    store.set_review(eid, "handled")
    assert svc.step(t0 + 20 * 60) == 0                   # reviewed: tier 3 never told
    assert chans["telegram"].sent == []


def test_tier3_when_still_unreviewed(tmp_path):
    store, sid, chans, svc, t0 = setup(tmp_path)
    add_event(store, sid, 1, "CRITICAL", 80, t0)
    svc.step(t0 + 16 * 60)
    assert chans["telegram"].sent and chans["telegram"].sent[0][0] == "42"


def test_levels_cameras_history_and_master_switch(tmp_path):
    store, sid, chans, svc, t0 = setup(tmp_path)
    add_event(store, sid, 1, "LOW", 10, t0)                              # below everyone on cam1
    add_event(store, sid, 2, "MEDIUM", 30, t0 - 3600)                    # before service start: ignored
    add_event(store, sid, 3, "LOW", 12, t0, camera="cam2")               # store keeper's camera
    svc.step(t0)
    assert [a for a, *_ in chans["email"].sent] == ["store@lab.test"]
    store2, sid2, chans2, off, t1 = setup(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, allow=False)
    add_event(store2, sid2, 9, "CRITICAL", 90, t1)
    assert off.step(t1) == 0 and chans2["email"].sent == []


def test_failed_channel_retried_then_gives_up(tmp_path):
    store, sid, chans, svc, t0 = setup(tmp_path)
    chans["email"].fail = True
    add_event(store, sid, 1, "CRITICAL", 80, t0)
    for i in range(5):
        svc.step(t0 + i)
    log = [n for n in store.notifications() if n["recipient"] == "supervisor"]
    assert len(log) == 1 and log[0]["ok"] == 0 and store.attempts(1, "supervisor", "email", 1) == 1


def test_daily_summary_once(tmp_path):
    store, sid, chans, svc, t0 = setup(tmp_path)
    svc.update_settings({**SETTINGS, "daily_summary": {"enabled": True, "time": "00:00"},
                         "recipients": [{"name": "Manager", "email": "m@lab.test", "daily_summary": True,
                                         "tier": 3, "min_level": "CRITICAL"}]})
    add_event(store, sid, 1, "HIGH", 55, t0, label="NO GOGGLES")
    svc.step(t0)
    summaries = [s for s in chans["email"].sent if "Daily safety summary" in s[1]]
    assert len(summaries) == 1 and "No goggles: 1" in summaries[0][2]
    svc.step(t0 + 60)
    assert len([s for s in chans["email"].sent if "Daily safety summary" in s[1]]) == 1


def test_message_and_secrets(tmp_path, monkeypatch):
    ev = {"id": 7, "label": "NO GOGGLES", "confirm_ts": 1_795_000_000, "start_ts": 1_794_999_990,
          "end_ts": 1_795_000_020, "status": "RESOLVED", "peak_score": 35, "peak_level": "MEDIUM", "track_id": 2,
          "zone_ids": "Z2", "explanation": "Person #2 was not wearing goggles.", "camera_id": "cam1"}
    subject, body = format_message(ev, 1, {"cam1": "Lab A"}, {"Z2": "Bench"}, "http://localhost:8501")
    assert subject == "[LabGuard] MEDIUM: No goggles - Lab A"
    assert "Zone: Bench" in body and "resolved after 30 s" in body and "/incidents (incident 7)" in body
    env = tmp_path / ".env"
    set_secret("LABGUARD_X", "abc", env)
    set_secret("LABGUARD_Y", "1", env)
    set_secret("LABGUARD_X", "new", env)
    assert env.read_text().splitlines() == ["LABGUARD_Y=1", "LABGUARD_X=new"]
    monkeypatch.setenv("LABGUARD_Z", "zz")
    assert secret("LABGUARD_Z") == "zz"
    assert Recipient.from_dict({"name": "A", "cameras": ["", "cam1"]}).cameras == ["cam1"]
