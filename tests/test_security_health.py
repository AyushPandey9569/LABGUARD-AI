import time

import pytest

from labguard.health import IssueTracker, camera_issues, decide_restart, gpu_issue, read_desired, write_desired
from labguard.notify.service import NotificationService
from labguard.security import Accounts, can, hash_password, validate_new_user, verify_password
from labguard.storage.db import EventStore


# ------------------------------------------------------------------ passwords, roles, accounts
def test_password_hash_roundtrip_and_salt():
    h1, h2 = hash_password("Secret123"), hash_password("Secret123")
    assert h1 != h2 and h1.startswith("pbkdf2_sha256$200000$")
    assert verify_password("Secret123", h1) and not verify_password("secret123", h1)
    assert not verify_password("x", "garbage")


def test_role_permissions():
    assert can("viewer", "view") and not can("viewer", "operate") and not can("viewer", "review")
    assert can("operator", "operate") and can("operator", "review") and not can("operator", "configure")
    assert can("admin", "configure") and can("admin", "manage_users") and not can(None, "view")


@pytest.mark.parametrize("user,pw,role,ok", [
    ("ayush", "Secret123", "admin", True), ("A", "Secret123", "admin", False), ("ayush", "short1A", "admin", False),
    ("ayush", "nocapital1", "admin", False), ("ayush", "NoDigitsHere", "admin", False),
    ("ayush", "Secret123", "root", False)])
def test_validation(user, pw, role, ok):
    assert (validate_new_user(user, pw, role) is None) == ok


def test_accounts_login_audit_and_last_admin(tmp_path):
    acc = Accounts(EventStore(tmp_path / "a.db"))
    assert not acc.any_users()
    assert acc.create("Admin", "Secret123", "admin") is None          # username normalised to lowercase
    assert acc.create("admin", "Secret123", "admin") == "That username already exists."
    assert acc.create("op1", "Operate99", "operator", actor="admin") is None
    assert acc.authenticate("admin", "wrong") is None
    assert acc.authenticate("ADMIN", "Secret123")["role"] == "admin"
    assert acc.set_role("admin", "viewer", "admin") == "Cannot remove the last admin."
    assert acc.set_active("admin", False, "admin") == "Cannot disable the last admin."
    assert acc.set_active("op1", False, "admin") is None and acc.authenticate("op1", "Operate99") is None
    actions = [a["action"] for a in acc.store.audit_log()]
    assert {"user_created", "login", "login_failed", "user_disabled"} <= set(actions)


def test_verdicts(tmp_path):
    s = EventStore(tmp_path / "v.db")
    sid = s.start_session("t", "x")
    eid = s.upsert_event(sid, 1, {"rule_id": "V1", "label": "NO GOGGLES", "track_id": 1, "start_ts": 1.0,
                                  "confirm_ts": 2.0, "status": "RESOLVED"})
    s.set_review(eid, "glasses misread", verdict="false_alarm", reviewer="op1")
    r = s.events()[0]
    assert r["verdict"] == "false_alarm" and r["reviewed_by"] == "op1"
    with pytest.raises(ValueError):
        s.set_review(eid, verdict="maybe")


# ------------------------------------------------------------------ watchdog decisions
def test_restart_decisions():
    now = 10_000.0
    assert decide_restart(False, False, None, None, [], now) == (False, "not requested")
    assert decide_restart(True, True, 2.0, 300, [], now) == (False, "healthy")
    assert decide_restart(True, True, None, 10, [], now) == (False, "starting")
    assert decide_restart(True, False, None, None, [], now) == (True, "process stopped")
    assert decide_restart(True, True, 45.0, 300, [], now)[0] is True                      # frozen
    limited = decide_restart(True, False, None, None, [now - 60 * i for i in range(5)], now)
    assert limited[0] is False and "limit" in limited[1]
    assert decide_restart(True, False, None, None, [now - 4000] * 5, now)[0] is True       # old restarts expire


def test_camera_issues_and_tracker():
    now = 1000.0
    healthy = {"running": True, "updated": now - 1, "fps": 20}
    assert camera_issues("c", "Lab", True, True, healthy, now, 300) == []
    assert camera_issues("c", "Lab", False, False, {}, now, None) == []                    # not requested
    off = camera_issues("c", "Lab", True, False, {}, now, None)
    assert off[0].kind == "camera_offline" and off[0].severity == "critical"
    slow = camera_issues("c", "Lab", True, True, {**healthy, "fps": 2}, now, 300)
    assert slow[0].kind == "low_fps"
    assert camera_issues("c", "Lab", True, True, {**healthy, "fps": 0}, now, 10) == []    # still starting
    assert gpu_issue(90).kind == "gpu_hot" and gpu_issue(60) is None and gpu_issue(None) is None
    t = IssueTracker()
    appeared, recovered = t.update(off)
    assert appeared == off and recovered == []
    assert t.update(off) == ([], [])                                                       # reported once
    appeared, recovered = t.update([])
    assert recovered == off


def test_desired_state_file(tmp_path):
    f = tmp_path / "desired.json"
    assert read_desired(f) == {}
    write_desired(f, "cam1", True)
    write_desired(f, "cam2", True)
    write_desired(f, "cam1", False)
    assert read_desired(f) == {"cam1": False, "cam2": True}


def test_system_events_notified_once(tmp_path):
    store = EventStore(tmp_path / "s.db")

    class Ch:
        configured = True
        sent = []

        def send(self, a, s, b):
            self.sent.append((a, s))

    ch = Ch()
    svc = NotificationService(store, {"email": ch}, {"enabled": True, "recipients": [
        {"name": "IT", "email": "it@lab.test", "system_alerts": True, "min_level": "CRITICAL"},
        {"name": "Sup", "email": "sup@lab.test", "min_level": "LOW"}]}, allow_network=True,
        since_ts=time.time() - 5)
    store.add_system_event("camera_offline", "critical", "Camera Lab A is offline.", "cam1")
    store.add_system_event("recovered", "info", "Resolved.", "cam1")
    svc.step()
    svc.step()
    assert ch.sent == [("it@lab.test", "[LabGuard] System CRITICAL: camera offline")]
    assert store.system_events(unnotified=True) == []
