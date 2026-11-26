"""LabGuard watchdog: keeps requested cameras running and records health problems.

    python tools/watchdog.py          # started automatically by the app when a camera is started

Every 5 s it restarts camera monitors that the operator started but which have stopped or frozen
(at most 5 automatic restarts per camera per hour). Every cycle it checks each camera's status
and frame rate, free disk space and GPU temperature, and writes problems and recoveries to the
system_events table (shown in the app, and sent to notification recipients who opted in).
Stop it from the app, or by creating data/live/stop_watchdog.flag.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.cameras import camera_list  # noqa: E402
from labguard.config import PROJECT_ROOT, load_config  # noqa: E402
from labguard.health import (IssueTracker, camera_issues, decide_restart, disk_issue, gpu_issue,  # noqa: E402
                             gpu_temperature, read_desired)
from labguard.storage.db import EventStore  # noqa: E402

log = logging.getLogger("watchdog")
LIVE = PROJECT_ROOT / "data" / "live"
DESIRED = LIVE / "desired.json"
STOP = LIVE / "stop_watchdog.flag"
LOGS = PROJECT_ROOT / "data" / "logs"


def monitor_pids(first_camera: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            args = [a.replace("\\", "/") for a in (p.info["cmdline"] or [])]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if not p.info["name"] or "python" not in p.info["name"].lower():
            continue
        if any("streamlit" in a for a in args) or not any(a == "main.py" or a.endswith("/main.py") for a in args):
            continue
        cam = args[args.index("--camera") + 1] if "--camera" in args else first_camera
        out[cam] = p.info["pid"]
    return out


def start_monitor(camera_id: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    logf = open(LOGS / f"monitor_{camera_id}.log", "a", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    subprocess.Popen([sys.executable, "-u", str(PROJECT_ROOT / "main.py"), "--no-show", "--camera", camera_id],
                     cwd=PROJECT_ROOT, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     creationflags=flags)


def read_status(camera_id: str) -> dict:
    try:
        return json.loads((LIVE / camera_id / "status.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    STOP.unlink(missing_ok=True)
    cfg = load_config()
    store = EventStore(cfg.path("storage.db_path") or PROJECT_ROOT / "data" / "labguard.db")
    tracker = IssueTracker()
    restarts: dict[str, list[float]] = {}
    started_at: dict[str, float] = {}
    log.info("Watchdog started")
    while not STOP.exists():
        now = time.time()
        cfg = load_config()
        cams = [c for c in camera_list(cfg) if c.enabled]
        desired = read_desired(DESIRED)
        pids = monitor_pids(camera_list(cfg)[0].id)
        issues = []
        for cam in cams:
            want = desired.get(cam.id, False)
            pid = pids.get(cam.id)
            if pid is not None and cam.id not in started_at:
                try:
                    started_at[cam.id] = psutil.Process(pid).create_time()
                except psutil.NoSuchProcess:
                    pid = None
            status = read_status(cam.id)
            status_age = now - status["updated"] if status.get("updated") else None
            started_age = now - started_at[cam.id] if cam.id in started_at else None
            restart, reason = decide_restart(want, pid is not None, status_age, started_age,
                                             restarts.get(cam.id, []), now)
            if restart:
                if pid is not None:  # frozen: kill before restarting
                    try:
                        psutil.Process(pid).kill()
                    except psutil.NoSuchProcess:
                        pass
                log.warning("Restarting camera %s: %s", cam.id, reason)
                start_monitor(cam.id)
                restarts.setdefault(cam.id, []).append(now)
                started_at[cam.id] = now
                store.add_system_event("camera_restarted", "warning",
                                       f"Camera {cam.name} was restarted automatically ({reason}).", cam.id)
                continue
            if pid is None:
                started_at.pop(cam.id, None)
            issues += camera_issues(cam.id, cam.name, want, pid is not None, status, now, started_age,
                                    min_fps=float(cfg.get("health.min_fps", 5)))
        for extra in (disk_issue(PROJECT_ROOT, float(cfg.get("health.min_free_gb", 5))),
                      gpu_issue(gpu_temperature(), float(cfg.get("health.max_gpu_c", 85)))):
            if extra:
                issues.append(extra)
        appeared, recovered = tracker.update(issues)
        for i in appeared:
            log.warning("%s", i.message)
            store.add_system_event(i.kind, i.severity, i.message, i.camera_id)
        for i in recovered:
            log.info("Recovered: %s", i.key)
            what = {"camera_offline": "camera back online", "low_fps": "frame rate back to normal",
                    "disk_low": "disk space back above the minimum", "gpu_hot": "GPU temperature back to normal"
                    }.get(i.kind, i.kind.replace("_", " ") + " cleared")
            store.add_system_event("recovered", "info", f"Resolved: {what}"
                                   + (f" ({i.camera_id})" if i.camera_id else "") + ".", i.camera_id)
        (LIVE / "health.json").write_text(json.dumps({
            "updated": now, "issues": [i.__dict__ for i in issues],
            "restarts_last_hour": {k: len([t for t in v if now - t < 3600]) for k, v in restarts.items()},
        }), encoding="utf-8")
        for _ in range(10):
            if STOP.exists():
                break
            time.sleep(0.5)
    STOP.unlink(missing_ok=True)
    log.info("Watchdog stopped")


if __name__ == "__main__":
    main()
