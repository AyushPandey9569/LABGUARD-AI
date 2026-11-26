"""Health checks and restart decisions for the watchdog (pure logic, unit-tested).

* A camera the operator started is "desired". If its monitor process dies, or stops publishing
  status for ``stale_s`` seconds (frozen), the watchdog restarts it - at most ``max_restarts``
  times per hour, so a broken camera does not restart forever.
* Issues (camera offline, low FPS, low disk space, hot GPU) are recorded as system events when
  they appear and a "recovered" event when they clear, so the log shows each episode once.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Issue:
    key: str          # stable identity, e.g. "camera_offline:cam1"
    kind: str
    severity: str     # warning | critical
    message: str
    camera_id: str | None = None


def read_desired(path: Path) -> dict[str, bool]:
    try:
        return {k: bool(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def write_desired(path: Path, camera_id: str, running: bool) -> None:
    d = read_desired(path)
    d[camera_id] = running
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    tmp.replace(path)


def decide_restart(desired: bool, pid_alive: bool, status_age_s: float | None, started_age_s: float | None,
                   restarts: list[float], now: float, stale_s: float = 20, grace_s: float = 60,
                   max_restarts: int = 5) -> tuple[bool, str]:
    """(restart?, reason). ``restarts`` are timestamps of earlier automatic restarts."""
    if not desired:
        return False, "not requested"
    recent = [t for t in restarts if now - t < 3600]
    if pid_alive:
        if started_age_s is not None and started_age_s < grace_s:
            return False, "starting"
        if status_age_s is None or status_age_s <= stale_s:
            return False, "healthy"
        reason = f"frozen (no status for {status_age_s:.0f} s)"
    else:
        reason = "process stopped"
    if len(recent) >= max_restarts:
        return False, f"{reason}; restart limit reached ({max_restarts}/hour)"
    return True, reason


def camera_issues(camera_id: str, name: str, desired: bool, pid_alive: bool, status: dict, now: float,
                  started_age_s: float | None, min_fps: float = 5.0, stale_s: float = 20,
                  grace_s: float = 60) -> list[Issue]:
    if not desired:
        return []
    in_grace = started_age_s is not None and started_age_s < grace_s
    age = now - status.get("updated", 0) if status.get("updated") else None
    if not pid_alive or (not in_grace and (age is None or age > stale_s or not status.get("running"))):
        return [Issue(f"camera_offline:{camera_id}", "camera_offline", "critical",
                      f"Camera {name} is offline - no video is being analysed.", camera_id)]
    fps = float(status.get("fps") or 0)
    if not in_grace and fps < min_fps:
        return [Issue(f"low_fps:{camera_id}", "low_fps", "warning",
                      f"Camera {name} is processing only {fps:.1f} FPS (minimum {min_fps:.0f}); alerts may be "
                      "delayed.", camera_id)]
    return []


def disk_issue(path: Path, min_free_gb: float = 5.0) -> Issue | None:
    free_gb = shutil.disk_usage(path).free / 1e9
    if free_gb < min_free_gb:
        return Issue("disk_low", "disk_low", "critical" if free_gb < 1 else "warning",
                     f"Only {free_gb:.1f} GB free for evidence and the database (minimum {min_free_gb:.0f} GB).")
    return None


def gpu_temperature() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, creationflags=getattr(
                                 subprocess, "CREATE_NO_WINDOW", 0))
        return float(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def gpu_issue(temp_c: float | None, max_c: float = 85.0) -> Issue | None:
    if temp_c is not None and temp_c >= max_c:
        return Issue("gpu_hot", "gpu_hot", "warning", f"GPU temperature {temp_c:.0f} °C (limit {max_c:.0f} °C); "
                     "check laptop cooling.")
    return None


class IssueTracker:
    """Turns the current set of issues into appear / recover transitions."""

    def __init__(self) -> None:
        self.active: dict[str, Issue] = {}

    def update(self, issues: list[Issue]) -> tuple[list[Issue], list[Issue]]:
        now = {i.key: i for i in issues}
        appeared = [i for k, i in now.items() if k not in self.active]
        recovered = [i for k, i in self.active.items() if k not in now]
        self.active = now
        return appeared, recovered
