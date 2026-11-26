"""Stop LabGuard completely and cleanly.

    python tools/stop_all.py         (or double-click StopLabGuard.bat)

Order matters: the watchdog stops first (so it does not restart cameras), then every camera saves
its session through its stop flag, then the notification service, then the application server.
Cameras that were running are remembered and resume the next time LabGuard opens.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "data" / "live"


def procs(script: str) -> list[psutil.Process]:
    out = []
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            args = [a.replace("\\", "/") for a in (p.info["cmdline"] or [])]
            if p.info["name"] and "python" in p.info["name"].lower() and any(
                    a.endswith("/" + script) or a == script or a.endswith(script) for a in args):
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def stop(script: str, flags: list[Path], label: str, wait_s: float = 20) -> None:
    ps = procs(script)
    if not ps:
        return
    for f in flags:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("stop", encoding="utf-8")
    _, alive = psutil.wait_procs(ps, timeout=wait_s)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    for f in flags:
        f.unlink(missing_ok=True)
    print(f"Stopped {label} ({len(ps)} process{'es' if len(ps) != 1 else ''})")


def main() -> None:
    stop("watchdog.py", [LIVE / "stop_watchdog.flag"], "watchdog", 10)
    cam_flags = [d / "stop_monitor.flag" for d in LIVE.iterdir() if d.is_dir()] if LIVE.exists() else []
    stop("main.py", cam_flags + [LIVE / "stop_monitor.flag"], "cameras", 25)
    stop("notify_service.py", [LIVE / "stop_notify.flag"], "notification service", 10)
    app = [p for p in procs("streamlit") if any("dashboard" in a for a in p.cmdline())]
    for p in app:
        p.terminate()
    psutil.wait_procs(app, timeout=5)
    if app:
        print("Stopped the application server")
    print("LabGuard stopped.")
    time.sleep(1.5 if sys.stdout.isatty() else 0)


if __name__ == "__main__":
    main()
