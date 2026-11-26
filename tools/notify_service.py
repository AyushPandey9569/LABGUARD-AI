"""LabGuard notification service: sends alerts, escalations and daily summaries.

    python tools/notify_service.py            # started automatically by the app when notifications are on

Reloads its settings every cycle, so changes made on the app's Notifications page apply without a
restart. Stop it from the app, or by creating data/live/stop_notify.flag.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.cameras import camera_list  # noqa: E402
from labguard.config import PROJECT_ROOT, load_config  # noqa: E402
from labguard.notify.channels import build_channels  # noqa: E402
from labguard.notify.service import NotificationService  # noqa: E402
from labguard.storage.db import EventStore  # noqa: E402
from labguard.zones import ZoneManager  # noqa: E402

log = logging.getLogger("notify")
STOP = PROJECT_ROOT / "data" / "live" / "stop_notify.flag"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    STOP.unlink(missing_ok=True)
    cfg = load_config()
    store = EventStore(cfg.path("storage.db_path") or PROJECT_ROOT / "data" / "labguard.db")
    svc = None
    log.info("Notification service started; only incidents from now on are sent")
    started = time.time()
    while not STOP.exists():
        cfg = load_config()
        settings = cfg.get("notifications") or {}
        cams = camera_list(cfg)
        zones = {z.id: z.name for c in cams for z in ZoneManager.from_file(PROJECT_ROOT / c.zones_file).zones}
        if svc is None:
            svc = NotificationService(store, build_channels(settings), settings,
                                      bool(cfg.get("privacy.allow_network_alerts", False)),
                                      {c.id: c.name for c in cams}, zones, since_ts=started)
        else:
            svc.update_settings(settings)
            svc.channels = build_channels(settings)
            svc.allow_network = bool(cfg.get("privacy.allow_network_alerts", False))
            svc.camera_names, svc.zone_names = {c.id: c.name for c in cams}, zones
        try:
            svc.step()
        except Exception:
            log.exception("Notification cycle failed; retrying")
        for _ in range(10):  # ~5 s, but react to the stop flag quickly
            if STOP.exists():
                break
            time.sleep(0.5)
    STOP.unlink(missing_ok=True)
    log.info("Notification service stopped")


if __name__ == "__main__":
    main()
