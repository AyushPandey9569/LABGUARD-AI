"""Shared helpers for the LabGuard app pages: config/store access, background jobs, small UI bits."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import cv2
import numpy as np
import psutil
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labguard.cameras import CameraConfig, camera_list, get_camera  # noqa: E402
from labguard.config import load_config  # noqa: E402
from labguard.storage.db import EventStore  # noqa: E402
from labguard.storage.live_state import LiveState  # noqa: E402
from labguard.zones import ZoneManager  # noqa: E402

LEVEL_COLORS = {"LOW": "#e0b000", "MEDIUM": "#f08c00", "HIGH": "#d62828", "CRITICAL": "#9d0191"}
_BADGE = {"LOW": "blue", "MEDIUM": "orange", "HIGH": "red", "CRITICAL": "violet"}
LOGS = ROOT / "data" / "logs"


def level_badge(level: str) -> str:
    """Markdown badge for a risk level, e.g. :red-badge[HIGH]."""
    return f":{_BADGE.get(str(level), 'gray')}-badge[{level}]"


def state_badge(on: bool, on_text: str = "Running", off_text: str = "Stopped") -> str:
    return f":green-badge[{on_text}]" if on else f":gray-badge[{off_text}]"


# --------------------------------------------------------------------- design system (HTML components)
TONES = {  # accent, soft background, text
    "blue": ("#2563eb", "#eff6ff", "#1d4ed8"), "green": ("#16a34a", "#ecfdf3", "#15803d"),
    "amber": ("#d97706", "#fffbeb", "#b45309"), "red": ("#dc2626", "#fef2f2", "#b91c1c"),
    "violet": ("#7c3aed", "#f5f3ff", "#6d28d9"), "gray": ("#64748b", "#f1f5f9", "#475569"),
}
LEVEL_TONE = {"LOW": "blue", "MEDIUM": "amber", "HIGH": "red", "CRITICAL": "violet"}


def esc(text: object) -> str:
    import html

    return html.escape(str(text))


def chip(text: str, tone: str = "gray") -> str:
    a, bg, fg = TONES.get(tone, TONES["gray"])
    return f"<span class='lg-chip' style='background:{bg};color:{fg};border-color:{a}33'>{esc(text)}</span>"


def level_chip(level: str) -> str:
    return chip(str(level).capitalize(), LEVEL_TONE.get(str(level), "gray"))


def kpi_cards(items: list[dict]) -> None:
    """Row of KPI cards. Each item: label, value, optional sub (secondary line), tone, help (tooltip)."""
    cards = []
    for it in items:
        a, bg, fg = TONES.get(it.get("tone", "blue"), TONES["blue"])
        sub = f"<div class='lg-kpi-sub'>{esc(it['sub'])}</div>" if it.get("sub") else ""
        tip = f" title='{esc(it['help'])}'" if it.get("help") else ""
        cards.append(f"<div class='lg-kpi' style='border-top:3px solid {a}'{tip}>"
                     f"<div class='lg-kpi-label'>{esc(it['label'])}</div>"
                     f"<div class='lg-kpi-value'>{esc(it['value'])}</div>{sub}</div>")
    st.markdown(f"<div class='lg-kpis' style='grid-template-columns:repeat({len(items)},1fr)'>{''.join(cards)}</div>",
                unsafe_allow_html=True)


def banner(level: str, headline: str, detail: str) -> None:
    tone = {"critical": "red", "warning": "amber", "ok": "green", "idle": "gray"}.get(level, "gray")
    a, bg, fg = TONES[tone]
    st.markdown(f"<div class='lg-banner' style='background:{bg};border-left:4px solid {a}'>"
                f"<span class='lg-dot' style='background:{a}'></span>"
                f"<b style='color:{fg}'>{esc(headline)}</b><span class='lg-banner-detail'>{esc(detail)}</span></div>",
                unsafe_allow_html=True)


def live_video(url: str | None, height: int | None = None) -> bool:
    """Embed the monitor's MJPEG stream. Returns False when no stream is available."""
    if not url:
        return False
    st.markdown(f"<div class='lg-video'><img src='{esc(url)}' alt='Live camera'"
                + (f" style='max-height:{height}px'" if height else "") + "/></div>", unsafe_allow_html=True)
    return True


def page_header(title: str, subtitle: str | None = None) -> None:
    """Title + one-line purpose on the left, live system status and time on the right."""
    m = monitor_status()
    active = len(m.get("active", [])) if m["alive"] else 0
    status = chip("Monitoring", "green") if m["alive"] else chip("Not monitoring", "gray")
    if active:
        status += " " + chip(f"{active} active violation{'s' if active > 1 else ''}", "red")
    sub = f"<div class='lg-sub'>{esc(subtitle)}</div>" if subtitle else ""
    st.markdown(f"<div class='lg-header'><div><h1 class='lg-title'>{esc(title)}</h1>{sub}</div>"
                f"<div class='lg-header-right'>{status}<span class='lg-time'>{datetime.now():%a %d %b, %H:%M}"
                f"</span></div></div>", unsafe_allow_html=True)


APP_CSS = """
<style>
  .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1560px; }
  h1, h2, h3 { letter-spacing: -.015em; }
  /* header */
  .lg-header { display:flex; justify-content:space-between; align-items:flex-end; gap:1rem;
               padding-bottom:.9rem; margin-bottom:1.1rem; border-bottom:1px solid #e2e8f0; }
  .lg-title { font-size:1.65rem !important; font-weight:650 !important; margin:0 !important; padding:0 !important; }
  .lg-sub { color:#64748b; font-size:.92rem; margin-top:.15rem; }
  .lg-header-right { display:flex; align-items:center; gap:.5rem; white-space:nowrap; }
  .lg-time { color:#64748b; font-size:.85rem; margin-left:.35rem; }
  /* chips */
  .lg-chip { display:inline-block; padding:.12rem .55rem; border-radius:999px; font-size:.78rem; font-weight:600;
             border:1px solid; line-height:1.4; }
  /* kpi cards */
  .lg-kpis { display:grid; gap:.9rem; margin:.2rem 0 1.1rem 0; }
  .lg-kpi { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:.85rem 1rem .8rem;
            box-shadow:0 1px 2px rgba(15,23,42,.04), 0 4px 12px rgba(15,23,42,.04); }
  .lg-kpi-label { color:#64748b; font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }
  .lg-kpi-value { color:#0f172a; font-size:1.6rem; font-weight:650; margin-top:.15rem; line-height:1.2; }
  .lg-kpi-sub { color:#64748b; font-size:.8rem; margin-top:.15rem; }
  /* banner */
  .lg-banner { display:flex; align-items:center; gap:.6rem; padding:.8rem 1rem; border-radius:10px;
               margin-bottom:1rem; font-size:.95rem; }
  .lg-banner-detail { color:#334155; }
  .lg-dot { width:.6rem; height:.6rem; border-radius:50%; flex:none; }
  /* live video */
  .lg-video { background:#0b1324; border-radius:12px; overflow:hidden; display:flex; justify-content:center;
              box-shadow:0 4px 16px rgba(15,23,42,.12); }
  .lg-video img { width:100%; height:auto; display:block; }
  /* bordered containers and metrics as cards */
  [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
      background:#fff; box-shadow:0 1px 2px rgba(15,23,42,.04), 0 4px 12px rgba(15,23,42,.04); }
  [data-testid="stMetric"] { background:#fff; }
  [data-testid="stMetricValue"] { font-weight:650; }
  [data-testid="stMetricLabel"] p { font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; color:#64748b; }
  /* sidebar navigation */
  [data-testid="stSidebarNav"] a { border-radius:8px; margin:1px 0; }
  [data-testid="stSidebarNav"] a[aria-current="page"] { background:#1e3a8a !important; }
  [data-testid="stSidebarNavSeparator"] { border-color:#1e293b; }
  /* person and event cards */
  .lg-person { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:.75rem .9rem; margin-bottom:.6rem; }
  .lg-person-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:.35rem; }
  .lg-person-id { font-weight:650; font-size:1rem; }
  .lg-row { color:#475569; font-size:.84rem; margin-top:.25rem; }
  .lg-row b { color:#0f172a; font-weight:600; }
  .lg-event { display:flex; gap:.7rem; padding:.55rem .2rem; border-bottom:1px solid #eef2f7; font-size:.88rem; }
  .lg-event:last-child { border-bottom:none; }
  .lg-event-time { color:#64748b; width:4.6rem; flex:none; font-variant-numeric:tabular-nums; }
  .lg-muted { color:#64748b; }
</style>
"""


# Definitions shown as tooltips and in the "How figures are calculated" panels.
GLOSSARY = {
    "Incident": "A violation that passed temporal verification: it persisted for the rule's confirmation time "
                "and was seen in most recent frames. Single-frame detections never become incidents.",
    "Risk score": "0-100. Severity of the rule x how long it lasted x 1.5 inside a hazard zone x how often the "
                  "same person repeated it in the last hour. Falls are always critical.",
    "Level": "LOW < 25 <= MEDIUM < 50 <= HIGH < 75 <= CRITICAL.",
    "Compliance": "Share of monitored person-time without an active violation: 1 - (person-seconds in violation "
                  "/ person-seconds monitored).",
    "Per person-hour": "Incidents divided by monitored person-hours (people in view x hours). Makes periods "
                       "with different occupancy comparable.",
    "Time to confirm": "From the first frame showing the violation to the alert. The deliberate delay that "
                       "filters out false alarms.",
    "Time to resolve": "How long a violation lasted, from its start until the person was compliant again.",
    "Recurred": "The same person repeated the same violation within the cooldown (60 s) - counted on the "
                "original incident instead of raising a new alert.",
}


def safety_status(active: list[dict], last24: list[dict], monitoring: bool) -> tuple[str, str, str]:
    """Overall posture for the status banner: (level, headline, explanation)."""
    crit_active = [a for a in active if a.get("level") == "CRITICAL"]
    crit_24 = [e for e in last24 if e.get("peak_level") == "CRITICAL" and not e.get("reviewed_ts")]
    high_24 = [e for e in last24 if e.get("peak_level") == "HIGH" and not e.get("reviewed_ts")]
    if crit_active:
        return "critical", "Critical incident in progress", f"{crit_active[0]['rule'].capitalize()} - respond now."
    if active:
        return "warning", "Violations in progress", f"{len(active)} active violation(s) on the live camera."
    if crit_24:
        return "critical", "Critical incident to review", f"{len(crit_24)} critical incident(s) in the last 24 hours " \
                                                         "have not been reviewed."
    if high_24:
        return "warning", "High-risk incidents to review", f"{len(high_24)} high-risk incident(s) in the last 24 " \
                                                           "hours have not been reviewed."
    if not monitoring:
        return "idle", "Not monitoring", "No camera is being watched. Start monitoring on the Live monitor page."
    return "ok", "All clear", "No active violations and nothing awaiting review."


# --------------------------------------------------------------------- resources
def cfg():
    """Config is re-read on every rerun so Settings changes show up immediately."""
    return load_config()


@st.cache_resource
def store() -> EventStore:
    c = load_config()
    return EventStore(c.path("storage.db_path") or ROOT / "data" / "labguard.db")


def cameras() -> list[CameraConfig]:
    return camera_list(cfg())


@st.cache_resource
def _live_state(path: str) -> LiveState:
    return LiveState(path)


def live(camera_id: str | None = None) -> LiveState:
    """Live frame/status/control files of one camera's monitor (first camera by default)."""
    return _live_state(str(get_camera(cfg(), camera_id).live_dir(ROOT)))


def live_dir(camera_id: str | None = None) -> Path:
    return live(camera_id).dir


def zone_names() -> dict[str, str]:
    """Zone id -> name across all cameras' zone files."""
    out: dict[str, str] = {}
    for cam in cameras():
        out.update({z.id: z.name for z in ZoneManager.from_file(ROOT / cam.zones_file).zones})
    return out


def decode(data: bytes | None) -> np.ndarray | None:
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


# --------------------------------------------------------------------- background jobs
# Each job is found by a marker in its command line, so jobs started from a terminal
# (e.g. the training run) are recognised too.
JOBS = {
    "monitor": "main.py",
    # command-line tools that also hold the camera
    "recorder": "record_clips.py",
    "recorder_service": "record_service.py",
    "benchmark": "benchmark_fps.py",
    "notify": "notify_service.py",
}


@st.cache_data(ttl=2, show_spinner=False)
def _python_cmdlines() -> list[tuple[int, list[str]]]:
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["name"] and "python" in p.info["name"].lower() and p.info["cmdline"]:
                out.append((p.info["pid"], [a.replace("\\", "/") for a in p.info["cmdline"]]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def job_pid(job: str) -> int | None:
    marker = JOBS[job]
    for pid, args in _python_cmdlines():
        # match the script argument itself (paths may contain spaces, e.g. "D:/LABGUARD AI/main.py")
        if any(a == marker or a.endswith("/" + marker) for a in args) and not any("streamlit" in a for a in args):
            return pid
    return None


def job_running(job: str) -> bool:
    return job_pid(job) is not None


def job_log(job: str) -> Path:
    return LOGS / f"{job}.log"


def start_job(job: str, args: list[str]) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = open(job_log(job), "w", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, creationflags=flags)
    _python_cmdlines.clear()


def stop_job(job: str, flag: Path | None = None, wait_s: float = 15.0) -> None:
    """Ask nicely through ``flag`` (if the job supports one), then terminate if it does not exit."""
    pid = job_pid(job)
    if pid is None:
        return
    if flag is not None:
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text("stop", encoding="utf-8")
        t0 = time.time()
        while time.time() - t0 < wait_s and psutil.pid_exists(pid):
            time.sleep(0.3)
    if psutil.pid_exists(pid):
        try:
            proc = psutil.Process(pid)
            for child in proc.children(recursive=True):
                child.kill()
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    _python_cmdlines.clear()


def tail(path: Path, n: int = 25) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.split("\r")[-1] for ln in text.splitlines()]
    lines = [ln for ln in lines if ln.strip() and "NativeCommandError" not in ln]
    return "\n".join(lines[-n:])


def job_panel(job: str, title: str, log_path: Path | None = None, lines: int = 20) -> None:
    """Status line + collapsible log for a background job."""
    running = job_running(job)
    path = log_path or job_log(job)
    text = tail(path, lines)
    with st.expander(f"{title}: {'running' if running else 'idle'}", expanded=running,
                     icon=":material/terminal:"):
        st.code(text or "No output yet.", language=None)


# --------------------------------------------------------------------- monitors (one process per camera)
def monitor_pid(camera_id: str) -> int | None:
    first = cameras()[0].id
    for pid, args in _python_cmdlines():
        if any("streamlit" in a for a in args) or not any(a == "main.py" or a.endswith("/main.py") for a in args):
            continue
        cam = args[args.index("--camera") + 1] if "--camera" in args and args.index("--camera") + 1 < len(args) \
            else first
        if cam == camera_id:
            return pid
    return None


def monitor_running(camera_id: str) -> bool:
    return monitor_pid(camera_id) is not None


def start_monitor(camera_id: str, record: bool = True) -> None:
    start_job(f"monitor_{camera_id}", [str(ROOT / "main.py"), "--no-show", "--camera", camera_id]
              + ([] if record else ["--no-record"]))
    if (cfg().get("notifications") or {}).get("enabled") and not job_running("notify"):
        start_notifier()


def start_notifier() -> None:
    start_job("notify", [str(ROOT / "tools" / "notify_service.py")])


def stop_notifier() -> None:
    pid = job_pid("notify")
    if pid is None:
        return
    flag = ROOT / "data" / "live" / "stop_notify.flag"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("stop", encoding="utf-8")
    t0 = time.time()
    while time.time() - t0 < 10 and psutil.pid_exists(pid):
        time.sleep(0.3)
    if psutil.pid_exists(pid):
        psutil.Process(pid).kill()
    _python_cmdlines.clear()


def stop_monitor(camera_id: str, wait_s: float = 20.0) -> None:
    """Stop through the flag file (session saved cleanly), then terminate if it does not exit."""
    pid = monitor_pid(camera_id)
    if pid is None:
        return
    flag = live_dir(camera_id) / "stop_monitor.flag"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("stop", encoding="utf-8")
    t0 = time.time()
    while time.time() - t0 < wait_s and psutil.pid_exists(pid):
        time.sleep(0.3)
    if psutil.pid_exists(pid):
        try:
            psutil.Process(pid).kill()
        except psutil.NoSuchProcess:
            pass
    _python_cmdlines.clear()


def camera_status(camera_id: str) -> dict:
    s = live(camera_id).read_status()
    s["alive"] = monitor_running(camera_id) and bool(s.get("running")) and time.time() - s.get("updated", 0) < 10
    s["camera_id"] = camera_id
    return s


def monitor_status(camera_id: str | None = None) -> dict:
    """One camera's status, or (no id) all cameras combined for headers and the overview."""
    if camera_id is not None:
        return camera_status(camera_id)
    per = [camera_status(c.id) for c in cameras()]
    alive = [s for s in per if s["alive"]]
    active = [dict(a, camera=s.get("camera_name", s["camera_id"])) for s in alive for a in s.get("active", [])]
    return {"alive": bool(alive), "cameras_running": len(alive), "cameras_total": len(per), "active": active,
            "persons": sum(s.get("persons", 0) for s in alive),
            "fps": round(min((s.get("fps", 0) for s in alive), default=0), 1), "per_camera": per}


def camera_busy_reason(camera_id: str | None = None) -> str | None:
    cam = camera_id or cameras()[0].id
    if monitor_running(cam):
        return "monitoring is using this camera"
    if job_running("recorder") or job_running("recorder_service"):
        return "the clip recorder is using the camera"
    if job_running("benchmark"):
        return "the benchmark is using the camera"
    return None


def date_filter(key: str, default_days: int = 7) -> tuple[datetime, datetime]:
    today = datetime.now().date()
    rng = st.date_input("Date range", (today - timedelta(days=default_days - 1), today), key=key)
    if isinstance(rng, (tuple, list)):
        start, end = rng[0], rng[-1]
    else:
        start = end = rng
    return datetime.combine(start, dtime.min), datetime.combine(end, dtime.max)


def grab_camera_frame(source: int | str, width: int, height: int) -> np.ndarray | None:
    if str(source).isdigit():
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(source), backend)
    else:  # RTSP stream or video file
        cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    frame = None
    for _ in range(15):  # let auto-exposure settle
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    return frame
