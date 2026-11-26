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
from labguard.health import write_desired  # noqa: E402
from labguard.security import can  # noqa: E402
from labguard.config import load_config  # noqa: E402
from labguard.storage.db import EventStore  # noqa: E402
from labguard.storage.live_state import LiveState  # noqa: E402
from labguard.zones import ZoneManager  # noqa: E402

LEVEL_COLORS = {"LOW": "#e0b000", "MEDIUM": "#f08c00", "HIGH": "#d62828", "CRITICAL": "#9d0191"}
_BADGE = {"LOW": "blue", "MEDIUM": "orange", "HIGH": "red", "CRITICAL": "violet"}
LOGS = ROOT / "data" / "logs"
DESIRED = ROOT / "data" / "live" / "desired.json"


# --------------------------------------------------------------------- current user, permissions, audit
def current_user() -> dict:
    return st.session_state.get("user") or {}


def allowed(permission: str) -> bool:
    return can(current_user().get("role"), permission)


def require(permission: str) -> None:
    """Stop the page with a clear message when the signed-in user lacks ``permission``."""
    if not allowed(permission):
        st.warning("Your role does not have access to this page. Ask an administrator.", icon=":material/lock:")
        st.stop()


def audit(action: str, detail: str = "") -> None:
    store().audit(current_user().get("username"), action, detail)


def health() -> dict:
    """Latest watchdog snapshot plus whether the watchdog is running."""
    try:
        h = json.loads((ROOT / "data" / "live" / "health.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        h = {"issues": []}
    h["watchdog"] = job_running("watchdog")
    h["fresh"] = h["watchdog"] and time.time() - h.get("updated", 0) < 30
    return h


def level_badge(level: str) -> str:
    """Markdown badge for a risk level, e.g. :red-badge[HIGH]."""
    return f":{_BADGE.get(str(level), 'gray')}-badge[{level}]"


def state_badge(on: bool, on_text: str = "Running", off_text: str = "Stopped") -> str:
    return f":green-badge[{on_text}]" if on else f":gray-badge[{off_text}]"


# --------------------------------------------------------------------- design system (HTML components)
# Accent, light-theme background, light-theme text. Dark theme derives translucent backgrounds.
TONES = {
    "blue": ("#3b82f6", "#eff6ff", "#1d4ed8"), "green": ("#22c55e", "#ecfdf3", "#15803d"),
    "amber": ("#f59e0b", "#fffbeb", "#b45309"), "red": ("#ef4444", "#fef2f2", "#b91c1c"),
    "violet": ("#8b5cf6", "#f5f3ff", "#6d28d9"), "gray": ("#94a3b8", "#f1f5f9", "#475569"),
}
DARK_TEXT = {"blue": "#93c5fd", "green": "#86efac", "amber": "#fcd34d", "red": "#fca5a5", "violet": "#c4b5fd",
             "gray": "#cbd5e1"}
LEVEL_TONE = {"LOW": "blue", "MEDIUM": "amber", "HIGH": "red", "CRITICAL": "violet"}

# Outline icons (24x24, stroke = currentColor), in the style of modern icon sets.
ICONS = {
    "camera": "<path d='M3 7h11a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2z'/>"
              "<path d='M16 10.5 22 7v10l-6-3.5'/>",
    "users": "<circle cx='9' cy='8' r='3.2'/><path d='M3 20c0-3.3 2.7-5.2 6-5.2s6 1.9 6 5.2'/>"
             "<circle cx='17.2' cy='9' r='2.4'/><path d='M16.5 14.6c2.6.2 4.5 1.8 4.5 4.4'/>",
    "alert": "<path d='M12 3 2 20h20L12 3z'/><path d='M12 10v4.5'/><path d='M12 17.5h.01'/>",
    "shield": "<path d='M12 2.5 4.5 5.5v5.6c0 4.7 3.2 8.9 7.5 10.4 4.3-1.5 7.5-5.7 7.5-10.4V5.5L12 2.5z'/>"
              "<path d='m8.8 12 2.2 2.2 4.3-4.4'/>",
    "pulse": "<path d='M2 12h4.5l2.5-7 5 14 2.5-7H22'/>",
    "clock": "<circle cx='12' cy='12' r='9'/><path d='M12 7v5l3.2 2'/>",
    "inbox": "<path d='M4 4h16v11H4z'/><path d='M4 15h4.5l1.5 2.5h4l1.5-2.5H20'/>",
    "gauge": "<path d='M4.5 18a9 9 0 1 1 15 0'/><path d='m12 13 4-4.5'/>",
    "bell": "<path d='M6 9a6 6 0 1 1 12 0c0 6 2.5 7.5 2.5 7.5h-17S6 15 6 9z'/><path d='M10 20a2.2 2.2 0 0 0 4 0'/>",
}


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except AttributeError:
        return False


def esc(text: object) -> str:
    import html

    return html.escape(str(text))


def icon(name: str, size: int = 18) -> str:
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
            f"stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>{ICONS.get(name, '')}</svg>")


def _tone(tone: str) -> tuple[str, str, str]:
    a, bg, fg = TONES.get(tone, TONES["gray"])
    if is_dark():
        return a, f"{a}26", DARK_TEXT.get(tone, "#cbd5e1")
    return a, bg, fg


def chip(text: str, tone: str = "gray") -> str:
    a, bg, fg = _tone(tone)
    return f"<span class='lg-chip' style='background:{bg};color:{fg};border-color:{a}40'>{esc(text)}</span>"


def level_chip(level: str) -> str:
    return chip(str(level).capitalize(), LEVEL_TONE.get(str(level), "gray"))


def sparkline(values: list[float], color: str, w: int = 92, h: int = 28) -> str:
    if len(values) < 2 or max(values) == min(values) == 0:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1
    pts = [(i * w / (len(values) - 1), h - 3 - (v - lo) / span * (h - 6)) for i, v in enumerate(values)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"0,{h} " + line + f" {w},{h}"
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' class='lg-spark'>"
            f"<polygon points='{area}' fill='{color}' opacity='.12'/>"
            f"<polyline points='{line}' fill='none' stroke='{color}' stroke-width='1.8' stroke-linejoin='round'/></svg>")


def kpi_cards(items: list[dict]) -> None:
    """KPI cards. Item keys: label, value, sub, tone, help, icon (ICONS key), spark (list of numbers)."""
    cards = []
    for it in items:
        a, bg, fg = _tone(it.get("tone", "blue"))
        sub = f"<div class='lg-kpi-sub'>{esc(it['sub'])}</div>" if it.get("sub") else ""
        tip = f" title='{esc(it['help'])}'" if it.get("help") else ""
        ico = (f"<span class='lg-kpi-icon' style='background:{bg};color:{fg}'>{icon(it['icon'], 16)}</span>"
               if it.get("icon") else "")
        spark = sparkline(it.get("spark") or [], a)
        cards.append(f"<div class='lg-kpi'{tip}><div class='lg-kpi-top'><span class='lg-kpi-label'>{esc(it['label'])}"
                     f"</span>{ico}</div><div class='lg-kpi-row'><div><div class='lg-kpi-value'>{esc(it['value'])}"
                     f"</div>{sub}</div>{spark}</div></div>")
    st.markdown(f"<div class='lg-kpis' style='grid-template-columns:repeat({len(items)},minmax(0,1fr))'>"
                f"{''.join(cards)}</div>", unsafe_allow_html=True)


def banner(level: str, headline: str, detail: str) -> None:
    tone = {"critical": "red", "warning": "amber", "ok": "green", "idle": "gray"}.get(level, "gray")
    a, bg, fg = _tone(tone)
    ico = {"critical": "alert", "warning": "alert", "ok": "shield", "idle": "camera"}.get(level, "shield")
    st.markdown(f"<div class='lg-banner' style='background:{bg};border-color:{a}55'>"
                f"<span style='color:{a};display:flex'>{icon(ico, 20)}</span>"
                f"<b style='color:{fg}'>{esc(headline)}</b><span class='lg-banner-detail'>{esc(detail)}</span></div>",
                unsafe_allow_html=True)


def live_video(url: str | None, height: int | None = None) -> bool:
    """Embed the monitor's MJPEG stream. Returns False when no stream is available."""
    if not url:
        return False
    st.markdown(f"<div class='lg-video'><img src='{esc(url)}' alt='Live camera'"
                + (f" style='max-height:{height}px;object-fit:contain'" if height else "") + "/></div>",
                unsafe_allow_html=True)
    return True


def page_header(title: str, subtitle: str | None = None) -> None:
    """Title + one-line purpose on the left, live system status and time on the right."""
    m = monitor_status()
    active = len(m.get("active", [])) if m["alive"] else 0
    status = chip("Monitoring", "green") if m["alive"] else chip("Not monitoring", "gray")
    if active:
        status += " " + chip(f"{active} active violation{'s' if active > 1 else ''}", "red")
    pending = to_review_count()
    if pending:
        status += " " + chip(f"{pending} to review", "amber")
    sub = f"<div class='lg-sub'>{esc(subtitle)}</div>" if subtitle else ""
    st.markdown(f"<div class='lg-header'><div><h1 class='lg-title'>{esc(title)}</h1>{sub}</div>"
                f"<div class='lg-header-right'>{status}<span class='lg-time'>{datetime.now():%a %d %b, %H:%M}"
                f"</span></div></div>", unsafe_allow_html=True)


@st.cache_data(ttl=5, show_spinner=False)
def to_review_count() -> int:
    """Unreviewed high/critical incidents in the last 7 days (shown in every page header)."""
    since = time.time() - 7 * 86400
    return len(store().events(since=since, levels=["HIGH", "CRITICAL"], reviewed=False))


@st.cache_data(show_spinner=False, max_entries=2000)
def thumbnail(path: str | None, width: int = 168) -> str | None:
    """Small JPEG data URI of an evidence snapshot, for tables."""
    import base64

    if not isinstance(path, str) or not Path(path).exists():
        return None
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    small = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def app_css() -> str:
    dark = is_dark()
    v = {
        "card": "#111a2e" if dark else "#ffffff",
        "border": "#1f2b44" if dark else "#e5e9f0",
        "text": "#e6ebf5" if dark else "#0f172a",
        "muted": "#93a1b8" if dark else "#64748b",
        "row": "#c3ccdb" if dark else "#475569",
        "shadow": "0 1px 2px rgba(0,0,0,.3)" if dark else "0 1px 2px rgba(15,23,42,.04), 0 6px 16px rgba(15,23,42,.05)",
        "event_border": "#1a2540" if dark else "#eef2f7",
    }
    return """
<style>
  :root { --lg-card:%(card)s; --lg-border:%(border)s; --lg-text:%(text)s; --lg-muted:%(muted)s;
          --lg-row:%(row)s; --lg-shadow:%(shadow)s; --lg-event-border:%(event_border)s; }
  .block-container { padding-top: 1.3rem; padding-bottom: 3rem; max-width: 1600px; }
  h1, h2, h3, h4 { letter-spacing: -.015em; }
  .lg-header { display:flex; justify-content:space-between; align-items:flex-end; gap:1rem;
               padding-bottom:.8rem; margin-bottom:1rem; border-bottom:1px solid var(--lg-border); }
  .lg-title { font-size:1.6rem !important; font-weight:650 !important; margin:0 !important; padding:0 !important;
              color:var(--lg-text) !important; }
  .lg-sub { color:var(--lg-muted); font-size:.9rem; margin-top:.15rem; }
  .lg-header-right { display:flex; align-items:center; gap:.45rem; white-space:nowrap; }
  .lg-time { color:var(--lg-muted); font-size:.84rem; margin-left:.35rem; font-variant-numeric:tabular-nums; }
  .lg-chip { display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.76rem; font-weight:600;
             border:1px solid; line-height:1.45; white-space:nowrap; }
  .lg-kpis { display:grid; gap:.85rem; margin:.15rem 0 1.1rem 0; }
  .lg-kpi { background:var(--lg-card); border:1px solid var(--lg-border); border-radius:12px;
            padding:.8rem .95rem .75rem; box-shadow:var(--lg-shadow); min-width:0; }
  .lg-kpi-top { display:flex; justify-content:space-between; align-items:center; }
  .lg-kpi-label { color:var(--lg-muted); font-size:.72rem; font-weight:600; text-transform:uppercase;
                  letter-spacing:.06em; }
  .lg-kpi-icon { width:28px; height:28px; border-radius:8px; display:flex; align-items:center; justify-content:center; }
  .lg-kpi-row { display:flex; justify-content:space-between; align-items:flex-end; gap:.4rem; margin-top:.2rem; }
  .lg-kpi-value { color:var(--lg-text); font-size:1.55rem; font-weight:650; line-height:1.2;
                  font-variant-numeric:tabular-nums; }
  .lg-kpi-sub { color:var(--lg-muted); font-size:.78rem; margin-top:.1rem; }
  .lg-spark { flex:none; }
  .lg-banner { display:flex; align-items:center; gap:.6rem; padding:.75rem 1rem; border-radius:10px;
               margin-bottom:1rem; font-size:.94rem; border:1px solid; }
  .lg-banner-detail { color:var(--lg-row); }
  .lg-video { background:#070c18; border-radius:12px; overflow:hidden; display:flex; justify-content:center;
              align-items:center; box-shadow:0 4px 16px rgba(2,6,23,.18); }
  .lg-video img { width:100%%; height:auto; display:block; }
  [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
      background:var(--lg-card); box-shadow:var(--lg-shadow); }
  [data-testid="stMetric"] { background:var(--lg-card); }
  [data-testid="stMetricValue"] { font-weight:650; font-variant-numeric:tabular-nums; }
  [data-testid="stMetricLabel"] p { font-size:.72rem; text-transform:uppercase; letter-spacing:.06em;
                                    color:var(--lg-muted); }
  [data-testid="stSidebarNav"] a { border-radius:8px; margin:1px 0; }
  [data-testid="stSidebarNav"] a[aria-current="page"] { background:#1e3a8a !important; }
  .lg-person { background:var(--lg-card); border:1px solid var(--lg-border); border-radius:12px;
               padding:.75rem .9rem; margin-bottom:.6rem; box-shadow:var(--lg-shadow); }
  .lg-person-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:.35rem; }
  .lg-person-id { font-weight:650; font-size:1rem; color:var(--lg-text); }
  .lg-row { color:var(--lg-row); font-size:.84rem; margin-top:.25rem; }
  .lg-row b { color:var(--lg-text); font-weight:600; }
  .lg-event { display:flex; gap:.7rem; padding:.55rem .2rem; border-bottom:1px solid var(--lg-event-border);
              font-size:.87rem; color:var(--lg-row); }
  .lg-event:last-child { border-bottom:none; }
  .lg-event-time { color:var(--lg-muted); width:4.6rem; flex:none; font-variant-numeric:tabular-nums; }
  .lg-panel { background:var(--lg-card); border:1px solid var(--lg-border); border-radius:12px;
              padding:.35rem .85rem; box-shadow:var(--lg-shadow); }
  .lg-muted { color:var(--lg-muted); }
</style>
""" % v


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
    "watchdog": "watchdog.py",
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
    write_desired(DESIRED, camera_id, True)  # the watchdog keeps it running from now on
    start_job(f"monitor_{camera_id}", [str(ROOT / "main.py"), "--no-show", "--camera", camera_id]
              + ([] if record else ["--no-record"]))
    audit("camera_started", camera_id)
    if not job_running("watchdog"):
        start_job("watchdog", [str(ROOT / "tools" / "watchdog.py")])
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
    write_desired(DESIRED, camera_id, False)  # first, so the watchdog does not restart it
    audit("camera_stopped", camera_id)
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
