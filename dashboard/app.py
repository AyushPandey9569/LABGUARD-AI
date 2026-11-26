"""LabGuard AI control centre.

    LabGuard.bat                                  # opens it in its own app window
    py -3.12 -m streamlit run dashboard/app.py    # or in the browser at http://localhost:8501

Operator application: activity, cameras, facility map, incidents, analytics, reports, zones,
notifications and settings. Each camera's monitor runs as its own background process, so the
application stays responsive and can be closed and reopened without interrupting monitoring.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="LabGuard AI", page_icon=":material/shield:", layout="wide",
                   initial_sidebar_state="expanded")

from common import APP_CSS, cfg, monitor_status, zone_names  # noqa: E402

st.markdown(APP_CSS, unsafe_allow_html=True)

V = "views"
pages = {
    "": [
        st.Page(f"{V}/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page(f"{V}/activity.py", title="Activity", icon=":material/monitor_heart:"),
        st.Page(f"{V}/cameras.py", title="Cameras", icon=":material/videocam:"),
        st.Page(f"{V}/facility_map.py", title="Facility map", icon=":material/map:"),
    ],
    "Incidents and insight": [
        st.Page(f"{V}/incidents.py", title="Incidents", icon=":material/report:"),
        st.Page(f"{V}/analytics.py", title="Analytics", icon=":material/insights:"),
        st.Page(f"{V}/reports.py", title="Reports", icon=":material/description:"),
    ],
    "Configuration": [
        st.Page(f"{V}/zones.py", title="Zones", icon=":material/polyline:"),
        st.Page(f"{V}/notifications.py", title="Notifications", icon=":material/notifications:"),
        st.Page(f"{V}/settings.py", title="Settings", icon=":material/settings:"),
    ],
}

with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:.65rem;margin:-.4rem 0 .9rem 0'>"
        "<div style='width:36px;height:36px;border-radius:9px;background:linear-gradient(135deg,#2563eb,#60a5fa);"
        "display:flex;align-items:center;justify-content:center'>"
        "<svg width='22' height='22' viewBox='0 0 24 24' fill='#fff'><path d='M12 1 3 5v6c0 5.55 3.84 10.74 9 12 "
        "5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z'/></svg></div>"
        "<div><div style='font-weight:700;font-size:1.08rem;color:#f1f5f9;line-height:1.15'>LabGuard AI</div>"
        "<div style='font-size:.76rem;color:#94a3b8'>Laboratory safety monitoring</div></div></div>",
        unsafe_allow_html=True)
    m = monitor_status()
    running, total = m["cameras_running"], m["cameras_total"]
    dot = "#22c55e" if running else "#64748b"
    active = len(m["active"])
    st.markdown(
        f"<div style='background:#16213a;border-radius:10px;padding:.6rem .75rem;font-size:.82rem;color:#cbd5e1'>"
        f"<div><span style='display:inline-block;width:.55rem;height:.55rem;border-radius:50%;background:{dot};"
        f"margin-right:.45rem'></span>{running} of {total} camera{'s' if total != 1 else ''} live</div>"
        + (f"<div style='margin-top:.3rem;color:#fca5a5'>{active} active violation{'s' if active != 1 else ''}</div>"
           if active else "<div style='margin-top:.3rem;color:#94a3b8'>No active violations</div>")
        + "</div>", unsafe_allow_html=True)

    c = cfg()
    with st.expander("System", icon=":material/info:"):
        rules_on = sum(1 for r in c.rules.values() if (r or {}).get("enabled", True))
        st.caption(f"PPE model: {(c.get('models.ppe.weights') or 'none').split('/')[-1]}  \n"
                   f"Zones: {len(zone_names())} · Rules enabled: {rules_on}/9  \n"
                   f"Face blur: {'on' if c.get('privacy.blur_faces') else 'off'} · "
                   f"Retention: {c.get('privacy.retention_days')} days  \n"
                   "Video and analysis stay on this computer.")
    st.caption("LabGuard AI 1.1")

st.navigation(pages).run()
