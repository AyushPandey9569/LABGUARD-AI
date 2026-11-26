"""LabGuard AI control centre.

    LabGuard.bat                                  # opens it in its own app window
    py -3.12 -m streamlit run dashboard/app.py    # or in the browser at http://localhost:8501

Operator application: live monitoring, incidents, analytics, reports, zones and settings.
Monitoring runs in a separate background process, so the application stays responsive and can be
closed and reopened without interrupting it. Research tooling (clip recording, training,
evaluation) is kept out of the app and runs from the command line (see README).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="LabGuard AI", page_icon=":material/shield:", layout="wide",
                   initial_sidebar_state="expanded")

from common import cfg, monitor_status, zone_names  # noqa: E402

st.markdown(
    """
    <style>
      html, body, [class*="css"], .stMarkdown, .stCaption { font-family: "Segoe UI", Inter, system-ui, sans-serif; }
      [data-testid="stSidebarHeader"] { padding-bottom: 0; }
      .block-container { padding-top: 1.6rem; max-width: 1500px; }
      [data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 600; }
      [data-testid="stMetricLabel"] p { font-size: .8rem; text-transform: uppercase; letter-spacing: .04em; opacity: .75; }
      h2 { font-weight: 650; letter-spacing: -.01em; }
      hr { margin: .6rem 0 1rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

V = "views"
pages = {
    "": [st.Page(f"{V}/overview.py", title="Overview", icon=":material/dashboard:", default=True)],
    "Monitoring": [
        st.Page(f"{V}/live.py", title="Live monitor", icon=":material/videocam:"),
        st.Page(f"{V}/facility_map.py", title="Facility map", icon=":material/map:"),
        st.Page(f"{V}/incidents.py", title="Incidents", icon=":material/report:"),
        st.Page(f"{V}/analytics.py", title="Analytics", icon=":material/insights:"),
        st.Page(f"{V}/reports.py", title="Reports", icon=":material/description:"),
    ],
    "Configuration": [
        st.Page(f"{V}/zones.py", title="Zones", icon=":material/polyline:"),
        st.Page(f"{V}/settings.py", title="Settings", icon=":material/settings:"),
    ],
}

with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:.6rem;margin-bottom:.2rem'>"
        "<svg width='30' height='30' viewBox='0 0 24 24' fill='#3a86ff'><path d='M12 1 3 5v6c0 5.55 3.84 10.74 "
        "9 12 5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z'/></svg>"
        "<div><div style='font-weight:700;font-size:1.15rem;line-height:1.1'>LabGuard AI</div>"
        "<div style='opacity:.65;font-size:.8rem'>Laboratory safety monitoring</div></div></div>",
        unsafe_allow_html=True)
    m = monitor_status()
    st.markdown(f"Monitor &nbsp; {':green-badge[Running]' if m['alive'] else ':gray-badge[Stopped]'}"
                + (f" &nbsp; :red-badge[{len(m['active'])} active]" if m["alive"] and m.get("active") else ""))

    c = cfg()
    with st.expander("System", icon=":material/info:"):
        rules_on = sum(1 for r in c.rules.values() if (r or {}).get("enabled", True))
        st.caption(f"Camera {c.get('source.uri')} · {c.get('source.width')}x{c.get('source.height')}  \n"
                   f"PPE model: {(c.get('models.ppe.weights') or 'none').split('/')[-1]}  \n"
                   f"Zones: {len(zone_names())} · Rules enabled: {rules_on}/9  \n"
                   f"Face blur: {'on' if c.get('privacy.blur_faces') else 'off'} · "
                   f"Retention: {c.get('privacy.retention_days')} days  \n"
                   "Processing is local; no data leaves this computer.")
    st.caption("LabGuard AI 1.0")

st.navigation(pages).run()
