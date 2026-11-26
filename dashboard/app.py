"""LabGuard AI control centre.

    LabGuard.bat                                  # opens it in its own app window
    py -3.12 -m streamlit run dashboard/app.py    # or in the browser at http://localhost:8501

Operator application: activity, cameras, facility map, incidents, analytics, reports, zones,
notifications, users and settings. Sign-in with roles (viewer / operator / admin). Each camera's
monitor runs as its own background process, watched by the watchdog, so the application can be
closed and reopened without interrupting monitoring.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="LabGuard AI", page_icon=":material/shield:", layout="wide",
                   initial_sidebar_state="expanded")

from common import (app_css, audit, cfg, current_user, health, monitor_status, store,  # noqa: E402
                    zone_names)
from labguard.security import Accounts, can  # noqa: E402

st.markdown(app_css(), unsafe_allow_html=True)
accounts = Accounts(store())

LOGO = ("<div style='width:44px;height:44px;border-radius:12px;background:linear-gradient(135deg,#2563eb,#60a5fa);"
        "display:flex;align-items:center;justify-content:center;margin:0 auto .8rem auto'>"
        "<svg width='26' height='26' viewBox='0 0 24 24' fill='#fff'><path d='M12 1 3 5v6c0 5.55 3.84 10.74 9 12 "
        "5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z'/></svg></div>")


def sign_in_screen() -> None:
    _, mid, _ = st.columns([1, 1.1, 1])
    with mid:
        st.markdown("<div style='height:8vh'></div>" + LOGO +
                    "<h2 style='text-align:center;margin:0'>LabGuard AI</h2>"
                    "<p class='lg-muted' style='text-align:center'>Laboratory safety monitoring</p>",
                    unsafe_allow_html=True)
        with st.container(border=True):
            if not accounts.any_users():
                st.markdown("**Create the administrator account**")
                st.caption("First start: this account can add operators and viewers later. Choose your own password "
                           "(at least 8 characters, with a capital letter and a digit).")
                with st.form("setup"):
                    name = st.text_input("Full name")
                    user = st.text_input("Username", placeholder="e.g. ayush")
                    pw = st.text_input("Password", type="password")
                    pw2 = st.text_input("Repeat password", type="password")
                    if st.form_submit_button("Create account", type="primary", width="stretch"):
                        if pw != pw2:
                            st.error("The passwords do not match.")
                        else:
                            problem = accounts.create(user, pw, "admin", name)
                            if problem:
                                st.error(problem)
                            else:
                                st.session_state.user = accounts.authenticate(user, pw)
                                st.rerun()
            else:
                with st.form("login"):
                    user = st.text_input("Username")
                    pw = st.text_input("Password", type="password")
                    if st.form_submit_button("Sign in", type="primary", width="stretch"):
                        u = accounts.authenticate(user, pw)
                        if u is None:
                            st.error("Wrong username or password, or the account is disabled.")
                        else:
                            st.session_state.user = u
                            st.rerun()
        st.caption("Video and analysis stay on this computer.")


if not current_user():
    sign_in_screen()
    st.stop()

role = current_user()["role"]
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
}
if can(role, "configure"):
    pages["Administration"] = [
        st.Page(f"{V}/zones.py", title="Zones", icon=":material/polyline:"),
        st.Page(f"{V}/notifications.py", title="Notifications", icon=":material/notifications:"),
        st.Page(f"{V}/users.py", title="Users and audit", icon=":material/admin_panel_settings:"),
        st.Page(f"{V}/settings.py", title="Settings", icon=":material/settings:"),
    ]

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
    h = health()
    running, total = m["cameras_running"], m["cameras_total"]
    active = len(m["active"])
    issues = h.get("issues", []) if h["fresh"] else []

    def line(color: str, text: str, text_color: str = "#cbd5e1") -> str:
        return (f"<div style='margin-top:.3rem;color:{text_color}'><span style='display:inline-block;width:.5rem;"
                f"height:.5rem;border-radius:50%;background:{color};margin-right:.45rem'></span>{text}</div>")

    st.markdown(
        "<div style='background:#16213a;border-radius:10px;padding:.45rem .75rem .6rem;font-size:.82rem'>"
        + line("#22c55e" if running else "#64748b", f"{running} of {total} camera{'s' if total != 1 else ''} live")
        + (line("#ef4444", f"{active} active violation{'s' if active != 1 else ''}", "#fca5a5") if active
           else line("#22c55e", "No active violations"))
        + (line("#f59e0b", f"{len(issues)} system issue{'s' if len(issues) != 1 else ''}", "#fcd34d") if issues
           else line("#22c55e" if h["fresh"] else "#64748b",
                     "System healthy" if h["fresh"] else "Watchdog off"))
        + "</div>", unsafe_allow_html=True)

    u = current_user()
    st.markdown(f"<div style='margin-top:.8rem;font-size:.82rem;color:#cbd5e1'>Signed in as <b style='color:#f1f5f9'>"
                f"{u.get('display_name') or u['username']}</b><br><span style='color:#94a3b8'>{u['role'].capitalize()}"
                f"</span></div>", unsafe_allow_html=True)
    if st.button("Sign out", icon=":material/logout:", width="stretch"):
        audit("logout")
        st.session_state.pop("user", None)
        st.rerun()
    c = cfg()
    with st.expander("System", icon=":material/info:"):
        rules_on = sum(1 for r in c.rules.values() if (r or {}).get("enabled", True))
        st.caption(f"PPE model: {(c.get('models.ppe.weights') or 'none').split('/')[-1]}  \n"
                   f"Zones: {len(zone_names())} · Rules enabled: {rules_on}/9  \n"
                   f"Face blur: {'on' if c.get('privacy.blur_faces') else 'off'} · "
                   f"Retention: {c.get('privacy.retention_days')} days  \n"
                   "Video and analysis stay on this computer.")
    st.caption("LabGuard AI 1.2")

st.navigation(pages).run()
