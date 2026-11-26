import time

import streamlit as st

from common import (ROOT, camera_busy_reason, cfg, job_panel, job_running, level_badge, live, live_dir,
                    monitor_status, page_header, start_job, state_badge, stop_job, store)

page_header("Live monitor", "Real-time detection on the configured camera.")
c = cfg()
status = monitor_status()
running = job_running("monitor")

controls, modes, info = st.columns([2, 3, 3], gap="large")
with controls:
    st.markdown(f"Status &nbsp; {state_badge(status['alive'])}")
    if running:
        if st.button("Stop monitoring", icon=":material/stop:", type="primary", width="stretch"):
            with st.spinner("Stopping and saving the session..."):
                stop_job("monitor", flag=live_dir() / "stop_monitor.flag", wait_s=20)
            st.rerun()
    else:
        busy = camera_busy_reason()
        record = st.checkbox("Store incidents and evidence", value=True)
        if st.button("Start monitoring", icon=":material/play_arrow:", type="primary", width="stretch",
                     disabled=busy is not None):
            start_job("monitor", [str(ROOT / "main.py"), "--no-show"] + ([] if record else ["--no-record"]))
            with st.spinner("Loading models and opening the camera..."):
                time.sleep(8)
            st.rerun()
        if busy:
            st.caption(f"Camera unavailable: {busy}.")
with modes:
    if status["alive"]:
        session_on = st.toggle("Practical session (PPE required)", value=bool(status.get("practical_session", True)))
        options = ["auto", "on", "off"]
        ah = st.segmented_control("After-hours rule", options, default=status.get("after_hours_mode", "auto"),
                                  format_func=lambda o: {"auto": "Schedule", "on": "Always", "off": "Never"}[o])
        if ah and (session_on != status.get("practical_session") or ah != status.get("after_hours_mode")):
            live().write_control({"practical_session": session_on, "after_hours_mode": ah})
            st.toast("Mode updated")
    else:
        st.caption("Session and after-hours controls are available while monitoring.")
with info:
    ppe = c.get("models.ppe.weights")
    st.caption(f"Camera {c.get('source.uri')} at {c.get('source.width')}x{c.get('source.height')}  \n"
               f"PPE model: {ppe or 'not configured (goggles, lab coat and gloves rules are off)'}  \n"
               "Configuration changes apply when monitoring is restarted.")

if "last_seen_event" not in st.session_state:
    st.session_state.last_seen_event = store().latest_event_id()


@st.fragment(run_every=1.0)
def feed() -> None:
    s = monitor_status()
    left, right = st.columns([3, 2], gap="large")
    with left:
        frame = live().read_frame()
        if frame and s["alive"]:
            st.image(frame, width="stretch")
        elif job_running("monitor"):
            st.info("Starting...")
        else:
            st.info("Monitoring is stopped.")
    with right:
        m = st.columns(3, border=True)
        m[0].metric("FPS", s.get("fps", "-") if s["alive"] else "-")
        m[1].metric("People", s.get("persons", "-") if s["alive"] else "-")
        m[2].metric("Active", len(s.get("active", [])) if s["alive"] else "-")
        st.markdown("**Active violations**")
        active = s.get("active", []) if s["alive"] else []
        if not active:
            st.caption("None.")
        for a in active:
            with st.container(border=True):
                st.markdown(f"{level_badge(a['level'])} **{a['rule'].capitalize()}** - person {a['track']}, "
                            f"risk {a['score']}, {a['duration_s']:.0f} s")
                if a.get("detail"):
                    st.caption(a["detail"])
    new = [e for e in store().events(limit=20) if e["id"] > st.session_state.last_seen_event]
    for e in sorted(new, key=lambda e: e["id"]):
        st.toast(f"{e['level']}: {e['label'].capitalize()} (person {e['track_id']})", icon=":material/warning:")
    if new:
        st.session_state.last_seen_event = max(e["id"] for e in new)


feed()
job_panel("monitor", "Monitor process")
