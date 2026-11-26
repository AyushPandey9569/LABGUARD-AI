import time

import streamlit as st

from common import (allowed, camera_busy_reason, camera_status, cameras, chip, esc, live, live_video, monitor_running,
                    page_header, start_monitor, stop_monitor, tail, LOGS)

page_header("Cameras", "Live video and real-time analysis for every camera. Add cameras on the Settings page.")
cams = cameras()

# ------------------------------------------------------------------ fleet controls
running = [c for c in cams if monitor_running(c.id)]
bar = st.columns([2, 2, 2, 4], vertical_alignment="center")
layout = bar[0].segmented_control("Layout", ["1", "2", "3"], default="2" if len(cams) > 1 else "1",
                                  label_visibility="collapsed", format_func=lambda n: f"{n} per row")
can_operate = allowed("operate")
if bar[1].button("Start all", icon=":material/play_arrow:", width="stretch",
                 disabled=not can_operate or len(running) == len([c for c in cams if c.enabled])):
    for c in cams:
        if c.enabled and not monitor_running(c.id):
            start_monitor(c.id)
    with st.spinner("Starting cameras..."):
        time.sleep(8)
    st.rerun()
if bar[2].button("Stop all", icon=":material/stop:", width="stretch", disabled=not running or not can_operate):
    with st.spinner("Stopping and saving sessions..."):
        for c in running:
            stop_monitor(c.id)
    st.rerun()
bar[3].caption(f"{len(running)} of {len(cams)} camera(s) live. Each camera runs as its own process, so one camera "
               "failing never stops the others.")

# ------------------------------------------------------------------ camera tiles
per_row = int(layout or 1)


@st.fragment(run_every=2.0)
def tile(cam) -> None:
        with st.container(border=True):
            s = camera_status(cam.id)
            is_running = monitor_running(cam.id)
            state = chip("Live", "green") if s["alive"] else (chip("Starting", "amber") if is_running
                                                             else chip("Offline", "gray"))
            n_active = len(s.get("active", [])) if s["alive"] else 0
            alert = (" " + chip(f"{n_active} active", "red")) if n_active else ""
            st.markdown(f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                        f"<div><b style='font-size:1.02rem'>{esc(cam.name)}</b> "
                        f"<span class='lg-muted' style='font-size:.8rem'>{esc(cam.id)} · {esc(cam.source)}</span>"
                        f"</div><div>{state}{alert}</div></div>", unsafe_allow_html=True)
            if s["alive"]:
                live_video(s.get("stream_url") or cam.stream_url)
                st.markdown(
                    f"<div class='lg-row'>FPS <b>{s.get('fps', '-')}</b> &nbsp;·&nbsp; People <b>"
                    f"{s.get('persons', 0)}</b> &nbsp;·&nbsp; Session incidents <b>{s.get('session_incidents', 0)}"
                    f"</b> &nbsp;·&nbsp; Mode <b>{'practical session' if s.get('practical_session') else 'normal'}"
                    f"</b></div>", unsafe_allow_html=True)
                for a in s.get("active", [])[:3]:
                    lvl = {"LOW": "blue", "MEDIUM": "amber", "HIGH": "red", "CRITICAL": "violet"}[a["level"]]
                    st.markdown(f"<div class='lg-row'>{chip(a['level'].capitalize(), lvl)} <b>"
                                f"{esc(a['rule'].capitalize())}</b> person {esc(a['track'])}, "
                                f"{a['duration_s']:.0f} s</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='lg-video' style='height:220px;align-items:center;color:#64748b'>"
                            + ("Starting camera..." if is_running else "Camera offline") + "</div>",
                            unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            if is_running:
                if c1.button("Stop", key=f"stop_{cam.id}", icon=":material/stop:", width="stretch",
                             disabled=not allowed("operate")):
                    with st.spinner(f"Stopping {cam.name}..."):
                        stop_monitor(cam.id)
                    st.rerun(scope="app")
                if s["alive"]:
                    on = c2.toggle("Practical session", value=bool(s.get("practical_session", True)),
                                   key=f"ps_{cam.id}", help="Goggles and lab coats required while on")
                    if on != s.get("practical_session"):
                        live(cam.id).write_control({"practical_session": on,
                                                    "after_hours_mode": s.get("after_hours_mode", "auto")})
            else:
                busy = camera_busy_reason(cam.id)
                if c1.button("Start", key=f"start_{cam.id}", icon=":material/play_arrow:", type="primary",
                             width="stretch", disabled=busy is not None or not cam.enabled):
                    start_monitor(cam.id)
                    with st.spinner(f"Starting {cam.name} (loading models)..."):
                        time.sleep(8)
                    st.rerun(scope="app")
                if not cam.enabled:
                    c2.caption("Disabled in Settings")
                log_text = tail(LOGS / f"monitor_{cam.id}.log", 6)
                if log_text and ("Error" in log_text or "Cannot open" in log_text):
                    with st.expander("Last start failed", icon=":material/error:"):
                        st.code(log_text, language=None)


rows = [cams[i:i + per_row] for i in range(0, len(cams), per_row)]
for row in rows:
    cols = st.columns(per_row, gap="medium")
    for col, cam in zip(cols, row):
        with col:
            tile(cam)

st.caption("Video is streamed from each camera's monitor on this computer only "
           "(MJPEG on 127.0.0.1); nothing leaves the machine.")
