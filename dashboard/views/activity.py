from datetime import datetime

import streamlit as st

from common import (LEVEL_TONE, camera_status, cameras, chip, esc, kpi_cards, live_video, page_header)

page_header("Activity", "What is happening right now: people in view, what they are doing, and live events.")

cams = cameras()
names = {c.id: c.name for c in cams}
pick = st.segmented_control("Camera", ["all"] + [c.id for c in cams], default="all",
                            format_func=lambda i: "All cameras" if i == "all" else names[i])

ACTIVITY_TONE = {"Running": "red", "Lying down": "violet", "Walking": "blue", "Standing": "green",
                 "Seated": "green", "In view": "gray"}
PPE_TONE = {"worn": "green", "missing": "red", "not visible": "gray", "not checked": "gray"}


@st.fragment(run_every=1.0)
def live_activity() -> None:
    selected = [c for c in cams if pick in (None, "all") or c.id == pick]
    statuses = [camera_status(c.id) for c in selected]
    alive = [s for s in statuses if s["alive"]]
    people = [dict(p, camera=s.get("camera_name", s["camera_id"])) for s in alive for p in s.get("people", [])]
    events = sorted((e for s in alive for e in s.get("events", [])), key=lambda e: -e["ts"])
    active = sum(len(s.get("active", [])) for s in alive)
    started = min((s.get("started", 0) for s in alive), default=0)
    minutes = (datetime.now().timestamp() - started) / 60 if started else 0
    kpi_cards([
        {"label": "Cameras live", "value": f"{len(alive)} / {len(selected)}", "tone": "green" if alive else "gray",
         "icon": "camera"},
        {"label": "People in view", "value": len(people), "tone": "blue", "icon": "users"},
        {"label": "Active violations", "value": active, "tone": "red" if active else "green",
         "sub": "right now", "icon": "alert"},
        {"label": "Incidents this session", "value": sum(s.get("session_incidents", 0) for s in alive),
         "tone": "amber", "sub": f"over {minutes:.0f} min" if started else None, "icon": "inbox"},
        {"label": "Processing", "value": f"{min((s.get('fps', 0) for s in alive), default=0):.0f} FPS",
         "tone": "blue", "sub": "slowest camera", "icon": "gauge"},
    ])
    if not alive:
        st.info("No camera is live. Start monitoring on the Cameras page.", icon=":material/videocam_off:")
        return

    left, right = st.columns([3, 2], gap="large")
    with left:
        if len(alive) == 1:
            live_video(alive[0].get("stream_url"), height=380)
        st.markdown(f"#### People in view ({len(people)})")
        if not people:
            st.caption("Nobody in view.")
        grid = st.columns(2)
        for i, p in enumerate(people):
            viol = "".join(chip(f"{v['rule'].capitalize()} {v['duration_s']:.0f}s", LEVEL_TONE.get(v["level"], "gray"))
                           + " " for v in p.get("violations", []))
            ppe = " ".join(chip(f"{k}: {v}", PPE_TONE.get(v, "gray")) for k, v in p.get("ppe", {}).items())
            holding = ", ".join(p.get("holding", [])) or "nothing"
            zones = ", ".join(p.get("zones", [])) or "open floor"
            status = chip("Violation", "red") if p.get("violations") else chip("Compliant", "green")
            grid[i % 2].markdown(
                f"<div class='lg-person'><div class='lg-person-head'><span class='lg-person-id'>Person {esc(p['track'])}"
                f"</span><span>{chip(p.get('activity', 'In view'), ACTIVITY_TONE.get(p.get('activity'), 'gray'))} "
                f"{status}</span></div>"
                f"<div class='lg-row'>Camera <b>{esc(p['camera'])}</b> · Zone <b>{esc(zones)}</b></div>"
                f"<div class='lg-row'>Holding <b>{esc(holding)}</b></div>"
                f"<div class='lg-row' style='margin-top:.4rem'>{ppe}</div>"
                + (f"<div class='lg-row' style='margin-top:.35rem'>{viol}</div>" if viol else "")
                + "</div>", unsafe_allow_html=True)
    with right:
        st.markdown("#### Live event stream")
        if not events:
            st.caption("No events yet in this session. Confirmed, reopened and resolved violations appear here.")
        rows = []
        for e in events[:25]:
            kind = {"CONFIRMED": chip("Alert", LEVEL_TONE.get(e["level"], "gray")), "REOPENED": chip("Recurred", "amber"),
                    "RESOLVED": chip("Resolved", "green")}.get(e["kind"], chip(e["kind"], "gray"))
            who = "scene" if e["person"] == "scene" else f"person {e['person']}"
            extra = f" after {e['duration_s']:.0f} s" if e["kind"] == "RESOLVED" else f" · risk {e['score']}"
            rows.append(f"<div class='lg-event'><span class='lg-event-time'>{datetime.fromtimestamp(e['ts']):%H:%M:%S}"
                        f"</span><span>{kind} <b>{esc(e['rule'].capitalize())}</b> - {esc(who)}"
                        f"<span class='lg-muted'>{esc(extra)} · {esc(e.get('camera', ''))}</span></span></div>")
        if rows:
            st.markdown("<div class='lg-panel'>" + "".join(rows) + "</div>", unsafe_allow_html=True)


live_activity()
