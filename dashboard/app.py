"""LabGuard AI dashboard.

    streamlit run dashboard/app.py

Runs as a separate process from the monitor (python main.py). It reads the
SQLite database and data/live/*, and writes data/live/control.json to change
modes on the running monitor.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.config import load_config  # noqa: E402
from labguard.reasoning.rules import RULE_REGISTRY  # noqa: E402
from labguard.reports import analytics as an  # noqa: E402
from labguard.reports.pdf_report import build_pdf  # noqa: E402
from labguard.storage.db import EventStore  # noqa: E402
from labguard.storage.live_state import LiveState  # noqa: E402
from labguard.zones import ZoneManager  # noqa: E402
from labguard.zones.zone_manager import ZONE_TYPES  # noqa: E402

st.set_page_config(page_title="LabGuard AI", page_icon="🛡️", layout="wide")

LEVEL_COLORS = {"LOW": "#e0b000", "MEDIUM": "#f08c00", "HIGH": "#d62828", "CRITICAL": "#9d0191"}
LEVEL_ICON = {"LOW": "🟡", "MEDIUM": "🟠", "HIGH": "🔴", "CRITICAL": "🟣"}
ZONE_BGR = {"restricted": (0, 0, 255), "hazard": (0, 165, 255), "general": (200, 200, 200)}


@st.cache_resource
def resources():
    cfg = load_config(os.environ.get("LABGUARD_CONFIG"))
    store = EventStore(cfg.path("storage.db_path") or Path("data/labguard.db"))
    live = LiveState(cfg.path("live_dir") or Path("data/live"))
    return cfg, store, live


cfg, store, live = resources()
zones_path = cfg.path("zones_file")
LABELS = {rid: cls.label for rid, cls in RULE_REGISTRY.items()}


def zone_names() -> dict[str, str]:
    return {z.id: z.name for z in ZoneManager.from_file(zones_path).zones}


def latest_frame() -> np.ndarray | None:
    data = live.read_frame()
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


# --------------------------------------------------------------------- sidebar
status = live.read_status()
with st.sidebar:
    st.title("🛡️ LabGuard AI")
    running = bool(status.get("running")) and (datetime.now().timestamp() - status.get("updated", 0) < 10)
    st.markdown(f"**Monitor:** {'🟢 running' if running else '⚪ stopped'}")
    st.caption("Start it with `python main.py`")
    st.divider()
    st.subheader("Modes")
    session_on = st.toggle("Practical session (PPE required)", value=bool(status.get("practical_session", True)),
                           disabled=not running)
    ah_modes = ["auto", "on", "off"]
    ah_mode = st.radio("After-hours rule", ah_modes, horizontal=True, disabled=not running,
                       index=ah_modes.index(status.get("after_hours_mode", "auto")))
    if running and (session_on != status.get("practical_session") or ah_mode != status.get("after_hours_mode")):
        live.write_control({"practical_session": session_on, "after_hours_mode": ah_mode})
        st.toast("Mode change sent to monitor")
    st.divider()
    st.caption(("Faces are blurred in all feeds and evidence. " if cfg.get("privacy.blur_faces", False) else "")
               + "Data stays on this machine.")

tab_live, tab_inc, tab_an, tab_zones, tab_rep = st.tabs(["Live", "Incidents", "Analytics", "Zones", "Reports"])


# --------------------------------------------------------------------- live
with tab_live:
    if "last_seen_event" not in st.session_state:
        st.session_state.last_seen_event = store.latest_event_id()

    @st.fragment(run_every=1.0)
    def live_view() -> None:
        s = live.read_status()
        is_running = bool(s.get("running")) and (datetime.now().timestamp() - s.get("updated", 0) < 10)
        left, right = st.columns([3, 2])
        with left:
            frame = live.read_frame()
            if frame and is_running:
                st.image(frame, width="stretch")
            else:
                st.info("No live feed. Start the monitor with `python main.py`.")
        with right:
            c1, c2, c3 = st.columns(3)
            c1.metric("FPS", s.get("fps", "-") if is_running else "-")
            c2.metric("People", s.get("persons", "-") if is_running else "-")
            c3.metric("Active", len(s.get("active", [])) if is_running else "-")
            st.subheader("Active violations")
            active = s.get("active", []) if is_running else []
            if not active:
                st.success("No active violations")
            for a in active:
                st.markdown(f"{LEVEL_ICON.get(a['level'], '')} **{a['rule']}** - person {a['track']} - "
                            f"risk **{a['score']}** ({a['level']}) - {a['duration_s']:.0f}s  \n"
                            f"<small>{a.get('detail', '')}</small>", unsafe_allow_html=True)
        # toasts for new incidents
        new = [e for e in store.events(limit=20) if e["id"] > st.session_state.last_seen_event]
        for e in sorted(new, key=lambda e: e["id"]):
            st.toast(f"{LEVEL_ICON.get(e['level'], '')} {e['label']} - person {e['track_id']} ({e['level']})")
        if new:
            st.session_state.last_seen_event = max(e["id"] for e in new)

    live_view()


# --------------------------------------------------------------------- filters (shared)
def date_filter(key: str, default_days: int = 7) -> tuple[datetime, datetime]:
    today = datetime.now().date()
    rng = st.date_input("Date range", (today - timedelta(days=default_days - 1), today), key=key)
    if isinstance(rng, (tuple, list)):  # while picking, Streamlit returns a 1-tuple
        start, end = rng[0], rng[-1]
    else:
        start = end = rng
    return datetime.combine(start, dtime.min), datetime.combine(end, dtime.max)


# --------------------------------------------------------------------- incidents
with tab_inc:
    f1, f2, f3, f4 = st.columns([2, 3, 2, 2])
    with f1:
        start, end = date_filter("inc_dates")
    with f2:
        types = st.multiselect("Violation type", list(LABELS), format_func=lambda r: LABELS[r])
    with f3:
        levels = st.multiselect("Peak level", an.LEVEL_ORDER)
    with f4:
        zn = zone_names()
        zone = st.selectbox("Zone", [""] + list(zn), format_func=lambda z: zn.get(z, "All zones"))
    rows = store.events(start.timestamp(), end.timestamp(), types or None, levels or None, zone_id=zone or None)
    df = an.events_frame(rows)
    if df.empty:
        st.info("No incidents in this range.")
    else:
        view = df[["id", "confirm_time", "label", "track_id", "peak_level", "peak_score", "status",
                   "duration_s", "mean_conf"]].rename(columns={
                       "confirm_time": "time", "label": "violation", "track_id": "person",
                       "peak_level": "level", "peak_score": "risk", "duration_s": "duration (s)",
                       "mean_conf": "confidence"})
        sel = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun",
                           selection_mode="single-row",
                           column_config={"duration (s)": st.column_config.NumberColumn(format="%.0f"),
                                          "confidence": st.column_config.NumberColumn(format="%.2f"),
                                          "time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss")})
        st.download_button("Download CSV", an.to_csv(df), f"labguard_incidents_{start:%Y%m%d}_{end:%Y%m%d}.csv",
                           "text/csv", key="csv_incidents")
        picked = sel.selection.rows if sel and sel.selection else []
        if picked:
            r = df.iloc[picked[0]]
            st.divider()
            st.subheader(f"{LEVEL_ICON.get(str(r['peak_level']), '')} Incident #{r['id']} - {r['label']}")
            st.write(r["explanation"])
            c1, c2 = st.columns(2)
            with c1:
                if isinstance(r["snapshot_path"], str) and Path(r["snapshot_path"]).exists():
                    st.image(r["snapshot_path"], caption="Snapshot at confirmation")
                else:
                    st.caption("Snapshot not available")
            with c2:
                if isinstance(r["clip_path"], str) and Path(r["clip_path"]).exists():
                    st.video(r["clip_path"])
                    st.caption(f"Clip: {cfg.get('evidence.clip_pre_s', 5)} s before to "
                               f"{cfg.get('evidence.clip_post_s', 5)} s after confirmation")
                else:
                    st.caption("Clip still being written or not available")
            samples = store.samples(int(r["id"]))
            if samples:
                s = pd.DataFrame(samples, columns=["ts", "confidence"])
                s["seconds"] = s["ts"] - r["start_ts"]
                st.caption("Detection confidence over the incident")
                st.line_chart(s, x="seconds", y="confidence", height=180)


# --------------------------------------------------------------------- analytics
with tab_an:
    start, end = date_filter("an_dates", 7)
    df = an.events_frame(store.events(start.timestamp(), end.timestamp()))
    k = an.kpis(df, store.sessions(start.timestamp()))
    m = st.columns(5)
    m[0].metric("Incidents", k["total"])
    m[1].metric("Critical", k["critical"])
    m[2].metric("Compliance", "-" if k["compliance_pct"] is None else f"{k['compliance_pct']:.1f}%",
                help="1 - (person-seconds in violation / monitored person-seconds)")
    m[3].metric("Avg time to confirm", "-" if k["mean_latency_s"] is None else f"{k['mean_latency_s']:.1f}s")
    m[4].metric("Person-hours", f"{k['person_hours']:.2f}")
    if df.empty:
        st.info("No incidents in this range yet.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Incidents per hour")
            st.altair_chart(alt.Chart(an.by_hour(df)).mark_bar().encode(
                x=alt.X("hour:T", title=None), y=alt.Y("count:Q", title="incidents"),
                color=alt.Color("label:N", title="type"), tooltip=["hour:T", "label", "count"]),
                width="stretch")
            st.subheader("By zone")
            z = an.by_zone(df, zone_names())
            if z.empty:
                st.caption("No zone-linked incidents.")
            else:
                st.altair_chart(alt.Chart(z).mark_bar(color="#f08c00").encode(
                    x="count:Q", y=alt.Y("zone:N", sort="-x", title=None)), width="stretch")
        with c2:
            st.subheader("By violation type")
            st.altair_chart(alt.Chart(an.by_type(df)).mark_bar(color="#3a6ea5").encode(
                x="count:Q", y=alt.Y("label:N", sort="-x", title=None)), width="stretch")
            st.subheader("By peak risk level")
            st.altair_chart(alt.Chart(an.by_level(df)).mark_bar().encode(
                x=alt.X("level:N", sort=an.LEVEL_ORDER, title=None), y="count:Q",
                color=alt.Color("level:N", scale=alt.Scale(domain=list(LEVEL_COLORS),
                                                           range=list(LEVEL_COLORS.values())), legend=None)),
                width="stretch")
        st.subheader("Where violations happen")
        pts = df.dropna(subset=["foot_x", "foot_y"])
        bg = latest_frame()
        if pts.empty:
            st.caption("No location data yet.")
        else:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 5.6))
            if bg is not None:
                ax.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB), extent=(0, 1, 1, 0), alpha=0.6)
            ax.hexbin(pts["foot_x"], pts["foot_y"], gridsize=25, extent=(0, 1, 0, 1), cmap="inferno", mincnt=1,
                      alpha=0.75)
            ax.set_xlim(0, 1)
            ax.set_ylim(1, 0)
            ax.axis("off")
            st.pyplot(fig, width="stretch")
            st.caption("Heatmap of person positions when violations were confirmed, over the latest camera frame.")


# --------------------------------------------------------------------- zones
with tab_zones:
    st.caption("The monitor reloads zones automatically within a few seconds of saving. "
               "For click-to-draw editing run `python tools/draw_zones.py`.")
    raw = zones_path.read_text(encoding="utf-8") if zones_path and zones_path.exists() else \
        json.dumps({"camera_id": "cam1", "frame_size": [1920, 1080], "zones": []}, indent=2)
    c1, c2 = st.columns([3, 2])
    with c2:
        edited = st.text_area("zones.json", raw, height=420)
        valid = None
        try:
            data = json.loads(edited)
            for zdef in data.get("zones", []):
                if zdef.get("type") not in ZONE_TYPES:
                    raise ValueError(f"zone {zdef.get('id')}: type must be one of {ZONE_TYPES}")
                if len(zdef.get("polygon", [])) < 3:
                    raise ValueError(f"zone {zdef.get('id')}: polygon needs at least 3 points")
            valid = data
        except (json.JSONDecodeError, ValueError) as exc:
            st.error(f"Invalid: {exc}")
        if st.button("Save zones", disabled=valid is None, type="primary"):
            zones_path.write_text(json.dumps(valid, indent=2), encoding="utf-8")
            st.success("Saved")
    with c1:
        frame = latest_frame()
        if frame is None:
            frame = np.full((540, 960, 3), 40, np.uint8)
            st.caption("No camera frame yet - showing a blank canvas.")
        if valid is not None:
            fw, fh = valid.get("frame_size", [1920, 1080])
            sx, sy = frame.shape[1] / fw, frame.shape[0] / fh
            overlay = frame.copy()
            for zdef in valid.get("zones", []):
                pts = (np.array(zdef["polygon"], np.float32) * [sx, sy]).astype(np.int32).reshape(-1, 1, 2)
                color = ZONE_BGR.get(zdef["type"], (200, 200, 200))
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(frame, [pts], True, color, 2)
                cv2.putText(frame, f"{zdef['id']} {zdef.get('name', '')}", tuple(pts[0][0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            frame = cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")


# --------------------------------------------------------------------- reports
with tab_rep:
    st.subheader("Safety report")
    start, end = date_filter("rep_dates", 7)
    events = store.events(start.timestamp(), end.timestamp())
    st.write(f"{len(events)} incidents in range.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Generate PDF report", type="primary"):
            with st.spinner("Building report..."):
                st.session_state.pdf = build_pdf(events, store.sessions(start.timestamp()), zone_names(),
                                                 (start, end))
        if st.session_state.get("pdf"):
            st.download_button("Download PDF", st.session_state.pdf,
                               f"labguard_report_{start:%Y%m%d}_{end:%Y%m%d}.pdf", "application/pdf")
    with c2:
        st.download_button("Download CSV", an.to_csv(an.events_frame(events)),
                           f"labguard_incidents_{start:%Y%m%d}_{end:%Y%m%d}.csv", "text/csv", key="csv_reports")
