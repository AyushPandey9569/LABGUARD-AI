import json
import zlib
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import LEVEL_COLORS, ROOT, cameras, level_badge, page_header, store
from labguard.floorplan import ROOM_TYPES, Camera, FloorPlan, Room
from labguard.reasoning.rules import RULE_REGISTRY
from labguard.reports import analytics as an

page_header("Facility map", "Where incidents happen across the site. Hover for details, click an incident to "
                            "inspect it.")

PLAN_PATH = ROOT / "configs" / "floorplan.json"
plan = FloorPlan.load(PLAN_PATH)
app_cams = cameras()
camera = plan.camera(app_cams[0].id) if plan.cameras else None


def load_zone_file(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

LABELS = {rid: cls.label.capitalize() for rid, cls in RULE_REGISTRY.items()}
ROOM_FILL = {"lab": "#1d3557", "storage": "#4a3b1f", "corridor": "#262c38", "office": "#21372c",
             "utility": "#33283f", "exit": "#1c4a40"}

# ------------------------------------------------------------------ filters
f1, f2, f3, f4 = st.columns([3, 3, 3, 2], vertical_alignment="bottom")
with f1:
    preset = st.segmented_control("Period", ["Today", "7 days", "30 days", "All"], default="7 days")
with f2:
    levels = st.multiselect("Level", an.LEVEL_ORDER, default=an.LEVEL_ORDER)
with f3:
    types = st.multiselect("Violation type", list(LABELS), format_func=lambda r: LABELS[r])
with f4:
    mode = st.segmented_control("View", ["Incidents", "Hotspots"], default="Incidents")

days = {"Today": 1, "7 days": 7, "30 days": 30, "All": None}.get(preset or "7 days")
since = (datetime.combine(datetime.now().date(), dtime.min) - timedelta(days=days - 1)).timestamp() if days else None
df = an.events_frame(store().events(since=since, rule_ids=types or None, levels=levels or None))

# ------------------------------------------------------------------ project incidents onto the plan
if not df.empty and camera is not None:
    df = df.dropna(subset=["foot_x", "foot_y"]).copy()
if not df.empty and camera is not None:
    # each incident is placed with the calibration of the camera that saw it
    if "camera_id" not in df:
        df["camera_id"] = None
    xy = np.zeros((len(df), 2), np.float32)
    for cid, idx in df.groupby(df["camera_id"].fillna(app_cams[0].id)).groups.items():
        rows = df.index.get_indexer(idx)
        xy[rows] = plan.project(plan.camera(cid), df.loc[idx, ["foot_x", "foot_y"]].to_numpy(np.float32))
    # spread exactly overlapping markers a little (deterministic per incident) so each stays clickable
    jit = np.array([[((zlib.crc32(str(i).encode()) >> s) % 100 - 50) / 250 for s in (0, 8)] for i in df["id"]])
    df["map_x"], df["map_y"] = xy[:, 0] + jit[:, 0], xy[:, 1] + jit[:, 1]
    df["room"] = [getattr(plan.room_at(x, y), "name", "-") for x, y in xy]

# ------------------------------------------------------------------ figure
fig = go.Figure()
monitored = {plan.room_at(cam.x, cam.y).name for cam in plan.cameras if plan.room_at(cam.x, cam.y)}
for room in sorted(plan.rooms, key=lambda r: -r.w * r.h):  # big rooms (corridor) underneath
    xs, ys = zip(*room.outline())
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines", fill="toself", fillcolor=ROOM_FILL.get(room.type, "#262c38"),
        line=dict(color="#5b6b85", width=1.5), hoverinfo="text", showlegend=False,
        text=f"{room.name} ({room.type}, {room.w:g} x {room.h:g} m)"
             + ("" if room.name in monitored else " - no camera")))

if mode == "Hotspots" and len(df) >= 3:
    fig.add_trace(go.Histogram2dContour(
        x=df["map_x"], y=df["map_y"], colorscale="Inferno", ncontours=14, showscale=False, opacity=0.65,
        contours=dict(coloring="fill", showlines=False), hoverinfo="skip"))

for cam in plan.cameras:
    poly = cam.view_polygon()
    room = plan.room_at(cam.x, cam.y)
    if room is not None:
        poly[:, 0] = np.clip(poly[:, 0], room.x, room.x + room.w)
        poly[:, 1] = np.clip(poly[:, 1], room.y, room.y + room.h)
    fig.add_trace(go.Scatter(x=poly[:, 0], y=poly[:, 1], mode="lines", fill="toself",
                             fillcolor="rgba(58,134,255,0.10)", line=dict(color="rgba(58,134,255,0.6)", dash="dot"),
                             hoverinfo="text", text=f"{cam.name}: camera view", showlegend=False))
    fig.add_trace(go.Scatter(x=[cam.x], y=[cam.y], mode="markers+text", text=["CAM"], textposition="bottom center",
                             textfont=dict(color="#8fb5ff", size=10), hoverinfo="text", hovertext=cam.name,
                             marker=dict(symbol="square", size=12, color="#3a86ff"), showlegend=False))

for app_cam in app_cams:
    zones_data = load_zone_file(ROOT / app_cam.zones_file)
    plan_cam = plan.camera(app_cam.id) if plan.cameras else None
    if plan_cam is None or not zones_data.get("zones"):
        continue
    fw, fh = zones_data.get("frame_size", [1280, 720])
    for z in zones_data["zones"]:
        poly = plan.project_zone(plan_cam, z["polygon"], (fw, fh))
        color = {"restricted": "214,40,40", "hazard": "240,140,0", "excluded": "100,116,139"}.get(z["type"],
                                                                                             "160,160,160")
        fig.add_trace(go.Scatter(x=poly[:, 0], y=poly[:, 1], mode="lines", fill="toself",
                                 fillcolor=f"rgba({color},0.22)", line=dict(color=f"rgba({color},0.9)", width=1.5),
                                 hoverinfo="text", text=f"{z.get('name', z['id'])} ({z['type']} zone)",
                                 showlegend=False))

for room in plan.rooms:
    cx, cy = room.center
    fig.add_trace(go.Scatter(x=[cx], y=[cy], mode="text", text=[room.name], hoverinfo="skip", showlegend=False,
                             textfont=dict(color="#c9d3e6" if room.name in monitored else "#7d8799", size=11)))

if mode != "Hotspots" and not df.empty and "map_x" in df:
    for level in an.LEVEL_ORDER:
        d = df[df["peak_level"].astype(str) == level]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d["map_x"], y=d["map_y"], mode="markers", name=level.capitalize(),
            customdata=d[["id"]].to_numpy(),
            marker=dict(size=8 + d["peak_score"] / 7, color=LEVEL_COLORS[level], opacity=0.9,
                        line=dict(color="#ffffff", width=1)),
            hovertext=[f"<b>{r.label.capitalize()}</b><br>{r.confirm_time:%a %d %b %H:%M}<br>"
                       f"Risk {r.peak_score} ({level})<br>{r.room}" for r in d.itertuples()],
            hoverinfo="text"))

fig.update_layout(
    height=620, margin=dict(l=0, r=0, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", y=1.04, x=0, title_text="Incident level  ", font=dict(color="#c9d3e6")),
    xaxis=dict(visible=False, range=[-0.5, plan.width_m + 0.5]),
    yaxis=dict(visible=False, range=[plan.height_m + 0.5, -0.5], scaleanchor="x"),
    hoverlabel=dict(bgcolor="#1a2233", font_color="#e6e9ef"), dragmode="pan", clickmode="event+select")

map_col, side = st.columns([3, 1], gap="large")
with map_col:
    event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode=("points",), key="facility",
                            config={"displaylogo": False, "scrollZoom": True,
                                    "modeBarButtonsToRemove": ["select2d", "lasso2d"]})
    st.caption(f"{plan.name} · {plan.width_m:g} x {plan.height_m:g} m · {len(df)} incident(s) shown. "
               "Marker size grows with risk. Overlapping incidents are spread slightly so each can be selected.")

with side:
    picked = [p.get("customdata") for p in (event.selection.points if event and event.selection else [])
              if p.get("customdata")]
    inc_id = int(picked[0][0]) if picked else None
    if not df.empty and "map_x" in df:
        options = df.sort_values("peak_score", ascending=False)
        labels = {int(r.id): f"#{r.id} {r.label.capitalize()} - {r.peak_level} {r.peak_score}"
                  for r in options.itertuples()}
        chosen = st.selectbox("Inspect incident", [None] + list(labels), index=0 if inc_id is None else None,
                              format_func=lambda i: "Select or click a marker" if i is None else labels[i],
                              key=f"inspect_{inc_id}")
        inc_id = chosen if chosen is not None else inc_id
    if inc_id is not None and not df.empty and (df["id"] == inc_id).any():
        r = df[df["id"] == inc_id].iloc[0]
        with st.container(border=True):
            st.markdown(f"**Incident {inc_id}** &nbsp; {level_badge(str(r['peak_level']))}")
            st.markdown(f"{r['label'].capitalize()} · risk {r['peak_score']}")
            st.caption(f"{r['confirm_time']:%a %d %b %Y, %H:%M:%S} · {r['room']}")
            st.write(r["explanation"])
            if isinstance(r["snapshot_path"], str) and Path(r["snapshot_path"]).exists():
                st.image(r["snapshot_path"])
            st.page_link("views/incidents.py", label="Open in Incidents", icon=":material/arrow_forward:")

    st.markdown("**By room**")
    rows = []
    for room in plan.rooms:
        d = df[df["room"] == room.name] if not df.empty and "room" in df else pd.DataFrame()
        rows.append({"Room": room.name, "Camera": room.name in monitored, "Incidents": len(d),
                     "Critical": int((d["peak_level"] == "CRITICAL").sum()) if len(d) else 0})
    rt = pd.DataFrame(rows).sort_values(["Camera", "Incidents"], ascending=False)
    st.dataframe(rt, hide_index=True, width="stretch",
                 column_config={"Camera": st.column_config.CheckboxColumn(help="Rooms without a camera are not "
                                                                               "monitored, so they show no incidents")})

# ------------------------------------------------------------------ editing
with st.expander("Edit floor plan and cameras", icon=":material/edit:"):
    st.caption("Rooms are rectangles in metres, measured from the top-left corner of the site. Each camera is "
               "calibrated with four points on the floor that are visible in its image: enter where each point is in "
               "the image (0-1 from the left / top edge) and on the plan (metres). Bench feet, floor tiles or tape "
               "marks work well.")
    a, b, d = st.columns(3)
    name = a.text_input("Site name", plan.name)
    width = b.number_input("Site width (m)", 5.0, 500.0, float(plan.width_m))
    height = d.number_input("Site depth (m)", 5.0, 500.0, float(plan.height_m))
    t_rooms, t_cams = st.tabs(["Rooms", "Cameras and calibration"])
    with t_rooms:
        rooms_df = st.data_editor(
            pd.DataFrame([vars(r) for r in plan.rooms]), num_rows="dynamic", hide_index=True, width="stretch",
            column_config={"type": st.column_config.SelectboxColumn(options=list(ROOM_TYPES), required=True),
                           "x": st.column_config.NumberColumn("x (m)"), "y": st.column_config.NumberColumn("y (m)"),
                           "w": st.column_config.NumberColumn("width (m)"),
                           "h": st.column_config.NumberColumn("depth (m)")}, key="rooms_editor")
    with t_cams:
        cams_df = st.data_editor(
            pd.DataFrame([{"id": cm.id, "name": cm.name, "x": cm.x, "y": cm.y} for cm in plan.cameras]),
            num_rows="dynamic", hide_index=True, width="stretch", key="cams_editor",
            column_config={"id": st.column_config.TextColumn(help="Must match camera_id in zones.json")})
        cal_cam = st.selectbox("Calibrate camera", [cm.id for cm in plan.cameras]) if plan.cameras else None
        cal = None
        if cal_cam:
            cm = plan.camera(cal_cam)
            cal = st.data_editor(pd.DataFrame({
                "point": [1, 2, 3, 4],
                "image u (0-1)": [p[0] for p in cm.image_points], "image v (0-1)": [p[1] for p in cm.image_points],
                "floor x (m)": [p[0] for p in cm.floor_points], "floor y (m)": [p[1] for p in cm.floor_points]}),
                hide_index=True, width="stretch", disabled=["point"], key="cal_editor")
    if st.button("Save floor plan", icon=":material/save:", type="primary"):
        try:
            rooms = [Room(str(r["name"]), float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"]), str(r["type"]))
                     for r in rooms_df.dropna(subset=["name"]).to_dict("records")]
            cams = []
            for r in cams_df.dropna(subset=["id"]).to_dict("records"):
                old = plan.camera(r["id"]) if any(cm.id == r["id"] for cm in plan.cameras) else None
                cam = Camera(str(r["id"]), str(r["name"]), float(r["x"]), float(r["y"]),
                             *( [old.image_points, old.floor_points] if old else []))
                if cal is not None and cam.id == cal_cam:
                    cam.image_points = cal[["image u (0-1)", "image v (0-1)"]].astype(float).values.tolist()
                    cam.floor_points = cal[["floor x (m)", "floor y (m)"]].astype(float).values.tolist()
                    cam.homography()  # raises if the four points are degenerate
                cams.append(cam)
            FloorPlan(name, width, height, rooms, cams).save(PLAN_PATH)
            st.success("Floor plan saved.")
            st.rerun()
        except Exception as exc:  # show validation problems instead of crashing the page
            st.error(f"Not saved: {exc}")
