import json

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from common import audit, require, ROOT, camera_busy_reason, cameras, decode, grab_camera_frame, live, live_dir, page_header
from labguard.zones.zone_manager import ZONE_TYPES

page_header("Zones", "Click on the image to outline an area, then save it as a zone. The running monitor picks "
            "up changes within a second. Keep the camera in the same position after drawing.")
require("configure")

cams = cameras()
cam_names = {cm.id: cm.name for cm in cams}
cam_id = st.segmented_control("Camera", list(cam_names), default=cams[0].id, format_func=lambda i: cam_names[i]) \
    or cams[0].id
cam = next(cm for cm in cams if cm.id == cam_id)
zones_path = ROOT / cam.zones_file
BG = live_dir(cam.id) / "zone_background.jpg"
COLORS = {"restricted": (0, 0, 255), "hazard": (0, 165, 255), "general": (200, 200, 200),
          "excluded": (110, 110, 110)}
HELP = {"restricted": "nobody may enter (V4)", "hazard": "gloves required, no phones (V3, V7)",
        "general": "informational only", "excluded": "ignored: posters, toys, mannequins, rest areas"}
DISPLAY_W = 960
BADGE = {"restricted": "red", "hazard": "orange", "general": "gray", "excluded": "gray"}


def load_zones() -> dict:
    if zones_path and zones_path.exists():
        return json.loads(zones_path.read_text(encoding="utf-8"))
    return {"camera_id": cam.id, "frame_size": [cam.width, cam.height], "zones": []}


def save_zones(data: dict) -> None:
    data["camera_id"] = cam.id
    zones_path.parent.mkdir(parents=True, exist_ok=True)
    zones_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---- background image: live monitor frame, else a captured snapshot
bg = decode(live(cam.id).read_frame()) if live(cam.id).read_status().get("running") else None
if bg is None and BG.exists():
    bg = cv2.imread(str(BG))

cap_col, info_col = st.columns([1, 3])
with cap_col:
    busy = camera_busy_reason(cam.id)
    if st.button("Capture frame", icon=":material/photo_camera:", disabled=busy is not None, width="stretch"):
        with st.spinner("Opening camera..."):
            f = grab_camera_frame(cam.source, cam.width, cam.height)
        if f is None:
            st.error("Could not read from the camera. Check the camera index on the Settings page.")
        else:
            BG.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(BG), f)
            st.rerun()
with info_col:
    if busy:
        st.caption(f"Using the live picture ({busy}).")
if bg is None:
    st.info("Press **Capture frame** to get a picture of the room to draw on.")
    st.stop()

data = load_zones()
fh, fw = bg.shape[:2]
ref_w, ref_h = data.get("frame_size", [fw, fh])
if "pts" not in st.session_state:
    st.session_state.pts = []

# ---- draw existing zones + current polygon (in display coordinates)
scale = DISPLAY_W / fw
vis = cv2.resize(bg, (DISPLAY_W, int(fh * scale)))
overlay = vis.copy()
for z in data.get("zones", []):
    p = (np.array(z["polygon"], np.float32) * [fw / ref_w * scale, fh / ref_h * scale]).astype(np.int32)
    cv2.fillPoly(overlay, [p.reshape(-1, 1, 2)], COLORS.get(z["type"], (200, 200, 200)))
vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)
for z in data.get("zones", []):
    p = (np.array(z["polygon"], np.float32) * [fw / ref_w * scale, fh / ref_h * scale]).astype(np.int32)
    col = COLORS.get(z["type"], (200, 200, 200))
    cv2.polylines(vis, [p.reshape(-1, 1, 2)], True, col, 2)
    cv2.putText(vis, f"{z['id']} {z.get('name', '')}", tuple(int(v) for v in p[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                col, 2)
cur = [(int(x * scale), int(y * scale)) for x, y in st.session_state.pts]
for i, p in enumerate(cur):
    cv2.circle(vis, p, 5, (0, 255, 0), -1)
    if i:
        cv2.line(vis, cur[i - 1], p, (0, 255, 0), 2)
if len(cur) >= 3:
    cv2.line(vis, cur[-1], cur[0], (0, 255, 0), 1)

left, right = st.columns([3, 1])
with left:
    click = streamlit_image_coordinates(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), key="zone_click")
    if click and click.get("unix_time") != st.session_state.get("last_click"):
        st.session_state.last_click = click.get("unix_time")
        st.session_state.pts.append((click["x"] / scale, click["y"] / scale))
        st.rerun()
with right:
    st.markdown(f"**New zone** ({len(st.session_state.pts)} points)")
    b1, b2 = st.columns(2)
    if b1.button("Undo", icon=":material/undo:", width="stretch", disabled=not st.session_state.pts):
        st.session_state.pts.pop()
        st.rerun()
    if b2.button("Clear", icon=":material/clear:", width="stretch", disabled=not st.session_state.pts):
        st.session_state.pts = []
        st.rerun()
    name = st.text_input("Name", placeholder="e.g. Chemical cabinet")
    ztype = st.radio("Type", ZONE_TYPES, format_func=lambda t: f"{t} - {HELP[t]}")
    if st.button("Save zone", icon=":material/save:", type="primary", width="stretch", disabled=len(st.session_state.pts) < 3):
        # store at the reference frame size so existing zones keep their scale
        if not data.get("zones"):
            data["frame_size"], ref_w, ref_h = [fw, fh], fw, fh
        sx, sy = ref_w / fw, ref_h / fh
        ids = {z["id"] for z in data.get("zones", [])}
        zid = next(f"{cam.id}-Z{i}" for i in range(1, 100) if f"{cam.id}-Z{i}" not in ids)
        data.setdefault("zones", []).append({
            "id": zid, "name": name or zid, "type": ztype,
            "polygon": [[round(x * sx, 1), round(y * sy, 1)] for x, y in st.session_state.pts]})
        save_zones(data)
        audit("zone_added", f"{cam.id}: {zid} {name or zid} ({ztype})")
        st.session_state.pts = []
        st.success(f"Saved {zid}")
        st.rerun()
    if len(st.session_state.pts) < 3:
        st.caption("Click at least 3 points on the image.")

st.subheader("Saved zones")
if not data.get("zones"):
    st.caption("No zones yet.")
for i, z in enumerate(list(data.get("zones", []))):
    c1, c2 = st.columns([5, 1])
    c1.markdown(f"**{z['id']}  {z.get('name', '')}** &nbsp; :{BADGE[z['type']]}-badge[{z['type']}] &nbsp; "
                f"{HELP.get(z['type'], '')}")
    if c2.button("Delete", key=f"del_{z['id']}"):
        data["zones"].pop(i)
        save_zones(data)
        audit("zone_deleted", f"{cam.id}: {z['id']}")
        st.rerun()
st.caption(f"Saved in `{zones_path.relative_to(ROOT)}`")
