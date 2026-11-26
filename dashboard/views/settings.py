import sys

import cv2
import pandas as pd
import streamlit as st

from common import audit, require, ROOT, camera_busy_reason, cameras, cfg, page_header
from labguard.config import LOCAL_OVERRIDES, load_local_overrides, save_local_overrides
from labguard.reasoning.rules import RULE_REGISTRY

page_header("Settings", "Changes are saved for this computer and apply the next time monitoring starts.")
require("configure")
c = cfg()

# ------------------------------------------------------------------ camera detection
with st.expander("Detect cameras", icon=":material/search:"):
    busy = camera_busy_reason()
    if st.button("Scan cameras 0-4", disabled=busy is not None):
        found = []
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        with st.spinner("Probing cameras..."):
            for i in range(5):
                cap = cv2.VideoCapture(i, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                    ok, f = cap.read()
                    if ok:
                        found.append((i, f"{f.shape[1]}x{f.shape[0]}", cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                cap.release()
        if not found:
            st.warning("No cameras found.")
        cols = st.columns(max(1, len(found)))
        for col, (i, res, img) in zip(cols, found):
            col.image(img, caption=f"Camera {i}, up to {res}", width="stretch")
    if busy:
        st.caption(f"Can't scan now: {busy}.")

res_options = ["1280x720", "1920x1080", "640x480"]
cams = cameras()
models = ["(none)"] + [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "models").glob("*.pt"))]
cur_ppe = c.get("models.ppe.weights") or "(none)"

with st.form("settings"):
    t_cam, t_det, t_ctx, t_priv, t_rules = st.tabs(["Cameras", "Detection", "Lab context", "Privacy and alerts",
                                                    "Rules"])
    with t_cam:
        st.caption("One row per camera. Source is a webcam index (see 'Detect cameras' above; this laptop's built-in "
                   "webcam is 1), an IP camera URL such as rtsp://user:password@192.168.1.20/stream1, or a video "
                   "file. Each camera gets its own zones and live view. Add a row to add a camera.")
        cam_rows = [{"id": cm.id, "name": cm.name, "source": str(cm.source),
                     "resolution": f"{cm.width}x{cm.height}" if f"{cm.width}x{cm.height}" in res_options else "1280x720",
                     "enabled": cm.enabled} for cm in cams]
        cams_edited = st.data_editor(pd.DataFrame(cam_rows), num_rows="dynamic", hide_index=True, width="stretch",
                                     column_config={
                                         "id": st.column_config.TextColumn("Id", required=True,
                                                                           help="Short unique id, e.g. cam2"),
                                         "name": st.column_config.TextColumn("Name", required=True),
                                         "source": st.column_config.TextColumn("Source", required=True),
                                         "resolution": st.column_config.SelectboxColumn("Resolution",
                                                                                        options=res_options),
                                         "enabled": st.column_config.CheckboxColumn("Enabled")}, key="cams")
    with t_det:
        a, b, d = st.columns(3)
        pose_sz = a.selectbox("Person and pose model input size", [640, 960],
                              index=[640, 960].index(int(c.get("models.pose.imgsz", 640))),
                              help="640 for a laptop webcam. 960 for a 1080p camera ~5 m away (slower).")
        obj_sz = b.selectbox("Object model input size", [640, 960],
                             index=[640, 960].index(int(c.get("models.objects.imgsz", 640))),
                             help="Detects phones, cups, bottles and food.")
        ppe = d.selectbox("PPE model", models, index=models.index(cur_ppe) if cur_ppe in models else 0,
                          help="Detects goggles, lab coats and gloves. Without it, rules V1-V3 are switched off.")
    with t_ctx:
        a, b, d = st.columns(3)
        session = a.toggle("Practical session at start", bool(c.get("context.practical_session_mode", True)),
                           help="When on, goggles and lab coats are required. Can also be switched while monitoring.")
        ah_start = b.text_input("After hours from", str(c.get("context.after_hours.start", "19:00")),
                                help="HH:MM. After hours, a person alone in the lab raises a lone-worker incident.")
        ah_end = d.text_input("After hours until", str(c.get("context.after_hours.end", "07:00")))
    with t_priv:
        a, b = st.columns(2)
        blur = a.toggle("Blur faces in the live view and evidence", bool(c.get("privacy.blur_faces", False)))
        keep = a.number_input("Keep incidents and evidence for (days)", 1, 365,
                              int(c.get("privacy.retention_days", 30)),
                              help="Older incidents, snapshots and clips are deleted automatically.")
        sound = b.toggle("Sound alerts on this computer", bool(c.get("alerts.sound", True)))
        levels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        min_lvl = b.selectbox("Sound from risk level", levels,
                              index=levels.index(c.get("alerts.min_level_for_sound", "HIGH")))
    with t_rules:
        st.caption("Severity (0-1) feeds the risk score. 'Confirm after' is how long a violation must persist "
                   "before an alert: longer means fewer false alarms but slower alerts.")
        rows = [{"rule": rid.split("_")[0], "name": RULE_REGISTRY[rid].label.capitalize(),
                 "enabled": bool(c.rules.get(rid, {}).get("enabled", True)),
                 "severity": float(c.rules.get(rid, {}).get("severity", 0.5)),
                 "confirm after (s)": float(c.rules.get(rid, {}).get("t_confirm_s",
                                                                     c.get("temporal.t_confirm_s", 2))),
                 "_id": rid} for rid in sorted(RULE_REGISTRY)]
        edited = st.data_editor(pd.DataFrame(rows), hide_index=True, width="stretch",
                                disabled=["rule", "name"], column_order=["rule", "name", "enabled", "severity",
                                                                         "confirm after (s)"],
                                column_config={
                                    "severity": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, step=0.1),
                                    "confirm after (s)": st.column_config.NumberColumn(min_value=0.0,
                                                                                       max_value=120.0, step=0.5)})
    saved = st.form_submit_button("Save settings", icon=":material/save:", type="primary")

if saved:
    old = {cm.id: cm for cm in cams}
    new_cams = []
    for i, r in enumerate(cams_edited.dropna(subset=["id"]).to_dict("records")):
        cid = str(r["id"]).strip().replace(" ", "_")
        w, h = (int(v) for v in str(r.get("resolution") or "1280x720").split("x"))
        prev = old.get(cid)
        new_cams.append({"id": cid, "name": str(r.get("name") or cid), "source": str(r.get("source") or "0").strip(),
                         "width": w, "height": h, "enabled": bool(r.get("enabled", True)),
                         "zones_file": prev.zones_file if prev else
                         ("configs/zones.json" if i == 0 else f"configs/zones_{cid}.json"),
                         "stream_port": prev.stream_port if prev else 8765 + i})
    ports = [c_["stream_port"] for c_ in new_cams]
    for c_ in new_cams:  # keep video ports unique when cameras are added or removed
        while ports.count(c_["stream_port"]) > 1:
            c_["stream_port"] = max(ports) + 1
            ports = [x["stream_port"] for x in new_cams]
    local = load_local_overrides()
    local.update({
        "cameras": new_cams,
        "models": {**local.get("models", {}),
                   "pose": {**local.get("models", {}).get("pose", {}), "imgsz": int(pose_sz)},
                   "objects": {**local.get("models", {}).get("objects", {}), "imgsz": int(obj_sz)},
                   "ppe": {**local.get("models", {}).get("ppe", {}), "weights": None if ppe == "(none)" else ppe}},
        "privacy": {**local.get("privacy", {}), "blur_faces": bool(blur), "retention_days": int(keep)},
        "alerts": {**local.get("alerts", {}), "sound": bool(sound), "min_level_for_sound": min_lvl},
        "context": {**local.get("context", {}), "practical_session_mode": bool(session),
                    "after_hours": {**local.get("context", {}).get("after_hours", {}),
                                    "start": ah_start, "end": ah_end}},
        "rules": {r["_id"]: {"enabled": bool(r["enabled"]), "severity": float(r["severity"]),
                              "t_confirm_s": float(r["confirm after (s)"])} for r in edited.to_dict("records")},
    })
    save_local_overrides(local)
    audit("settings_changed", f"{len(new_cams)} camera(s)")
    st.success("Saved. Restart monitoring for the changes to take effect.")

if LOCAL_OVERRIDES.exists():
    with st.expander("Current overrides (configs/local.yaml)"):
        st.code(LOCAL_OVERRIDES.read_text(encoding="utf-8"), language="yaml")
    if st.button("Reset to defaults", icon=":material/restart_alt:"):
        LOCAL_OVERRIDES.unlink()
        st.rerun()
