import sys

import cv2
import pandas as pd
import streamlit as st

from common import ROOT, camera_busy_reason, cfg, page_header
from labguard.config import LOCAL_OVERRIDES, load_local_overrides, save_local_overrides
from labguard.reasoning.rules import RULE_REGISTRY

page_header("Settings", "Changes are saved for this computer and apply the next time monitoring starts.")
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
cur_res = f"{c.get('source.width')}x{c.get('source.height')}"
models = ["(none)"] + [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "models").glob("*.pt"))]
cur_ppe = c.get("models.ppe.weights") or "(none)"

with st.form("settings"):
    t_cam, t_det, t_ctx, t_priv, t_rules = st.tabs(["Camera", "Detection", "Lab context", "Privacy and alerts",
                                                    "Rules"])
    with t_cam:
        a, b = st.columns(2)
        cam = a.number_input("Camera index", 0, 9, int(c.get("source.uri", 1)),
                             help="Use 'Detect cameras' above to see which index is which. On this laptop the "
                                  "built-in webcam is 1; 0 is a virtual camera.")
        res = b.selectbox("Resolution", res_options, index=res_options.index(cur_res) if cur_res in res_options else 0,
                          help="1280x720 suits a laptop webcam. Use 1920x1080 for a camera several metres from "
                               "the benches so small PPE stays visible.")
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
    w, h = (int(v) for v in res.split("x"))
    local = load_local_overrides()
    local.update({
        "source": {**local.get("source", {}), "uri": int(cam), "width": w, "height": h},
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
    st.success("Saved. Restart monitoring for the changes to take effect.")

if LOCAL_OVERRIDES.exists():
    with st.expander("Current overrides (configs/local.yaml)"):
        st.code(LOCAL_OVERRIDES.read_text(encoding="utf-8"), language="yaml")
    if st.button("Reset to defaults", icon=":material/restart_alt:"):
        LOCAL_OVERRIDES.unlink()
        st.rerun()
