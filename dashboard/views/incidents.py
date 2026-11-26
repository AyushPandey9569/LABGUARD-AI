from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from common import GLOSSARY, cameras, cfg, date_filter, level_badge, page_header, store, zone_names
from labguard.reasoning.rules import RULE_REGISTRY
from labguard.reports import analytics as an

page_header("Incidents", "Every confirmed violation with its evidence. Select a row to review it.")
LABELS = {rid: cls.label.capitalize() for rid, cls in RULE_REGISTRY.items()}
zn = zone_names()

# ------------------------------------------------------------------ filters
cam_names = {cm.id: cm.name for cm in cameras()}
f1, f2, f3, f4, f5, f6 = st.columns([2, 3, 2, 2, 2, 2])
with f1:
    start, end = date_filter("inc_dates")
with f2:
    types = st.multiselect("Violation type", list(LABELS), format_func=lambda r: LABELS[r])
with f3:
    levels = st.multiselect("Peak level", an.LEVEL_ORDER, help=GLOSSARY["Level"])
with f4:
    zone = st.selectbox("Zone", [""] + list(zn), format_func=lambda z: zn.get(z, "All zones"))
with f5:
    review = st.selectbox("Review", ["All", "Needs review", "Reviewed"])
with f6:
    cam_filter = st.selectbox("Camera", [""] + list(cam_names), format_func=lambda i: cam_names.get(i, "All cameras"))

rows = store().events(start.timestamp(), end.timestamp(), types or None, levels or None, zone_id=zone or None,
                      reviewed={"All": None, "Needs review": False, "Reviewed": True}[review],
                      camera_id=cam_filter or None)
df = an.events_frame(rows)

# ------------------------------------------------------------------ counts
s = st.columns(5, border=True)
s[0].metric("Incidents", len(df), help=GLOSSARY["Incident"])
s[1].metric("Active", int((df["status"] == "ACTIVE").sum()) if len(df) else 0)
s[2].metric("Critical", int((df["peak_level"] == "CRITICAL").sum()) if len(df) else 0)
s[3].metric("High", int((df["peak_level"] == "HIGH").sum()) if len(df) else 0)
s[4].metric("Needs review", int(df["reviewed_ts"].isna().sum()) if len(df) else 0)

if df.empty:
    st.info("No incidents match these filters.")
    st.stop()

view = pd.DataFrame({
    "ID": df["id"], "Time": df["confirm_time"], "Violation": df["label"].str.capitalize(), "Person": df["track_id"],
    "Camera": (df["camera_id"] if "camera_id" in df else pd.Series([None] * len(df))).map(
        lambda i: cam_names.get(i or "cam1", i or "-")),
    "Zone": df["zone_ids"].fillna("").map(lambda s: ", ".join(zn.get(z, z) for z in s.split(",") if z) or "-"),
    "Level": df["peak_level"].astype(str), "Risk": df["peak_score"], "Duration (s)": df["duration_s"],
    "Status": df["status"].str.capitalize(), "Reviewed": df["reviewed_ts"].notna(),
})
sel = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                   height=min(420, 38 + 35 * len(view)),
                   column_config={"Duration (s)": st.column_config.NumberColumn(format="%.0f"),
                                  "Risk": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d",
                                                                          help=GLOSSARY["Risk score"]),
                                  "Time": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm:ss")})
st.download_button("Export CSV", an.to_csv(df), f"labguard_incidents_{start:%Y%m%d}_{end:%Y%m%d}.csv", "text/csv",
                   key="csv_incidents", icon=":material/download:")

picked = sel.selection.rows if sel and sel.selection else []
if not picked:
    st.caption("Select an incident above to see its evidence and record a review.")
    st.stop()

# ------------------------------------------------------------------ detail
r = df.iloc[picked[0]]
st.divider()
st.markdown(f"### Incident {r['id']}: {r['label'].capitalize()} &nbsp; {level_badge(str(r['peak_level']))}")
st.write(r["explanation"])


def fmt_ts(ts):
    return "-" if ts is None or pd.isna(ts) else datetime.fromtimestamp(ts).strftime("%d %b %Y, %H:%M:%S")


facts = [
    ("Started", fmt_ts(r["start_ts"])), ("Alert raised", fmt_ts(r["confirm_ts"])),
    ("Ended", fmt_ts(r["end_ts"]) if r["status"] == "RESOLVED" else "In progress"),
    ("Duration", f"{r['duration_s']:.0f} s"), ("Time to confirm", f"{r['latency_s']:.1f} s"),
    ("Peak risk", f"{r['peak_score']} / 100"), ("Avg confidence", f"{r['mean_conf']:.2f}"),
    ("Person (track)", str(r["track_id"]) if r["track_id"] >= 0 else "Scene"),
    ("Zone", ", ".join(zn.get(z, z) for z in str(r["zone_ids"] or "").split(",") if z) or "-"),
    ("Recurred", f"{int(r['reopen_count'] or 0)} time(s)"),
    ("Ended because", str(r["end_reason"] or "-").replace("_", " ")),
]
grid = st.columns(4, border=True)
for i, (k, v) in enumerate(facts):
    with grid[i % 4]:
        st.caption(k)
        st.markdown(f"**{v}**")

ev_l, ev_r = st.columns(2, gap="large")
with ev_l:
    if isinstance(r["snapshot_path"], str) and Path(r["snapshot_path"]).exists():
        st.image(r["snapshot_path"], caption="Snapshot when the alert was raised")
    else:
        st.caption("Snapshot not available.")
with ev_r:
    if isinstance(r["clip_path"], str) and Path(r["clip_path"]).exists():
        st.video(r["clip_path"])
        c = cfg()
        st.caption(f"Evidence clip: {c.get('evidence.clip_pre_s', 5)} s before to {c.get('evidence.clip_post_s', 5)} s "
                   "after the alert")
    else:
        st.caption("Clip is still being written or is not available.")

samples = store().samples(int(r["id"]))
if samples:
    sm = pd.DataFrame(samples, columns=["ts", "confidence"])
    sm["seconds"] = sm["ts"] - r["start_ts"]
    st.caption("Detection confidence during the incident")
    st.line_chart(sm, x="seconds", y="confidence", height=160)

# ------------------------------------------------------------------ review
with st.container(border=True):
    if pd.notna(r["reviewed_ts"]):
        st.markdown(f":green-badge[Reviewed] {fmt_ts(r['reviewed_ts'])}" +
                    (f" - {r['review_note']}" if isinstance(r["review_note"], str) else ""))
        if st.button("Reopen review", icon=":material/undo:"):
            store().set_review(int(r["id"]), reviewed=False)
            st.rerun()
    else:
        note = st.text_input("Review note (optional)", placeholder="e.g. Spoke to the student; goggles issued")
        if st.button("Mark as reviewed", icon=":material/task_alt:", type="primary"):
            store().set_review(int(r["id"]), note)
            st.rerun()
