from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from common import (GLOSSARY, ROOT, cfg, level_badge, monitor_status, page_header, safety_status, store,
                    zone_names)
from labguard.reports import analytics as an

page_header("Overview", "Current safety status, what needs attention, and the last seven days.")

c = cfg()
m = monitor_status()
now = datetime.now()
day_ago = (now - timedelta(hours=24)).timestamp()
week_start = datetime.combine(now.date(), datetime.min.time()) - timedelta(days=6)
last24 = store().events(since=day_ago)
week = an.events_frame(store().events(since=week_start.timestamp()))
prev_week = an.events_frame(store().events(since=(week_start - timedelta(days=7)).timestamp(),
                                           until=week_start.timestamp()))
k = an.kpis(week, store().sessions(week_start.timestamp()))
active = m.get("active", []) if m["alive"] else []

# ------------------------------------------------------------------ status banner
level, headline, detail = safety_status(active, last24, m["alive"])
show = {"critical": st.error, "warning": st.warning, "ok": st.success, "idle": st.info}[level]
icon = {"critical": ":material/emergency:", "warning": ":material/warning:", "ok": ":material/verified_user:",
        "idle": ":material/videocam_off:"}[level]
show(f"**{headline}** - {detail}", icon=icon)

# ------------------------------------------------------------------ key figures
cols = st.columns(5, border=True)
cols[0].metric("Active now", len(active) if m["alive"] else "-",
               help="Violations currently in progress on the live camera.")
cols[1].metric("Last 24 hours", len(last24),
               f"{sum(1 for e in last24 if not e.get('reviewed_ts'))} to review" if last24 else None,
               delta_color="off", help=GLOSSARY["Incident"])
cols[2].metric("Last 7 days", k["total"], f"{k['critical']} critical" if k["critical"] else None,
               delta_color="off", help=GLOSSARY["Incident"])
cols[3].metric("Compliance, 7 days", "-" if k["compliance_pct"] is None else f"{k['compliance_pct']:.1f}%",
               help=GLOSSARY["Compliance"])
rate = k["total"] / k["person_hours"] if k["person_hours"] else None
cols[4].metric("Rate, 7 days", "-" if rate is None else f"{rate:.2f}/h", help=GLOSSARY["Per person-hour"])

left, right = st.columns([3, 2], gap="large")

# ------------------------------------------------------------------ needs attention
with left:
    st.subheader("Needs attention")
    pending = [e for e in store().events(since=week_start.timestamp(), reviewed=False)
               if e["peak_level"] in ("HIGH", "CRITICAL") or e["status"] == "ACTIVE"]
    if not pending:
        st.caption("Nothing awaiting review: no unreviewed high or critical incidents this week.")
    else:
        st.dataframe(pd.DataFrame([{
            "Time": datetime.fromtimestamp(e["confirm_ts"]).strftime("%a %d %b %H:%M"),
            "Violation": e["label"].capitalize(),
            "Level": e["peak_level"],
            "Risk": e["peak_score"],
            "Zone": ", ".join(zone_names().get(z, z) for z in (e["zone_ids"] or "").split(",") if z) or "-",
            "Status": e["status"].capitalize(),
        } for e in pending[:8]]), hide_index=True, width="stretch",
            column_config={"Risk": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d")})
        st.caption(f"{len(pending)} high or critical incident(s) not yet reviewed.")
    st.page_link("views/incidents.py", label="Review incidents", icon=":material/arrow_forward:")

    st.subheader("Last 24 hours")
    if last24:
        h = an.events_frame(last24)
        hours = pd.date_range(pd.Timestamp(now).floor("h") - pd.Timedelta(hours=23), periods=24, freq="h")
        counts = h.groupby("hour").size().reindex(hours, fill_value=0).rename_axis("hour").reset_index(name="count")
        st.altair_chart(alt.Chart(counts).mark_bar(color="#3a86ff").encode(
            x=alt.X("hour:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y("count:Q", title="incidents"),
            tooltip=[alt.Tooltip("hour:T", format="%d %b %H:%M"), "count"]).properties(height=160), width="stretch")
    else:
        st.caption("No incidents in the last 24 hours.")

# ------------------------------------------------------------------ findings + setup
with right:
    st.subheader("Key findings, 7 days")
    for line in an.insights(week, prev_week, zone_names())[:5]:
        st.markdown(f"- {line}")
    st.page_link("views/analytics.py", label="Open analytics", icon=":material/arrow_forward:")

    steps = [
        ("views/settings.py", ":material/settings:", "Camera and settings", (ROOT / "configs" / "local.yaml").exists()),
        ("views/zones.py", ":material/polyline:", "Restricted and hazard zones", bool(zone_names())),
        ("views/settings.py", ":material/model_training:", "PPE detection model", bool(c.get("models.ppe.weights"))),
        ("views/live.py", ":material/videocam:", "Live monitoring", m["alive"]),
    ]
    remaining = [s for s in steps if not s[3]]
    if remaining:
        with st.container(border=True):
            st.markdown(f"**Setup** &nbsp; {len(steps) - len(remaining)} of {len(steps)} complete")
            for page, icon_name, text, done in steps:
                a, b = st.columns([5, 2], vertical_alignment="center")
                a.page_link(page, label=text, icon=icon_name)
                b.markdown(":green-badge[Done]" if done else ":gray-badge[To do]")
