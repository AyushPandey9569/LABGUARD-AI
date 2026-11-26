from datetime import datetime, time as dtime, timedelta

import altair as alt
import cv2
import pandas as pd
import streamlit as st

from common import GLOSSARY, LEVEL_COLORS, decode, live, page_header, store, zone_names
from labguard.reports import analytics as an

page_header("Analytics", "Where, when and how often safety rules are broken, compared with the previous period.")

# ------------------------------------------------------------------ period
p1, p2 = st.columns([3, 2], vertical_alignment="bottom")
with p1:
    preset = st.segmented_control("Period", ["Today", "7 days", "30 days", "Custom"], default="7 days")
today = datetime.now().date()
days = {"Today": 1, "7 days": 7, "30 days": 30}.get(preset or "7 days")
if preset == "Custom":
    with p2:
        rng = st.date_input("Dates", (today - timedelta(days=6), today))
    d0, d1 = (rng[0], rng[-1]) if isinstance(rng, (tuple, list)) else (rng, rng)
else:
    d0, d1 = today - timedelta(days=days - 1), today
start, end = datetime.combine(d0, dtime.min), datetime.combine(d1, dtime.max)
span = end - start
prev_start, prev_end = start - span - timedelta(microseconds=1), start - timedelta(microseconds=1)

df = an.events_frame(store().events(start.timestamp(), end.timestamp()))
prev = an.events_frame(store().events(prev_start.timestamp(), prev_end.timestamp()))
sessions = [s for s in store().sessions(start.timestamp()) if s["start_ts"] <= end.timestamp()]
prev_sessions = [s for s in store().sessions(prev_start.timestamp()) if s["start_ts"] <= prev_end.timestamp()]
k, kp = an.kpis(df, sessions), an.kpis(prev, prev_sessions)
zn = zone_names()

if any("simulated" in (s.get("source") or "") for s in sessions):
    st.warning("This period includes simulated demo data (tools/demo_data.py). Delete data/labguard.db before "
               "reporting real results.", icon=":material/info:")


def delta(cur, old, unit="", digits=0):
    if cur is None or old is None:
        return None
    d = cur - old
    return f"{d:+.{digits}f}{unit} vs previous" if d else "no change"


rate = k["total"] / k["person_hours"] if k["person_hours"] else None
rate_prev = kp["total"] / kp["person_hours"] if kp["person_hours"] else None

tabs = st.tabs(["Summary", "Trends", "Violations", "Zones", "Sessions", "Detection quality"])

# ------------------------------------------------------------------ summary
with tabs[0]:
    m = st.columns(5, border=True)
    m[0].metric("Incidents", k["total"], delta(k["total"], kp["total"]), delta_color="inverse",
                help=GLOSSARY["Incident"])
    m[1].metric("Critical", k["critical"], delta(k["critical"], kp["critical"]), delta_color="inverse",
                help=GLOSSARY["Level"])
    m[2].metric("Compliance", "-" if k["compliance_pct"] is None else f"{k['compliance_pct']:.1f}%",
                delta(k["compliance_pct"], kp["compliance_pct"], " pts", 1),
                help=GLOSSARY["Compliance"])
    m[3].metric("Per person-hour", "-" if rate is None else f"{rate:.2f}", delta(rate, rate_prev, "", 2),
                delta_color="inverse", help=GLOSSARY["Per person-hour"])
    m[4].metric("Avg time to resolve", "-" if k["mean_duration_s"] is None else f"{k['mean_duration_s']:.0f} s",
                delta(k["mean_duration_s"], kp["mean_duration_s"], " s"), delta_color="inverse",
                help=GLOSSARY["Time to resolve"])
    st.caption(f"Compared with the previous {span.days + 1} day(s): {prev_start:%d %b} to {prev_end:%d %b}.")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Findings")
        for line in an.insights(df, prev, zn):
            st.markdown(f"- {line}")
    with right:
        if df.empty:
            st.info("No incidents in this period.")
        else:
            a, b = st.columns(2)
            t = an.by_type(df).assign(label=lambda x: x["label"].str.capitalize())
            a.markdown("**By violation type**")
            a.altair_chart(alt.Chart(t).mark_bar(color="#3a86ff").encode(
                x=alt.X("count:Q", title=None), y=alt.Y("label:N", sort="-x", title=None),
                tooltip=["label", "count"]), width="stretch")
            b.markdown("**By peak risk level**")
            b.altair_chart(alt.Chart(an.by_level(df)).mark_bar().encode(
                x=alt.X("level:N", sort=an.LEVEL_ORDER, title=None), y=alt.Y("count:Q", title=None),
                color=alt.Color("level:N", scale=alt.Scale(domain=list(LEVEL_COLORS), range=list(LEVEL_COLORS.values())),
                                legend=None), tooltip=["level", "count"]), width="stretch")

# ------------------------------------------------------------------ trends
with tabs[1]:
    if df.empty:
        st.info("No incidents in this period.")
    else:
        st.markdown("**Incidents per day**")
        st.altair_chart(alt.Chart(an.daily(df, start, end)).mark_bar().encode(
            x=alt.X("yearmonthdate(date):O", title=None, axis=alt.Axis(format="%d %b", labelAngle=0)),
            y=alt.Y("sum(count):Q", title="incidents"), color=alt.Color("label:N", title="Violation"),
            tooltip=["yearmonthdate(date):T", "label", "count"]), width="stretch")

        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Incidents per person-hour**")
            r = an.daily_rate(df, sessions, start, end)
            st.altair_chart(alt.Chart(r).mark_line(point=True, color="#f08c00").encode(
                x=alt.X("yearmonthdate(date):O", title=None, axis=alt.Axis(format="%d %b", labelAngle=0)),
                y=alt.Y("rate:Q", title="per person-hour"),
                tooltip=["yearmonthdate(date):T", "incidents", "person_hours", "rate"]), width="stretch")
            st.caption("Normalises for how long and how many people were monitored. Gaps are days without "
                       "monitoring.")
        with b:
            st.markdown("**When violations happen**")
            wh = an.weekday_hour(df)
            st.altair_chart(alt.Chart(wh).mark_rect().encode(
                x=alt.X("hour:O", title="hour of day"), y=alt.Y("weekday:O", sort=an.WEEKDAYS, title=None),
                color=alt.Color("count:Q", scale=alt.Scale(scheme="oranges"), legend=None),
                tooltip=["weekday", "hour", "count"]), width="stretch")
            st.caption("Darker cells mark the weekday and hour with most incidents.")

# ------------------------------------------------------------------ violations
with tabs[2]:
    if df.empty:
        st.info("No incidents in this period.")
    else:
        summary = an.rule_summary(df)
        st.dataframe(summary, hide_index=True, width="stretch", column_config={
            "Share %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
            "Avg risk": st.column_config.NumberColumn(format="%.0f")})
        a, b = st.columns(2, gap="large")
        d = df.assign(label=df["label"].str.capitalize(), level=df["peak_level"].astype(str))
        with a:
            st.markdown("**How long violations last**")
            st.altair_chart(alt.Chart(d).mark_boxplot(extent="min-max", color="#3a86ff").encode(
                x=alt.X("duration_s:Q", title="seconds"), y=alt.Y("label:N", title=None)), width="stretch")
        with b:
            st.markdown("**Risk against duration**")
            st.altair_chart(alt.Chart(d).mark_circle(size=70, opacity=0.8).encode(
                x=alt.X("duration_s:Q", title="duration (s)"), y=alt.Y("peak_score:Q", title="peak risk"),
                color=alt.Color("level:N", scale=alt.Scale(domain=list(LEVEL_COLORS),
                                                           range=list(LEVEL_COLORS.values())), title="Level"),
                tooltip=["id", "label", "duration_s", "peak_score", "level"]), width="stretch")

# ------------------------------------------------------------------ zones
with tabs[3]:
    zs = an.zone_summary(df, zn)
    if zs.empty:
        st.info("No zone-related incidents in this period." if zn else "No zones defined. Draw them on the Zones page.")
    else:
        st.dataframe(zs, hide_index=True, width="stretch")
    pts = df.dropna(subset=["foot_x", "foot_y"]) if not df.empty and "foot_x" in df else pd.DataFrame()
    st.markdown("**Where in the room**")
    if pts.empty:
        st.caption("No location data in this period.")
    else:
        import matplotlib.pyplot as plt

        bg = decode(live().read_frame())
        fig, ax = plt.subplots(figsize=(10, 5.6))
        fig.patch.set_alpha(0)
        if bg is not None:
            ax.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB), extent=(0, 1, 1, 0), alpha=0.6)
        ax.hexbin(pts["foot_x"], pts["foot_y"], gridsize=25, extent=(0, 1, 0, 1), cmap="inferno", mincnt=1, alpha=0.75)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.axis("off")
        st.pyplot(fig, width="stretch")
        st.caption("Position of the person when each violation was confirmed, over the latest camera frame.")

# ------------------------------------------------------------------ sessions
with tabs[4]:
    ss = an.session_summary(df, sessions)
    if ss.empty:
        st.info("No monitoring sessions in this period.")
    else:
        st.dataframe(ss.sort_values("Started", ascending=False), hide_index=True, width="stretch", column_config={
            "Started": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm")})
        st.caption("Per person-hour = incidents / (people in view x hours monitored).")

with tabs[5]:
    q = an.review_quality(df)
    if q.empty or q["Reviewed"].sum() == 0:
        st.info("No reviewed incidents in this period yet. Confirm or reject incidents on the Incidents page to "
                "measure how accurate each rule is in your lab.", icon=":material/fact_check:")
    else:
        tot_r, tot_f = int(q["Reviewed"].sum()), int(q["False alarms"].sum())
        st.markdown(f"**{tot_r}** incidents reviewed; **{tot_f}** were not real violations "
                    f"(measured precision **{100 * (tot_r - tot_f) / tot_r:.0f}%**).")
        st.dataframe(q, hide_index=True, width="stretch", column_config={
            "Precision %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
        st.caption("Precision = confirmed / reviewed. False-alarm snapshots are saved in data/feedback/false_alarms "
                   "for the next model retraining.")

with st.expander("How these figures are calculated", icon=":material/help:"):
    for term, text in GLOSSARY.items():
        st.markdown(f"**{term}.** {text}")
