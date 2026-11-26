import streamlit as st

from common import date_filter, page_header, store, zone_names
from labguard.reports import analytics as an
from labguard.reports.pdf_report import build_pdf

page_header("Reports", "Export incident data for a period.")
start, end = date_filter("rep_dates", 7)
events = store().events(start.timestamp(), end.timestamp())
st.write(f"**{len(events)}** incidents between {start:%d %b %Y} and {end:%d %b %Y}.")

c1, c2 = st.columns(2, border=True)
with c1:
    st.subheader("Safety report (PDF)")
    st.caption("Summary indicators, charts, incident log with explanations, and evidence snapshots.")
    if st.button("Generate report", type="primary", icon=":material/picture_as_pdf:"):
        with st.spinner("Building report..."):
            st.session_state.pdf = build_pdf(events, store().sessions(start.timestamp()), zone_names(), (start, end))
    if st.session_state.get("pdf"):
        st.download_button("Download PDF", st.session_state.pdf, f"labguard_report_{start:%Y%m%d}_{end:%Y%m%d}.pdf",
                           "application/pdf", icon=":material/download:")
with c2:
    st.subheader("Incident data (CSV)")
    st.caption("Every incident with timings, risk, confidence, explanation and evidence paths.")
    st.download_button("Download CSV", an.to_csv(an.events_frame(events)),
                       f"labguard_incidents_{start:%Y%m%d}_{end:%Y%m%d}.csv", "text/csv", key="csv_reports",
                       icon=":material/download:")
