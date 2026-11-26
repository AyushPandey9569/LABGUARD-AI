from datetime import datetime

import pandas as pd

from labguard.reports import analytics as an


def ev(i, label, when, dur, level="LOW", score=20, zones="", reopen=0, session=1, track=1):
    t = when.timestamp()
    return {"id": i, "session_id": session, "rule_id": label, "label": label, "track_id": track, "zone_ids": zones,
            "start_ts": t - 2, "confirm_ts": t, "end_ts": t + dur, "status": "RESOLVED", "peak_level": level,
            "peak_score": score, "reopen_count": reopen}


EVENTS = [
    ev(1, "NO GOGGLES", datetime(2026, 11, 23, 14, 10), 30, "MEDIUM", 35, "Z2"),
    ev(2, "NO GOGGLES", datetime(2026, 11, 23, 14, 40), 50, "HIGH", 60, "Z2", reopen=1),
    ev(3, "PERSON DOWN", datetime(2026, 11, 24, 9, 5), 12, "CRITICAL", 80),
    ev(4, "RESTRICTED ZONE", datetime(2026, 11, 25, 14, 20), 8, "LOW", 15, "Z1", session=2),
]
SESSIONS = [
    {"id": 1, "start_ts": datetime(2026, 11, 23, 9).timestamp(), "end_ts": datetime(2026, 11, 23, 17).timestamp(),
     "person_seconds": 2 * 3600, "source": "webcam:1"},
    {"id": 2, "start_ts": datetime(2026, 11, 25, 9).timestamp(), "end_ts": None, "person_seconds": 0, "source": "x"},
]
START, END = datetime(2026, 11, 22), datetime(2026, 11, 26, 23, 59)


def df():
    return an.events_frame(EVENTS)


def test_daily_fills_empty_days():
    d = an.daily(df(), START, END)
    assert set(d["date"].dt.day) == {22, 23, 24, 25, 26}
    goggles = d[(d["label"] == "No goggles")].set_index(d[(d["label"] == "No goggles")]["date"].dt.day)["count"]
    assert goggles[23] == 2 and goggles[22] == 0


def test_daily_rate_uses_person_hours():
    r = an.daily_rate(df(), SESSIONS, START, END).set_index("date")
    day23 = r.loc[pd.Timestamp(2026, 11, 23)]
    assert day23["incidents"] == 2 and day23["person_hours"] == 2.0 and day23["rate"] == 1.0
    assert pd.isna(r.loc[pd.Timestamp(2026, 11, 25), "rate"])  # no person-time -> undefined, not infinite


def test_weekday_hour_grid():
    w = an.weekday_hour(df())
    assert len(w) == 7 * 24 and w["count"].sum() == 4
    assert w[(w["weekday"] == "Mon") & (w["hour"] == 14)]["count"].iloc[0] == 2  # 23 Nov 2026 is a Monday


def test_rule_summary():
    s = an.rule_summary(df()).set_index("Violation")
    assert s.loc["No goggles", "Incidents"] == 2 and s.loc["No goggles", "Share %"] == 50.0
    # duration runs from the violation start (2 s before confirmation): (32 + 52) / 2
    assert s.loc["No goggles", "Avg duration (s)"] == 42.0 and s.loc["No goggles", "Recurred"] == 1
    assert s.loc["Person down", "High or critical %"] == 100.0
    assert list(s.index)[0] == "No goggles"


def test_zone_summary():
    z = an.zone_summary(df(), {"Z1": "Cabinet", "Z2": "Bench"}).set_index("Zone")
    assert z.loc["Bench", "Incidents"] == 2 and z.loc["Bench", "Most common violation"] == "No goggles"
    assert "Cabinet" in z.index


def test_session_summary_rate():
    s = an.session_summary(df(), SESSIONS).set_index("Session")
    assert s.loc[1, "Incidents"] == 3 and s.loc[1, "Per person-hour"] == 1.5 and s.loc[1, "Critical"] == 1
    assert s.loc[2, "Per person-hour"] is None or pd.isna(s.loc[2, "Per person-hour"])


def test_insights_mentions_key_findings():
    prev = an.events_frame(EVENTS[:2])
    lines = an.insights(df(), prev, {"Z2": "Bench"})
    text = " ".join(lines)
    assert "rose 100%" in text and "1 critical incident (Person down)" in text
    assert "No goggles is the most frequent violation: 2 of 4 (50%)" in text
    assert "between 14:00 and 15:00" in text and "Bench accounts for" in text
    assert "1 incident recurred" in text
    assert an.insights(an.events_frame([])) == ["No incidents in this period."]


def test_overlapping_violations_of_one_person_count_once():
    t = datetime(2026, 11, 23, 10).timestamp()
    rows = [
        {"id": 1, "session_id": 1, "track_id": 4, "start_ts": t, "end_ts": t + 10},       # no goggles 0-10 s
        {"id": 2, "session_id": 1, "track_id": 4, "start_ts": t + 5, "end_ts": t + 20},   # no coat 5-20 s
        {"id": 3, "session_id": 1, "track_id": 4, "start_ts": t + 30, "end_ts": t + 35},  # separate 5 s
        {"id": 4, "session_id": 1, "track_id": 5, "start_ts": t, "end_ts": t + 10},       # other person
        {"id": 5, "session_id": 1, "track_id": -1, "start_ts": t, "end_ts": t + 99},      # scene rule: excluded
    ]
    assert an.person_violation_seconds(pd.DataFrame(rows)) == 20 + 5 + 10


def test_pct_change():
    assert an.pct_change(12, 10) == 20.0 and an.pct_change(5, 0) is None and an.pct_change(None, 3) is None


def test_review_quality_precision():
    rows = [dict(e, verdict=v) for e, v in zip(EVENTS, ["confirmed", "false_alarm", "confirmed", None])]
    q = an.review_quality(an.events_frame(rows)).set_index("Violation")
    assert q.loc["No goggles", "Reviewed"] == 2 and q.loc["No goggles", "Precision %"] == 50.0
    assert q.loc["Person down", "Precision %"] == 100.0
    assert q.loc["Restricted zone", "Not yet reviewed"] == 1 and pd.isna(q.loc["Restricted zone", "Precision %"])
