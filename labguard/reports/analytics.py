"""Safety analytics shared by the dashboard and the PDF report."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

LEVEL_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def events_frame(events: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(events)
    if df.empty:
        return df
    df["confirm_time"] = pd.to_datetime(df["confirm_ts"].map(datetime.fromtimestamp))  # local time
    df["hour"] = df["confirm_time"].dt.floor("h")
    end = df["end_ts"].fillna(pd.Timestamp.now().timestamp())
    df["duration_s"] = (end - df["start_ts"]).clip(lower=0)
    df["latency_s"] = (df["confirm_ts"] - df["start_ts"]).clip(lower=0)
    df["peak_level"] = pd.Categorical(df["peak_level"], LEVEL_ORDER, ordered=True)
    return df


def person_violation_seconds(df: pd.DataFrame) -> float:
    """Person-seconds spent in violation, counting overlapping violations of one person only once.

    (Someone without goggles AND without a lab coat for 10 s is 10 non-compliant person-seconds, not 20.)
    """
    if df.empty:
        return 0.0
    d = df[df["track_id"] >= 0]
    now = pd.Timestamp.now().timestamp()
    total = 0.0
    keys = ["session_id", "track_id"] if "session_id" in d else ["track_id"]
    for _, g in d.groupby(keys):
        spans = sorted(zip(g["start_ts"], g["end_ts"].fillna(now)))
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                total += cur_e - cur_s
                cur_s, cur_e = s, e
        total += cur_e - cur_s
    return float(total)


def kpis(df: pd.DataFrame, sessions: list[dict[str, Any]]) -> dict[str, Any]:
    person_seconds = float(sum(s.get("person_seconds") or 0 for s in sessions))
    if df.empty:
        return {"total": 0, "active": 0, "critical": 0, "high": 0, "mean_latency_s": None,
                "mean_duration_s": None, "compliance_pct": 100.0 if person_seconds else None,
                "person_hours": person_seconds / 3600}
    violation_seconds = person_violation_seconds(df)
    compliance = None
    if person_seconds > 0:
        compliance = max(0.0, 100.0 * (1 - violation_seconds / person_seconds))
    return {
        "total": int(len(df)),
        "active": int((df["status"] == "ACTIVE").sum()),
        "critical": int((df["peak_level"] == "CRITICAL").sum()),
        "high": int((df["peak_level"] == "HIGH").sum()),
        "mean_latency_s": float(df["latency_s"].mean()),
        "mean_duration_s": float(df.loc[df["status"] == "RESOLVED", "duration_s"].mean())
        if (df["status"] == "RESOLVED").any() else None,
        "compliance_pct": compliance,
        "person_hours": person_seconds / 3600,
    }


def by_type(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["label", "count"])
    return df.groupby("label").size().reset_index(name="count").sort_values("count", ascending=False)


def by_hour(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["hour", "label", "count"])
    return df.groupby(["hour", "label"]).size().reset_index(name="count")


def by_zone(df: pd.DataFrame, zone_names: dict[str, str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["zone", "count"])
    zones = df["zone_ids"].fillna("").str.split(",").explode()
    zones = zones[zones != ""].map(lambda z: zone_names.get(z, z))
    if zones.empty:
        return pd.DataFrame(columns=["zone", "count"])
    return zones.value_counts().rename_axis("zone").reset_index(name="count")


def by_level(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame({"level": LEVEL_ORDER, "count": [0] * 4})
    counts = df["peak_level"].value_counts().reindex(LEVEL_ORDER, fill_value=0)
    return counts.rename_axis("level").reset_index(name="count")


WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _pretty(label: str) -> str:
    return str(label).capitalize()


def pct_change(cur: float | None, prev: float | None) -> float | None:
    """Percentage change from prev to cur; None when it is undefined (no previous value)."""
    if cur is None or prev is None or prev == 0:
        return None
    return 100.0 * (cur - prev) / prev


def daily(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    """Incidents per calendar day and violation type, with empty days filled in (date, label, count)."""
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    if df.empty:
        return pd.DataFrame({"date": days, "label": "none", "count": 0})
    d = df.assign(date=df["confirm_time"].dt.normalize(), label=df["label"].map(_pretty))
    counts = d.groupby(["date", "label"]).size().rename("count")
    full = pd.MultiIndex.from_product([days, sorted(d["label"].unique())], names=["date", "label"])
    return counts.reindex(full, fill_value=0).reset_index()


def daily_rate(df: pd.DataFrame, sessions: list[dict[str, Any]], start: datetime, end: datetime) -> pd.DataFrame:
    """Incidents per monitored person-hour for each day (a session's person-time counts on its start day)."""
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    ph = pd.Series(0.0, index=days)
    for s in sessions:
        day = pd.Timestamp(datetime.fromtimestamp(s["start_ts"])).normalize()
        if day in ph.index:
            ph[day] += (s.get("person_seconds") or 0) / 3600
    n = (df.groupby(df["confirm_time"].dt.normalize()).size() if not df.empty else pd.Series(dtype=float))
    n = n.reindex(days, fill_value=0)
    rate = (n / ph.where(ph > 0)).round(2)
    return pd.DataFrame({"date": days, "incidents": n.values, "person_hours": ph.round(2).values, "rate": rate.values})


def weekday_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Incident counts for every weekday x hour cell (weekday, hour, count), zeros included."""
    full = pd.MultiIndex.from_product([WEEKDAYS, range(24)], names=["weekday", "hour"])
    if df.empty:
        return pd.DataFrame(index=full).assign(count=0).reset_index()
    d = df.assign(weekday=df["confirm_time"].dt.day_of_week.map(lambda i: WEEKDAYS[i]),
                  hour=df["confirm_time"].dt.hour)
    return d.groupby(["weekday", "hour"]).size().reindex(full, fill_value=0).rename("count").reset_index()


def rule_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per violation type: volume, share, how long it lasts, how risky, how often it recurs."""
    cols = ["Violation", "Incidents", "Share %", "Avg duration (s)", "Median duration (s)", "Avg risk", "Max risk",
            "High or critical %", "Recurred", "Avg time to confirm (s)"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    g = df.groupby("label")
    out = pd.DataFrame({
        "Violation": [_pretty(x) for x in g.size().index],
        "Incidents": g.size().values,
        "Share %": (100 * g.size() / len(df)).round(1).values,
        "Avg duration (s)": g["duration_s"].mean().round(1).values,
        "Median duration (s)": g["duration_s"].median().round(1).values,
        "Avg risk": g["peak_score"].mean().round(1).values,
        "Max risk": g["peak_score"].max().values,
        "High or critical %": (100 * g["peak_level"].apply(lambda s: s.isin(["HIGH", "CRITICAL"]).mean())).round(1).values,
        "Recurred": g["reopen_count"].apply(lambda s: int((s.fillna(0) > 0).sum())).values,
        "Avg time to confirm (s)": g["latency_s"].mean().round(2).values,
    })
    return out.sort_values("Incidents", ascending=False).reset_index(drop=True)


def zone_summary(df: pd.DataFrame, zone_names: dict[str, str]) -> pd.DataFrame:
    cols = ["Zone", "Incidents", "Avg risk", "Critical", "Most common violation"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    d = df.assign(zone=df["zone_ids"].fillna("").str.split(",")).explode("zone")
    d = d[d["zone"] != ""]
    if d.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for zid, g in d.groupby("zone"):
        rows.append({"Zone": zone_names.get(zid, zid), "Incidents": len(g), "Avg risk": round(g["peak_score"].mean(), 1),
                     "Critical": int((g["peak_level"] == "CRITICAL").sum()),
                     "Most common violation": _pretty(g["label"].mode().iloc[0])})
    return pd.DataFrame(rows, columns=cols).sort_values("Incidents", ascending=False).reset_index(drop=True)


def session_summary(df: pd.DataFrame, sessions: list[dict[str, Any]]) -> pd.DataFrame:
    """Per monitoring session: length, person-hours, incidents and incidents per person-hour."""
    rows = []
    for s in sessions:
        ev = df[df["session_id"] == s["id"]] if not df.empty else df
        end = s.get("end_ts") or datetime.now().timestamp()
        ph = (s.get("person_seconds") or 0) / 3600
        rows.append({
            "Session": s["id"],
            "Started": datetime.fromtimestamp(s["start_ts"]),
            "Length (min)": round((end - s["start_ts"]) / 60, 1),
            "Person-hours": round(ph, 2),
            "Incidents": len(ev),
            "Per person-hour": round(len(ev) / ph, 2) if ph > 0 else None,
            "Critical": int((ev["peak_level"] == "CRITICAL").sum()) if len(ev) else 0,
            "Source": s.get("source") or "",
        })
    return pd.DataFrame(rows)


def insights(df: pd.DataFrame, prev_df: pd.DataFrame | None = None,
             zone_names: dict[str, str] | None = None) -> list[str]:
    """Plain-language findings for a period, most important first."""
    if df.empty:
        return ["No incidents in this period."]
    out: list[str] = []
    n = len(df)
    if prev_df is not None and not prev_df.empty:
        change = pct_change(n, len(prev_df))
        if change is not None and abs(change) >= 5:
            out.append(f"Incidents {'rose' if change > 0 else 'fell'} {abs(change):.0f}% compared with the previous "
                       f"period ({n} vs {len(prev_df)}).")
    crit = int((df["peak_level"] == "CRITICAL").sum())
    if crit:
        kinds = ", ".join(sorted({_pretty(x) for x in df.loc[df["peak_level"] == "CRITICAL", "label"]}))
        out.append(f"{crit} critical incident{'s' if crit > 1 else ''} ({kinds}) need review.")
    top = df["label"].value_counts()
    out.append(f"{_pretty(top.index[0])} is the most frequent violation: {top.iloc[0]} of {n} "
               f"({100 * top.iloc[0] / n:.0f}%).")
    hours = df["confirm_time"].dt.hour.value_counts()
    if len(df) >= 3:
        h = int(hours.index[0])
        out.append(f"Most incidents occur between {h:02d}:00 and {(h + 1) % 24:02d}:00 ({hours.iloc[0]}).")
    zones = df["zone_ids"].fillna("").str.split(",").explode()
    zones = zones[zones != ""]
    if not zones.empty:
        zc = zones.value_counts()
        name = (zone_names or {}).get(zc.index[0], zc.index[0])
        out.append(f"{name} accounts for the most zone-related incidents ({zc.iloc[0]}).")
    longest = df.groupby("label")["duration_s"].mean().sort_values(ascending=False)
    if len(longest) > 1:
        out.append(f"{_pretty(longest.index[0])} stays unresolved longest (average {longest.iloc[0]:.0f} s).")
    recurring = int((df["reopen_count"].fillna(0) > 0).sum())
    if recurring:
        out.append(f"{recurring} incident{'s' if recurring > 1 else ''} recurred within the cooldown window.")
    return out


def review_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Measured precision from supervisor verdicts: of the reviewed incidents, how many were real."""
    cols = ["Violation", "Reviewed", "Confirmed", "False alarms", "Precision %", "Not yet reviewed"]
    if df.empty or "verdict" not in df:
        return pd.DataFrame(columns=cols)
    rows = []
    for label, g in df.groupby("label"):
        confirmed = int((g["verdict"] == "confirmed").sum())
        false = int((g["verdict"] == "false_alarm").sum())
        reviewed = confirmed + false
        rows.append({"Violation": _pretty(label), "Reviewed": reviewed, "Confirmed": confirmed, "False alarms": false,
                     "Precision %": round(100 * confirmed / reviewed, 1) if reviewed else None,
                     "Not yet reviewed": int(g["verdict"].isna().sum())})
    return pd.DataFrame(rows, columns=cols).sort_values("Reviewed", ascending=False).reset_index(drop=True)


EXPORT_COLUMNS = ["id", "confirm_time", "label", "track_id", "zone_ids", "peak_level", "peak_score", "status",
                  "duration_s", "latency_s", "mean_conf", "reopen_count", "end_reason", "explanation",
                  "snapshot_path", "clip_path"]


def to_csv(df: pd.DataFrame) -> bytes:
    if df.empty:
        return ",".join(EXPORT_COLUMNS).encode() + b"\n"
    return df[[c for c in EXPORT_COLUMNS if c in df.columns]].to_csv(index=False).encode("utf-8")
