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


def kpis(df: pd.DataFrame, sessions: list[dict[str, Any]]) -> dict[str, Any]:
    person_seconds = float(sum(s.get("person_seconds") or 0 for s in sessions))
    if df.empty:
        return {"total": 0, "active": 0, "critical": 0, "high": 0, "mean_latency_s": None,
                "mean_duration_s": None, "compliance_pct": 100.0 if person_seconds else None,
                "person_hours": person_seconds / 3600}
    person_events = df[df["track_id"] >= 0]
    violation_seconds = float(person_events["duration_s"].sum())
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


EXPORT_COLUMNS = ["id", "confirm_time", "label", "track_id", "zone_ids", "peak_level", "peak_score", "status",
                  "duration_s", "latency_s", "mean_conf", "reopen_count", "end_reason", "explanation",
                  "snapshot_path", "clip_path"]


def to_csv(df: pd.DataFrame) -> bytes:
    if df.empty:
        return ",".join(EXPORT_COLUMNS).encode() + b"\n"
    return df[[c for c in EXPORT_COLUMNS if c in df.columns]].to_csv(index=False).encode("utf-8")
