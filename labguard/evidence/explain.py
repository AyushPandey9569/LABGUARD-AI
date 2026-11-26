"""Plain-English explanations for violation events."""

from __future__ import annotations

from labguard.reasoning.temporal import ViolationEvent
from labguard.types import SCENE_TRACK_ID

PHRASES = {
    "V1_no_goggles": "was not wearing safety goggles",
    "V2_no_lab_coat": "was not wearing a lab coat",
    "V3_no_gloves": "was handling material without gloves",
    "V4_restricted_zone": "entered a restricted zone",
    "V5_lone_worker": "Only one person was present in the lab after hours",
    "V6_eat_drink": "was eating or drinking in the lab",
    "V7_phone_hazard": "was using a phone at a hazard workstation",
    "V8_fall": "appears to have fallen or is lying on the floor",
    "V9_running": "was running in the lab",
}


def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    m, s = divmod(seconds, 60)
    return f"{m} min {s} s" if m < 60 else f"{m // 60} h {m % 60} min"


def explain(ev: ViolationEvent, zone_names: list[str], now: float) -> str:
    """e.g. 'Person #4 was not wearing safety goggles at Workstation B for 12 s (avg confidence 0.87).'"""
    phrase = PHRASES.get(ev.rule_id, f"triggered {ev.rule_id}")
    where = f" at {', '.join(zone_names)}" if zone_names and ev.rule_id != "V4_restricted_zone" else ""
    if ev.rule_id == "V4_restricted_zone" and zone_names:
        phrase = f"entered restricted zone {', '.join(zone_names)}"
    subject = "" if ev.track_id == SCENE_TRACK_ID else f"Person #{ev.track_id} "
    state = "for" if ev.is_active else "for a total of"
    text = f"{subject}{phrase}{where} {state} {_fmt_duration(ev.duration(now))}"
    text += f" (avg confidence {ev.mean_confidence():.2f}). Risk {ev.peak_score}/100."
    if ev.reopen_count:
        text += f" Recurred {ev.reopen_count}x within the cooldown window."
    if ev.detail:
        text += f" Evidence: {ev.detail}."
    if ev.end_reason:
        text += f" Ended: {ev.end_reason.replace('_', ' ')}."
    return text[0].upper() + text[1:]
