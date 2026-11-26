"""Risk scoring.

    raw   = severity x duration_factor x zone_multiplier x repeat_factor
    score = 100 x raw / max_raw            (0-100)

duration_factor = 1 + min(duration / t_saturate, 1)        1.0 - 2.0
zone_multiplier = hazard_multiplier if in a hazard zone     1.0 - 1.5
repeat_factor   = 1 + step x min(previous confirmations of the same
                  rule by the same track in the last hour, cap)   1.0 - 2.0
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


@dataclass(frozen=True)
class RiskConfig:
    t_saturate_s: float = 60.0
    hazard_zone_multiplier: float = 1.5
    repeat_step: float = 0.25
    repeat_cap: int = 4
    repeat_window_s: float = 3600.0
    band_medium: int = 25
    band_high: int = 50
    band_critical: int = 75

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> RiskConfig:
        bands = cfg.get("bands", {}) or {}
        return cls(
            t_saturate_s=float(cfg.get("t_saturate_s", 60)),
            hazard_zone_multiplier=float(cfg.get("hazard_zone_multiplier", 1.5)),
            repeat_step=float(cfg.get("repeat_step", 0.25)),
            repeat_cap=int(cfg.get("repeat_cap", 4)),
            repeat_window_s=float(cfg.get("repeat_window_s", 3600)),
            band_medium=int(bands.get("medium", 25)),
            band_high=int(bands.get("high", 50)),
            band_critical=int(bands.get("critical", 75)),
        )

    @property
    def max_raw(self) -> float:
        return 1.0 * 2.0 * self.hazard_zone_multiplier * (1 + self.repeat_step * self.repeat_cap)


class RiskScorer:
    def __init__(self, cfg: RiskConfig, severities: dict[str, float], forced_levels: dict[str, str] | None = None):
        self.cfg = cfg
        self.severities = severities
        self.forced_levels = forced_levels or {}
        self._confirmations: dict[tuple[str, int], deque[float]] = defaultdict(deque)

    def register_confirmation(self, rule_id: str, track_id: int, ts: float) -> int:
        """Record a new confirmed event; returns how many earlier ones are in the window."""
        hist = self._confirmations[(rule_id, track_id)]
        while hist and ts - hist[0] > self.cfg.repeat_window_s:
            hist.popleft()
        previous = len(hist)
        hist.append(ts)
        return previous

    def level_for(self, score: int) -> str:
        if score >= self.cfg.band_critical:
            return "CRITICAL"
        if score >= self.cfg.band_high:
            return "HIGH"
        if score >= self.cfg.band_medium:
            return "MEDIUM"
        return "LOW"

    def score(self, rule_id: str, duration_s: float, in_hazard: bool, repeats: int) -> tuple[int, str]:
        c = self.cfg
        severity = self.severities.get(rule_id, 0.5)
        duration_factor = 1.0 + min(max(duration_s, 0.0) / c.t_saturate_s, 1.0)
        zone_mult = c.hazard_zone_multiplier if in_hazard else 1.0
        repeat_factor = 1.0 + c.repeat_step * min(repeats, c.repeat_cap)
        raw = severity * duration_factor * zone_mult * repeat_factor
        score = int(round(min(100.0, 100.0 * raw / c.max_raw)))
        forced = self.forced_levels.get(rule_id)
        if forced in LEVELS:
            floor = {"MEDIUM": c.band_medium, "HIGH": c.band_high, "CRITICAL": c.band_critical}.get(forced, 0)
            score = max(score, floor)
        return score, self.level_for(score)
