"""Event-level evaluation: match predicted violation events to ground-truth intervals.

Matching (per clip and rule): a predicted event matches a ground-truth interval when their
time spans overlap, with ``tol_s`` slack on both ends of the ground truth. Each ground truth
can be matched once; further predictions on an already-matched interval are DUPLICATES and
count as false positives - this is exactly what penalises a frame-by-frame system that
fires the same violation many times.

Metrics: precision, recall, F1, false alarms per hour (all FPs / clip hours), and alert
latency (confirmation time - ground-truth start) for true positives.
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GTEvent:
    clip: str
    rule_id: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class PredEvent:
    clip: str
    rule_id: str
    start_s: float
    confirm_s: float
    end_s: float


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    duplicates: int = 0  # subset of fp
    fn: int = 0
    latencies: list[float] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.duplicates += other.duplicates
        self.fn += other.fn
        self.latencies += other.latencies


def load_ground_truth(path: str | Path) -> list[GTEvent]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(GTEvent(row["clip"], row["rule_id"], float(row["start_s"]), float(row["end_s"])))
    return out


def match(preds: list[PredEvent], gts: list[GTEvent], tol_s: float = 2.0) -> dict[str, Counts]:
    per_rule: dict[str, Counts] = defaultdict(Counts)
    gt_by_key: dict[tuple[str, str], list[GTEvent]] = defaultdict(list)
    for g in gts:
        gt_by_key[(g.clip, g.rule_id)].append(g)
    matched: set[GTEvent] = set()

    for p in sorted(preds, key=lambda e: e.confirm_s):
        c = per_rule[p.rule_id]
        hits = [g for g in gt_by_key.get((p.clip, p.rule_id), [])
                if p.start_s <= g.end_s + tol_s and p.end_s >= g.start_s - tol_s]
        free = [g for g in hits if g not in matched]
        if free:
            g = min(free, key=lambda g: abs(g.start_s - p.start_s))
            matched.add(g)
            c.tp += 1
            c.latencies.append(p.confirm_s - g.start_s)
        else:
            c.fp += 1
            if hits:
                c.duplicates += 1
    for g in gts:
        if g not in matched:
            per_rule[g.rule_id].fn += 1
    return dict(per_rule)


def summarize(per_rule: dict[str, Counts], hours: float) -> dict[str, float]:
    total = Counts()
    for c in per_rule.values():
        total.add(c)
    return {
        "tp": total.tp,
        "fp": total.fp,
        "duplicates": total.duplicates,
        "fn": total.fn,
        "precision": total.precision,
        "recall": total.recall,
        "f1": total.f1,
        "false_alarms_per_hour": total.fp / hours if hours > 0 else 0.0,
        "latency_mean_s": statistics.fmean(total.latencies) if total.latencies else float("nan"),
        "latency_median_s": statistics.median(total.latencies) if total.latencies else float("nan"),
    }
