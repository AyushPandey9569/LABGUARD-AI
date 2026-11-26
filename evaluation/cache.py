"""Run the neural networks once per clip and cache their raw outputs.

The ablation study replays the same cached detections through every variant
(A-D), so differences between variants come only from the reasoning layer -
and replaying takes seconds instead of re-running YOLO four times.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from labguard.config import AppConfig
from labguard.types import Box, Detection, PersonObservation

CACHE_DIR = Path("data") / "eval_cache"


@dataclass(frozen=True)
class CachedPerson:
    track_id: int
    box: Box
    conf: float
    keypoints: np.ndarray
    kp_conf: np.ndarray

    def fresh(self) -> PersonObservation:
        """A new mutable observation (the pipeline fills in regions, items, zones)."""
        return PersonObservation(self.track_id, self.box, self.conf, self.keypoints.copy(), self.kp_conf.copy())


@dataclass
class ClipCache:
    clip: str
    fps: float
    width: int
    height: int
    classes: frozenset[str]  # canonical classes the detectors could produce
    frames: list[tuple[float, list[CachedPerson], list[Detection]]]

    @property
    def duration_s(self) -> float:
        return len(self.frames) / self.fps if self.fps else 0.0


def model_signature(cfg: AppConfig) -> str:
    """Cache key: changes when weights, image sizes or thresholds change."""
    keys = ["models", "tracking", "device"]
    blob = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def cache_path(clip: Path, cfg: AppConfig) -> Path:
    return cfg.root / CACHE_DIR / f"{clip.stem}_{model_signature(cfg)}.pkl"


def build_cache(clip: Path, cfg: AppConfig, person_source, item_sources) -> ClipCache:
    import cv2

    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if hasattr(person_source, "reset"):
        person_source.reset()  # tracks must not carry over between clips
    frames = []
    w = h = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        persons = person_source.track(frame)
        dets: list[Detection] = []
        for src in item_sources:
            dets.extend(src.detect(frame, [p.box for p in persons]))
        frames.append((idx / fps, [CachedPerson(p.track_id, p.box, p.conf, p.keypoints, p.kp_conf)
                                   for p in persons], dets))
        idx += 1
    cap.release()
    classes = frozenset().union(*(s.canonical_classes for s in item_sources)) if item_sources else frozenset()
    return ClipCache(clip.name, fps, w, h, classes, frames)


def load_or_build(clip: Path, cfg: AppConfig, models_factory) -> ClipCache:
    """``models_factory()`` returns (person_source, item_sources); called only on a cache miss."""
    path = cache_path(clip, cfg)
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    person_source, item_sources = models_factory()
    cache = build_cache(clip, cfg, person_source, item_sources)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(cache, f)
    return cache


class ReplayPersons:
    def __init__(self) -> None:
        self.current: list[CachedPerson] = []

    def track(self, frame) -> list[PersonObservation]:
        return [p.fresh() for p in self.current]


class ReplayItems:
    def __init__(self, classes: frozenset[str]) -> None:
        self._classes = classes
        self.current: list[Detection] = []

    @property
    def canonical_classes(self) -> frozenset[str]:
        return self._classes

    def detect(self, frame, person_boxes=None) -> list[Detection]:
        return list(self.current)


def iter_frames(cache: ClipCache) -> Iterator[tuple[float, list[CachedPerson], list[Detection]]]:
    yield from cache.frames
