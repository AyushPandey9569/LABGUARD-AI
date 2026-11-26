from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labguard.types import PersonObservation  # noqa: E402
from labguard.zones import Zone, ZoneManager  # noqa: E402


def upright_keypoints(box: tuple[float, float, float, float]) -> np.ndarray:
    """Plausible COCO-17 keypoints for a standing person filling ``box``."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2

    def p(fx: float, fy: float) -> list[float]:
        return [cx + fx * w, y1 + fy * h]

    return np.array([
        p(0, 0.07),                 # nose
        p(-0.04, 0.05), p(0.04, 0.05),   # eyes
        p(-0.08, 0.06), p(0.08, 0.06),   # ears
        p(-0.2, 0.2), p(0.2, 0.2),       # shoulders
        p(-0.28, 0.37), p(0.28, 0.37),   # elbows
        p(-0.3, 0.52), p(0.3, 0.52),     # wrists
        p(-0.12, 0.55), p(0.12, 0.55),   # hips
        p(-0.12, 0.76), p(0.12, 0.76),   # knees
        p(-0.12, 0.98), p(0.12, 0.98),   # ankles
    ], dtype=np.float32)


def make_person(track_id: int, box: tuple[float, float, float, float],
                kps: np.ndarray | None = None, conf: float = 0.9,
                hidden: tuple[int, ...] = ()) -> PersonObservation:
    kps = upright_keypoints(box) if kps is None else kps
    kpc = np.full(17, 0.9, dtype=np.float32)
    for i in hidden:
        kpc[i] = 0.0
    return PersonObservation(track_id, box, conf, kps, kpc)


@pytest.fixture(autouse=True)
def _ignore_local_settings(monkeypatch, tmp_path):
    """Tests use the shipped defaults, not settings saved from the app (configs/local.yaml)."""
    import labguard.config as config

    monkeypatch.setattr(config, "LOCAL_OVERRIDES", tmp_path / "no_local.yaml")


@pytest.fixture
def zones() -> ZoneManager:
    return ZoneManager(
        [
            Zone("Z1", "Cabinet", "restricted", np.array([[1500, 0], [1920, 0], [1920, 1080], [1500, 1080]])),
            Zone("Z2", "Bench", "hazard", np.array([[0, 600], [800, 600], [800, 1080], [0, 1080]])),
        ],
        (1920, 1080),
    )
