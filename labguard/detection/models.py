"""Ultralytics YOLO wrappers.

Design choice: the *pose* model both finds and tracks people (ByteTrack on
its person boxes), so person boxes, keypoints and track IDs come from one
forward pass and always agree. Object/PPE detectors only look for items.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from labguard.config import normalize_class_name
from labguard.types import Box, Detection, PersonObservation
from labguard.utils.boxes import clip, expand

log = logging.getLogger(__name__)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class PoseTracker:
    """Person detection + 17 keypoints + ByteTrack IDs."""

    def __init__(self, weights: str, imgsz: int, conf: float, device: str, half: bool, tracker: str) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.half = half and device != "cpu"
        self.tracker = tracker

    def track(self, frame: np.ndarray) -> list[PersonObservation]:
        result = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            half=self.half,
            classes=[0],
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().tolist()
        confs = boxes.conf.cpu().numpy()
        kps = result.keypoints.xy.cpu().numpy()
        kpc = (
            result.keypoints.conf.cpu().numpy()
            if result.keypoints.conf is not None
            else np.ones(kps.shape[:2], dtype=np.float32)
        )
        persons = []
        for i, tid in enumerate(ids):
            box: Box = tuple(float(v) for v in xyxy[i])  # type: ignore[assignment]
            persons.append(PersonObservation(int(tid), box, float(confs[i]), kps[i], kpc[i]))
        return persons

    def reset(self) -> None:
        """Clear tracker state (call between independent video files)."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()


class ObjectDetector:
    """YOLO detector whose class names are mapped to canonical LabGuard classes."""

    def __init__(
        self,
        name: str,
        weights: str | Path,
        imgsz: int,
        conf: float,
        device: str,
        half: bool,
        class_map: dict[str, str],
        mode: str = "full",
        crop_padding: float = 0.15,
    ) -> None:
        from ultralytics import YOLO

        self.name = name
        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.half = half and device != "cpu"
        self.mode = mode
        self.crop_padding = crop_padding
        names: dict[int, str] = self.model.names
        self.id_to_cls = {
            i: class_map[normalize_class_name(n)] for i, n in names.items() if normalize_class_name(n) in class_map
        }
        if not self.id_to_cls:
            log.warning("[%s] none of the model classes %s match the class map", name, list(names.values()))
        else:
            log.info("[%s] provides %s (mode=%s)", name, sorted(set(self.id_to_cls.values())), mode)

    @property
    def canonical_classes(self) -> frozenset[str]:
        return frozenset(self.id_to_cls.values())

    def _predict(self, source: np.ndarray | list[np.ndarray]) -> list:
        return self.model.predict(
            source,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            half=self.half,
            classes=list(self.id_to_cls) or None,
            verbose=False,
        )

    def _to_detections(self, result, dx: float = 0.0, dy: float = 0.0) -> list[Detection]:
        out = []
        if result.boxes is None:
            return out
        for xyxy, conf, cls_id in zip(
            result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.int().cpu().tolist()
        ):
            cls = self.id_to_cls.get(cls_id)
            if cls is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            out.append(Detection(cls, float(conf), (x1 + dx, y1 + dy, x2 + dx, y2 + dy)))
        return out

    def detect(self, frame: np.ndarray, person_boxes: list[Box] | None = None) -> list[Detection]:
        if not self.id_to_cls:
            return []
        if self.mode != "crops":
            return self._to_detections(self._predict(frame)[0])
        if not person_boxes:
            return []
        # Crop mode: each person is upscaled to the model input size, so goggles
        # that are ~15 px at 5 m become ~60 px. Big recall gain for small PPE.
        h, w = frame.shape[:2]
        crops, offsets = [], []
        for box in person_boxes:
            x1, y1, x2, y2 = (int(v) for v in clip(expand(box, self.crop_padding), w, h))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crops.append(np.ascontiguousarray(frame[y1:y2, x1:x2]))
            offsets.append((x1, y1))
        if not crops:
            return []
        dets: list[Detection] = []
        for result, (dx, dy) in zip(self._predict(crops), offsets):
            dets.extend(self._to_detections(result, dx, dy))
        return _dedupe(dets)


def _dedupe(dets: list[Detection], iou_thr: float = 0.6) -> list[Detection]:
    """Overlapping person crops can detect the same item twice; keep the best."""
    from labguard.utils.boxes import iou

    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: d.conf, reverse=True):
        if all(not (k.cls == d.cls and iou(k.box, d.box) > iou_thr) for k in kept):
            kept.append(d)
    return kept
