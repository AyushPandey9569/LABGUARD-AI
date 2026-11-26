"""Face anonymisation for stored evidence and the dashboard feed.

Faces are located from the pose keypoints already computed for safety
reasoning - no separate face detector and no face recognition. When the face
keypoints are not visible, the top of the person box is blurred instead, so
every tracked person is covered.
"""

from __future__ import annotations

import cv2
import numpy as np

from labguard.types import HEAD, Box, PersonObservation
from labguard.utils.boxes import clip, expand


def face_boxes(persons: list[PersonObservation]) -> list[Box]:
    boxes: list[Box] = []
    for p in persons:
        head = p.regions.get(HEAD)
        if head is not None:
            boxes.append(expand(head, 0.15))
        else:
            x1, y1, x2, y2 = p.box
            boxes.append((x1, y1, x2, y1 + 0.18 * (y2 - y1)))
    return boxes


def blur_faces(frame: np.ndarray, persons: list[PersonObservation], method: str = "gaussian") -> np.ndarray:
    """Return a copy of ``frame`` with every person's face region anonymised."""
    out = frame.copy()
    h, w = out.shape[:2]
    for box in face_boxes(persons):
        x1, y1, x2, y2 = (int(v) for v in clip(box, w, h))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        if method == "pixelate":
            small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)), interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        else:
            k = max(15, ((x2 - x1) // 2) | 1)  # odd kernel, scales with face size
            blurred = cv2.GaussianBlur(roi, (k, k), 0)
            mask = np.zeros(roi.shape[:2], dtype=np.uint8)
            cv2.ellipse(mask, ((x2 - x1) // 2, (y2 - y1) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 255, -1)
            roi[mask > 0] = blurred[mask > 0]
    return out
