"""Attach PPE / object detections to tracked people.

Each detection is matched against the body regions where that class is
expected (goggles -> head, lab coat -> torso, gloves -> hands ...) and goes
to the single person/region with the highest overlap. If no person has the
relevant region visible, a weaker fallback assigns it to the person box that
contains it (region "body"), so evidence is not thrown away.
"""

from __future__ import annotations

from labguard.types import BODY, HANDS, HEAD, TORSO, AssignedItem, Detection, PersonObservation
from labguard.utils.boxes import center, contains_point, overlap_min

EXPECTED_REGIONS: dict[str, tuple[str, ...]] = {
    "goggles": (HEAD,),
    "no_goggles": (HEAD,),
    "lab_coat": (TORSO,),
    "no_lab_coat": (TORSO,),
    "gloves": HANDS,
    "no_gloves": HANDS,
    "phone": (*HANDS, HEAD),
    "cup_bottle": (*HANDS, HEAD),
    "food": (*HANDS, HEAD),
}


def associate(
    persons: list[PersonObservation],
    detections: list[Detection],
    min_overlap: float = 0.3,
) -> list[Detection]:
    """Fill ``person.items`` in place. Returns detections that matched nobody."""
    unassigned: list[Detection] = []
    for det in detections:
        regions = EXPECTED_REGIONS.get(det.cls)
        if regions is None:
            unassigned.append(det)
            continue

        best: tuple[float, PersonObservation, str] | None = None
        for person in persons:
            for region in regions:
                rbox = person.regions.get(region)
                if rbox is None:
                    continue
                score = overlap_min(det.box, rbox)
                if score >= min_overlap and (best is None or score > best[0]):
                    best = (score, person, region)

        if best is None:
            best = _fallback(persons, det, min_overlap)

        if best is None:
            unassigned.append(det)
        else:
            score, person, region = best
            person.items.append(AssignedItem(det, region, score))
    return unassigned


def _fallback(
    persons: list[PersonObservation], det: Detection, min_overlap: float
) -> tuple[float, PersonObservation, str] | None:
    cx, cy = center(det.box)
    best: tuple[float, PersonObservation, str] | None = None
    for person in persons:
        if not contains_point(person.box, cx, cy):
            continue
        score = overlap_min(det.box, person.box) * 0.5  # weaker than a region match
        if score >= min_overlap * 0.5 and (best is None or score > best[0]):
            best = (score, person, BODY)
    return best
