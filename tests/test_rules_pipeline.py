import numpy as np

from labguard.config import AppConfig, load_config, normalize_class_name
from labguard.pipeline import LabGuardPipeline
from labguard.reasoning.rules import RULE_REGISTRY, SceneContext, build_rules
from labguard.reasoning.temporal import EngineEventKind
from labguard.types import HEAD, Detection

from conftest import make_person, upright_keypoints


class FakePersons:
    def __init__(self):
        self.next = []

    def track(self, frame):
        return self.next


class FakeItems:
    def __init__(self, classes):
        self._classes = frozenset(classes)
        self.next = []

    @property
    def canonical_classes(self):
        return self._classes

    def detect(self, frame, person_boxes=None):
        return self.next


def test_all_nine_rules_registered():
    assert len(RULE_REGISTRY) == 9


def test_default_config_loads_and_maps_names():
    cfg = load_config()
    assert set(cfg.rules) == set(RULE_REGISTRY)
    assert cfg.class_map("ppe")[normalize_class_name("NO-Goggles")] == "no_goggles"
    assert cfg.class_map("coco")["cell phone"] == "phone"


def test_ppe_rules_disabled_without_ppe_model():
    cfg = load_config()
    rules = build_rules(cfg.rules, frozenset({"phone", "cup_bottle", "food"}))
    ids = {r.rule_id for r in rules}
    assert "V1_no_goggles" not in ids and "V7_phone_hazard" in ids and "V8_fall" in ids


def _pipeline(zones, classes=("goggles", "no_goggles", "phone", "cup_bottle", "food")):
    cfg = load_config()
    persons, items = FakePersons(), FakeItems(classes)
    pl = LabGuardPipeline(cfg, persons, [items], zones=zones)
    pl.after_hours_mode = "off"
    return pl, persons, items


def run_frames(pl, persons, items, make, seconds, fps=10, start=0.0):
    events, ts = [], start
    for _ in range(int(seconds * fps)):
        persons.next, items.next = make()
        res = pl.process_observations(persons.next, items.next, ts)
        events += res.engine_events
        ts += 1 / fps
    return events, ts


def test_restricted_zone_end_to_end(zones):
    pl, persons, items = _pipeline(zones)
    def inside():
        p = make_person(7, (1600, 300, 1800, 900))
        # goggles on, so only the zone rule should fire
        return [p], [Detection("goggles", 0.9, (1680, 320, 1720, 345))]
    events, _ = run_frames(pl, persons, items, inside, 3)
    confirmed = [e.event for e in events if e.kind is EngineEventKind.CONFIRMED]
    assert [e.rule_id for e in confirmed] == ["V4_restricted_zone"]
    assert "Cabinet" in confirmed[0].detail
    assert "Z1" in confirmed[0].zone_ids


def test_missing_goggles_then_put_on(zones):
    pl, persons, items = _pipeline(zones)
    # absence alone is not a violation any more (goggles recall 0.79): head visible, nothing detected
    nothing = lambda: ([make_person(3, (1000, 100, 1200, 700))], [])
    events, ts = run_frames(pl, persons, items, nothing, 4)
    assert not [e for e in events if e.event.rule_id == "V1_no_goggles"]
    # an explicit no_goggles detection on the head is
    no_g = lambda: ([make_person(3, (1000, 100, 1200, 700))], [Detection("no_goggles", 0.9, (1080, 120, 1120, 145))])
    events, ts = run_frames(pl, persons, items, no_g, 4, start=ts)
    assert [e.event.rule_id for e in events if e.kind is EngineEventKind.CONFIRMED] == ["V1_no_goggles"]

    def with_g():
        p = make_person(3, (1000, 100, 1200, 700))
        return [p], [Detection("goggles", 0.85, (1080, 120, 1120, 145))]
    events, _ = run_frames(pl, persons, items, with_g, 4, start=ts)
    resolved = [e for e in events if e.kind is EngineEventKind.RESOLVED]
    assert len(resolved) == 1 and resolved[0].event.end_reason == "compliant"


def test_session_mode_off_disables_goggles(zones):
    pl, persons, items = _pipeline(zones)
    pl.practical_session = False
    no_g = lambda: ([make_person(3, (1000, 100, 1200, 700))], [Detection("no_goggles", 0.9, (1080, 120, 1120, 145))])
    events, _ = run_frames(pl, persons, items, no_g, 6)
    assert not [e for e in events if e.event.rule_id == "V1_no_goggles"]


def test_phone_only_counts_at_hazard_zone(zones):
    pl, persons, items = _pipeline(zones)

    def phone_at(box):
        def make():
            p = make_person(5, box)
            wx, wy = upright_keypoints(box)[9]
            return [p], [Detection("phone", 0.8, (wx - 8, wy - 8, wx + 8, wy + 8)),
                         Detection("goggles", 0.9, (0, 0, 1, 1))]
        return make

    away, _ = run_frames(pl, persons, items, phone_at((1000, 100, 1200, 500)), 5)  # feet at y=500, not hazard
    assert not [e for e in away if e.event.rule_id == "V7_phone_hazard"]
    near, _ = run_frames(pl, persons, items, phone_at((300, 300, 500, 900)), 5, start=10)
    assert [e.event.rule_id for e in near if e.kind is EngineEventKind.CONFIRMED
            and e.event.rule_id == "V7_phone_hazard"] == ["V7_phone_hazard"]


def test_fall_detection_is_critical(zones):
    pl, persons, items = _pipeline(zones, classes=())
    def lying():
        upright = upright_keypoints((0, 0, 200, 600))
        kps = np.stack([upright[:, 1] + 900, upright[:, 0] + 700], axis=1).astype(np.float32)
        return [make_person(9, (900, 700, 1500, 900), kps=kps)], []
    events, _ = run_frames(pl, persons, items, lying, 3)
    falls = [e.event for e in events if e.event.rule_id == "V8_fall"]
    assert falls and falls[0].level == "CRITICAL"


def test_close_up_head_and_shoulders_is_not_a_fall(zones):
    """Regression: sitting at a laptop webcam gives a wide head-and-shoulders box."""
    pl, persons, items = _pipeline(zones, classes=())
    box = (100, 100, 1200, 720)  # w/h = 1.77, cut off by the frame bottom (real case was 1.5-1.6)
    hidden = (11, 12, 13, 14, 15, 16)  # hips, knees, ankles out of view
    kps = upright_keypoints((400, 100, 900, 1300))  # a big upright person, mostly off-frame
    events, _ = run_frames(pl, persons, items, lambda: ([make_person(1, box, kps=kps, hidden=hidden)], []), 5)
    assert not [e for e in events if e.event.rule_id == "V8_fall"]


def test_running_detected_walking_not(zones):
    pl, persons, items = _pipeline(zones, classes=())
    state = {"x": 1000.0}

    def mover(step):
        def make():
            state["x"] += step
            x = state["x"]
            return [make_person(4, (x, 100, x + 150, 550))], []
        return make

    walk, ts = run_frames(pl, persons, items, mover(30), 4)  # 300 px/s / 450 px = 0.67 bh/s
    assert not [e for e in walk if e.event.rule_id == "V9_running"]
    run_, _ = run_frames(pl, persons, items, mover(-110), 3, start=ts)  # 1100 px/s = 2.4 bh/s
    assert [e.event.rule_id for e in run_ if e.kind is EngineEventKind.CONFIRMED] == ["V9_running"]


def test_close_up_movement_is_not_running(zones):
    """Regression: seated at a laptop webcam, leaning moves a partial box quickly."""
    pl, persons, items = _pipeline(zones, classes=())
    state = {"x": 300.0}

    def leaning():
        state["x"] += 120 if int(state["x"]) % 2 == 0 else -100
        x = state["x"]
        kps = upright_keypoints((x, 100, x + 600, 1600))
        return [make_person(1, (x, 100, x + 600, 720), kps=kps, hidden=(11, 12, 13, 14, 15, 16))], []

    events, _ = run_frames(pl, persons, items, leaning, 4)
    assert not [e for e in events if e.event.rule_id == "V9_running"]


def test_background_bottle_behind_head_is_not_drinking(zones):
    """Regression: a bottle on a shelf behind a close-up head, hands down on the desk."""
    pl, persons, items = _pipeline(zones)

    def make():
        box = (500, 50, 1100, 720)
        kps = upright_keypoints((500, 50, 1100, 1500))  # big upright person; wrists near the bottom edge
        p = make_person(2, box, kps=kps, hidden=(11, 12, 13, 14, 15, 16))
        hx, hy = kps[0]
        return [p], [Detection("cup_bottle", 0.7, (hx + 20, hy - 60, hx + 60, hy + 20)),
                     Detection("goggles", 0.9, (hx - 30, hy - 30, hx + 30, hy))]
    events, _ = run_frames(pl, persons, items, make, 4)
    assert not [e for e in events if e.event.rule_id == "V6_eat_drink"]


def test_lone_worker_after_hours(zones):
    pl, persons, items = _pipeline(zones, classes=())
    pl.after_hours_mode = "on"
    events, _ = run_frames(pl, persons, items, lambda: ([make_person(1, (1000, 100, 1200, 700))], []), 61)
    assert [e.event.rule_id for e in events if e.kind is EngineEventKind.CONFIRMED] == ["V5_lone_worker"]


def test_drinking_from_bottle_at_face(zones):
    pl, persons, items = _pipeline(zones)
    def drinking():
        kps = upright_keypoints((1000, 100, 1200, 700))
        kps[10] = (1105, 185)  # right hand raised, holding the bottle at the mouth
        p = make_person(2, (1000, 100, 1200, 700), kps=kps)
        # bottle overlapping the face
        return [p], [Detection("cup_bottle", 0.7, (1090, 130, 1115, 175)),
                     Detection("goggles", 0.9, (1080, 120, 1120, 140))]
    events, _ = run_frames(pl, persons, items, drinking, 4)
    assert "V6_eat_drink" in [e.event.rule_id for e in events if e.kind is EngineEventKind.CONFIRMED]


def test_exclusion_zone_ignores_people_inside_it():
    import numpy as np
    from labguard.zones import Zone, ZoneManager

    zm = ZoneManager([Zone("X", "Toy shelf", "excluded", np.array([[1500, 0], [1920, 0], [1920, 1080], [1500, 1080]])),
                      Zone("R", "Cabinet", "restricted", np.array([[1500, 0], [1920, 0], [1920, 1080], [1500, 1080]]))],
                     (1920, 1080))
    pl, persons, items = _pipeline(zm, classes=())
    events, _ = run_frames(pl, persons, items, lambda: ([make_person(7, (1600, 300, 1800, 800))], []), 3)
    assert events == []                                   # the "person" in the excluded area is ignored entirely
    res = pl.process_observations([make_person(8, (200, 300, 400, 800))], [], 10.0)
    assert [p.track_id for p in res.persons] == [8]       # people elsewhere are unaffected
