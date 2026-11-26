from labguard.reasoning.rules import Signal
from labguard.reasoning.temporal import EngineEventKind, State, TemporalParams, TemporalReasoningEngine
from labguard.types import SCENE_TRACK_ID

FPS = 10
P = TemporalParams(window_frames=10, min_positive_frames=7, t_confirm_s=2.0, t_clear_s=3.0,
                   t_cooldown_s=60.0, t_grace_s=2.0, t_unobservable_s=15.0)
POS, NEG, NONE = Signal(True, 0.9, "x"), Signal(False, 0.9), Signal(None)


def run(engine, signals, start=0.0, track=1, rule="R"):
    """Feed one signal per frame at 10 FPS; return (all engine events, end time)."""
    events, ts = [], start
    for s in signals:
        events += engine.update(rule, track, s, ts)
        events += engine.end_frame(ts, {track})
        ts += 1 / FPS
    return events, ts


def kinds(events):
    return [e.kind for e in events]


def test_confirms_only_after_t_confirm():
    eng = TemporalReasoningEngine({"R": P})
    events, _ = run(eng, [POS] * 15)  # 1.5 s
    assert events == [] and eng.state_of("R", 1) is State.SUSPECTED
    events, _ = run(eng, [POS] * 10, start=1.5)
    assert kinds(events) == [EngineEventKind.CONFIRMED]
    ev = events[0].event
    assert ev.start_ts == 0.0 and abs(ev.confirm_ts - 2.0) < 1e-6
    assert eng.state_of("R", 1) is State.ACTIVE


def test_single_frame_blip_is_rejected():
    eng = TemporalReasoningEngine({"R": P})
    events, _ = run(eng, [POS] + [NEG] * 5 + [POS] + [NEG] * 30)
    assert events == []
    assert eng.state_of("R", 1) is State.IDLE


def test_noisy_but_persistent_violation_confirms():
    eng = TemporalReasoningEngine({"R": P})
    pattern = [POS, POS, POS, NEG] * 10  # 75 % positive, above K/N = 70 %
    events, _ = run(eng, pattern)
    assert kinds(events) == [EngineEventKind.CONFIRMED]


def test_hysteresis_one_compliant_frame_does_not_resolve():
    eng = TemporalReasoningEngine({"R": P})
    run(eng, [POS] * 25)
    events, ts = run(eng, [NEG] * 5 + [POS] + [NEG] * 25, start=2.5)  # short compliance, then 2.5 s
    assert events == []
    events, _ = run(eng, [NEG] * 10, start=ts)
    assert kinds(events) == [EngineEventKind.RESOLVED]
    assert events[0].event.end_reason == "compliant"


def test_cooldown_reopens_instead_of_new_alert():
    eng = TemporalReasoningEngine({"R": P})
    ev1, ts = run(eng, [POS] * 25 + [NEG] * 35)
    assert kinds(ev1) == [EngineEventKind.CONFIRMED, EngineEventKind.RESOLVED]
    ev2, ts = run(eng, [POS] * 25, start=ts)  # back within 60 s
    assert kinds(ev2) == [EngineEventKind.REOPENED]
    assert ev2[0].event.event_id == ev1[0].event.event_id
    assert len(eng.history) == 1


def test_new_alert_after_cooldown():
    eng = TemporalReasoningEngine({"R": P})
    _, ts = run(eng, [POS] * 25 + [NEG] * 35)
    events, _ = run(eng, [POS] * 25, start=ts + 61)
    assert kinds(events) == [EngineEventKind.CONFIRMED]
    assert len(eng.history) == 2


def test_occlusion_grace_keeps_state():
    eng = TemporalReasoningEngine({"R": P})
    _, ts = run(eng, [POS] * 25)
    # track missing for 1.5 s (< grace)
    for i in range(15):
        assert eng.end_frame(ts + i / FPS, set()) == []
    assert eng.state_of("R", 1) is State.ACTIVE
    # missing longer than grace -> resolved as track_lost
    events = eng.end_frame(ts + 3.0, set())
    assert kinds(events) == [EngineEventKind.RESOLVED]
    assert events[0].event.end_reason == "track_lost"


def test_unobservable_frames_are_skipped_not_counted_as_compliance():
    eng = TemporalReasoningEngine({"R": P})
    run(eng, [POS] * 25)
    events, _ = run(eng, [NONE] * 50, start=2.5)  # 5 s looking away
    assert events == [] and eng.state_of("R", 1) is State.ACTIVE


def test_long_unobservable_resolves():
    eng = TemporalReasoningEngine({"R": P})
    run(eng, [POS] * 25)
    events, _ = run(eng, [NONE] * 160, start=2.5)
    assert kinds(events) == [EngineEventKind.RESOLVED]
    assert events[0].event.end_reason == "unobservable"


def test_scene_track_is_never_dropped_as_lost():
    eng = TemporalReasoningEngine({"R": P})
    ts = 0.0
    for _ in range(25):
        eng.update("R", SCENE_TRACK_ID, POS, ts)
        ts += 0.1
    assert eng.end_frame(ts + 100, set()) == []
    assert eng.state_of("R", SCENE_TRACK_ID) is State.ACTIVE


def test_frame_by_frame_baseline_alerts_immediately():
    eng = TemporalReasoningEngine({"R": TemporalParams.frame_by_frame()})
    events, _ = run(eng, [POS, NEG, POS])
    assert kinds(events) == [EngineEventKind.CONFIRMED, EngineEventKind.RESOLVED, EngineEventKind.CONFIRMED]


def test_params_from_config_override():
    p = TemporalParams.from_config({"window_frames": 15, "min_positive_frames": 10, "t_confirm_s": 2},
                                   {"t_confirm_s": 5, "severity": 0.5})
    assert p.window_frames == 15 and p.t_confirm_s == 5.0 and isinstance(p.t_confirm_s, float)
