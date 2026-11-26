from labguard.scoring.risk import RiskConfig, RiskScorer

SEV = {"V1_no_goggles": 0.7, "V8_fall": 1.0, "V9_running": 0.4}


def scorer():
    return RiskScorer(RiskConfig(), SEV, {"V8_fall": "CRITICAL"})


def test_max_raw():
    assert RiskConfig().max_raw == 6.0


def test_documented_examples():
    s = scorer()
    # 60 s saturates duration_factor at 2.0: 0.7 x 2 x 1.5 x 1 = 2.1 -> 35
    assert s.score("V1_no_goggles", 60, in_hazard=True, repeats=0) == (35, "MEDIUM")
    assert s.score("V1_no_goggles", 60, in_hazard=True, repeats=4) == (70, "HIGH")
    # 30 s: duration_factor 1.5 -> 0.7 x 1.5 x 1.5 = 1.575 -> 26
    assert s.score("V1_no_goggles", 30, in_hazard=True, repeats=0) == (26, "MEDIUM")


def test_monotonic_in_duration_and_capped():
    s = scorer()
    a, _ = s.score("V1_no_goggles", 0, True, 0)
    b, _ = s.score("V1_no_goggles", 30, True, 0)
    c, _ = s.score("V1_no_goggles", 60, True, 0)
    d, _ = s.score("V1_no_goggles", 6000, True, 0)
    assert a < b < c and c == d


def test_fall_forced_critical():
    score, level = scorer().score("V8_fall", 0, False, 0)
    assert level == "CRITICAL" and score >= 75


def test_repeat_counting_window():
    s = scorer()
    assert s.register_confirmation("V1_no_goggles", 3, 0) == 0
    assert s.register_confirmation("V1_no_goggles", 3, 100) == 1
    assert s.register_confirmation("V1_no_goggles", 4, 100) == 0  # other person
    assert s.register_confirmation("V1_no_goggles", 3, 100 + 3601) == 0  # earlier ones expired
