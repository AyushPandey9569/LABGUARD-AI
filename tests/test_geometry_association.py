import numpy as np

from labguard.association.ppe import associate
from labguard.pose import geometry as geo
from labguard.pose.kinematics import KinematicsTracker
from labguard.types import HEAD, LEFT_HAND, TORSO, Detection

from conftest import make_person, upright_keypoints


def with_regions(p):
    p.regions, p.body_scale = geo.all_regions(p.keypoints, p.kp_conf, p.box, 0.5)
    return p


def test_regions_for_upright_person():
    p = with_regions(make_person(1, (100, 100, 300, 600)))
    assert {HEAD, TORSO, LEFT_HAND} <= set(p.regions)
    hx1, hy1, hx2, hy2 = p.regions[HEAD]
    assert hy2 < 200 and hx1 > 100 and hx2 < 300  # head near the top of the box


def test_head_not_observable_when_face_hidden():
    p = with_regions(make_person(1, (100, 100, 300, 600), hidden=(0, 1, 2, 3, 4)))
    assert HEAD not in p.regions


def test_torso_angle_upright_vs_lying():
    box = (100, 100, 300, 600)
    kps = upright_keypoints(box)
    kpc = np.full(17, 0.9)
    assert geo.torso_angle_deg(kps, kpc, 0.5) < 10
    lying = kps[:, ::-1].copy()  # swap x/y -> body horizontal
    assert geo.torso_angle_deg(lying, kpc, 0.5) > 80


def test_goggles_go_to_the_right_head_when_people_overlap():
    a = with_regions(make_person(1, (100, 100, 300, 600)))
    b = with_regions(make_person(2, (220, 120, 420, 620)))  # overlapping boxes
    hb = b.regions[HEAD]
    goggles = Detection("goggles", 0.8, (hb[0] + 5, hb[1] + 5, hb[2] - 5, hb[1] + 25))
    left = associate([a, b], [goggles])
    assert left == []
    assert a.best("goggles") == 0 and b.best("goggles", (HEAD,)) == 0.8


def test_unrelated_detection_stays_unassigned():
    a = with_regions(make_person(1, (100, 100, 300, 600)))
    far = Detection("phone", 0.9, (1500, 50, 1530, 90))
    assert associate([a], [far]) == [far]


def test_kinematics_speed_in_body_heights():
    k = KinematicsTracker(window_s=0.5)
    assert k.update(1, 0.0, (0, 0), 500) is None
    speed = None
    for i in range(1, 11):  # moves 100 px per 0.1 s = 1000 px/s = 2 body-heights/s
        speed = k.update(1, i * 0.1, (i * 100, 0), 500)
    assert abs(speed - 2.0) < 0.05
