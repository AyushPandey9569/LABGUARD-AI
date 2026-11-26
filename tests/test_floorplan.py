import numpy as np

from labguard.config import PROJECT_ROOT
from labguard.floorplan import Camera, FloorPlan, Room


def plan():
    return FloorPlan.load(PROJECT_ROOT / "configs" / "floorplan.json")


def test_calibration_points_map_exactly():
    cam = plan().cameras[0]
    out = cam.to_floor(np.array(cam.image_points, np.float32))
    assert np.allclose(out, np.array(cam.floor_points), atol=1e-3)


def test_perspective_far_points_spread_more():
    cam = plan().cameras[0]
    near = cam.to_floor(np.array([[0.4, 0.95], [0.6, 0.95]]))
    far = cam.to_floor(np.array([[0.4, 0.25], [0.6, 0.25]]))
    assert abs(far[1, 0] - far[0, 0]) > abs(near[1, 0] - near[0, 0])  # same image width covers more floor far away
    assert far[0, 1] > near[0, 1]  # higher in the image = further from the camera


def test_projection_stays_in_camera_room():
    p = plan()
    cam = p.cameras[0]
    xy = p.project(cam, np.array([[0.5, 0.0], [-0.5, 1.0]]))  # above the horizon / off-image
    room = p.room_at(cam.x, cam.y)
    assert room.name == "Chemistry Lab A"
    assert all(room.contains(x, y) for x, y in xy)


def test_room_at_prefers_smallest_room():
    p = FloorPlan("t", 10, 10, [Room("Hall", 0, 0, 10, 10, "corridor"), Room("Lab", 2, 2, 3, 3)], [])
    assert p.room_at(3, 3).name == "Lab" and p.room_at(8, 8).name == "Hall" and p.room_at(20, 20) is None


def test_zone_projection_and_roundtrip(tmp_path):
    p = plan()
    poly = p.project_zone(p.cameras[0], [[0, 1080], [1920, 1080], [1920, 540], [0, 540]], (1920, 1080))
    assert poly.shape == (5, 2) and np.allclose(poly[0], poly[-1])
    p.save(tmp_path / "fp.json")
    q = FloorPlan.load(tmp_path / "fp.json")
    assert [r.name for r in q.rooms] == [r.name for r in p.rooms] and q.cameras[0].id == "lab1_cam1"
    assert p.camera("unknown").id == "lab1_cam1"  # falls back to the first camera
    assert Camera("c", "c", 0, 0).homography().shape == (3, 3)
