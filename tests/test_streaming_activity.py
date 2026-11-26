import urllib.request

import numpy as np

from labguard.pose.activity import IN_VIEW, LYING, RUNNING, SEATED, STANDING, WALKING, classify
from labguard.streaming import MJPEGServer, wait_for_frame

from conftest import make_person, upright_keypoints


def test_mjpeg_stream_serves_frames():
    srv = MJPEGServer(port=8799)
    assert srv.start()
    try:
        srv.update(np.full((480, 640, 3), 120, np.uint8))
        assert wait_for_frame(srv.url)
        with urllib.request.urlopen(srv.url, timeout=3) as r:
            assert "multipart/x-mixed-replace" in r.headers["Content-Type"]
            srv.update(np.full((480, 640, 3), 30, np.uint8))
            chunk = r.read(400)
        assert b"--labguardframe" in chunk and b"image/jpeg" in chunk
    finally:
        srv.stop()


def test_activity_labels():
    box = (100, 100, 300, 700)
    p = make_person(1, box)
    p.speed_bh_per_s = 0.05
    assert classify(p) == STANDING
    p.speed_bh_per_s = 0.6
    assert classify(p) == WALKING
    p.speed_bh_per_s = 2.0
    assert classify(p) == RUNNING

    close_up = make_person(2, box, hidden=(11, 12, 13, 14, 15, 16))
    close_up.speed_bh_per_s = 3.0  # fast movement of a partial body is not running
    assert classify(close_up) == IN_VIEW

    seated = upright_keypoints(box)
    seated[13] = (seated[11][0] + 150, seated[11][1] + 10)  # knees forward, level with hips
    seated[14] = (seated[12][0] + 150, seated[12][1] + 10)
    s = make_person(3, box, kps=seated)
    s.speed_bh_per_s = 0.0
    assert classify(s) == SEATED

    up = upright_keypoints((0, 0, 200, 600))
    lying = np.stack([up[:, 1] + 100, up[:, 0] + 500], axis=1).astype(np.float32)
    assert classify(make_person(4, (100, 500, 700, 700), kps=lying)) == LYING
