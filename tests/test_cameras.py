import copy

import pytest

from labguard.cameras import apply_camera, camera_list, get_camera
from labguard.config import load_config


def test_default_config_has_one_camera():
    cams = camera_list(load_config())
    assert [c.id for c in cams] == ["cam1"] and cams[0].source == 1 and cams[0].stream_port == 8765


def test_multiple_cameras_get_own_zones_ports_and_live_dirs():
    cfg = load_config()
    cfg.raw["cameras"] = [
        {"id": "cam1", "name": "Lab A", "source": 1},
        {"id": "cam2", "name": "Store", "source": "rtsp://10.0.0.5/stream"},
        {"id": "cam3", "name": "Clip", "source": "clip.mp4", "stream_port": 9000},
    ]
    cams = camera_list(cfg)
    assert [c.source_type for c in cams] == ["webcam", "rtsp", "file"]
    assert [c.stream_port for c in cams] == [8765, 8766, 9000]
    assert cams[1].zones_file == "configs/zones_cam2.json"
    c2 = apply_camera(cfg, cams[1])
    assert c2.get("source.uri") == "rtsp://10.0.0.5/stream" and c2.get("zones_file") == "configs/zones_cam2.json"
    assert c2.get("live_dir") == "data/live/cam2" and c2.get("streaming.port") == 8766
    assert c2.get("camera.id") == "cam2"
    assert cfg.get("camera") is None  # original config untouched


def test_unknown_and_duplicate_cameras_rejected():
    cfg = load_config()
    with pytest.raises(KeyError):
        get_camera(cfg, "nope")
    bad = copy.deepcopy(cfg)
    bad.raw["cameras"] = [{"id": "a", "source": 0}, {"id": "a", "source": 1}]
    with pytest.raises(ValueError):
        camera_list(bad)


def test_legacy_config_without_camera_list():
    cfg = load_config()
    cfg.raw.pop("cameras")
    cams = camera_list(cfg)
    assert len(cams) == 1 and cams[0].id == "cam1" and cams[0].source == cfg.get("source.uri")
