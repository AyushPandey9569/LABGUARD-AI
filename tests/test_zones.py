import json

from labguard.zones import ZoneManager


def test_point_in_polygon(zones):
    assert zones.ids_at((1700, 500)) == {"Z1"}
    assert zones.ids_at((400, 800), "hazard") == {"Z2"}
    assert zones.ids_at((1000, 100)) == set()


def test_rescale_to_720p(zones):
    zones.set_frame_size(1280, 720)
    assert zones.ids_at((1700 * 2 / 3, 500 * 2 / 3)) == {"Z1"}
    assert zones.ids_at((1700, 500)) == set()  # outside the 1280-wide frame


def test_save_and_load_roundtrip(zones, tmp_path):
    path = tmp_path / "z.json"
    zones.save(path)
    loaded = ZoneManager.from_file(path)
    assert [z.id for z in loaded.zones] == ["Z1", "Z2"]
    assert json.loads(path.read_text())["frame_size"] == [1920, 1080]


def test_missing_file_gives_empty_manager(tmp_path):
    assert ZoneManager.from_file(tmp_path / "nope.json").zones == []
