import numpy as np

from smartcam.static_map import GRID, StaticMap

BOX = (0.40, 0.40, 0.50, 0.50)


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "static_map" / "cam.npz"
    sm = StaticMap(path, hot_threshold=1)
    sm.add(BOX, now=1000.0)
    sm.save()
    again = StaticMap(path, hot_threshold=1)
    assert again.is_hot(BOX, now=1000.0)
    assert not (path.parent / "cam.npz.tmp").exists()   # swapped into place


def test_truncated_file_starts_empty_and_is_set_aside(tmp_path):
    path = tmp_path / "cam.npz"
    sm = StaticMap(path, hot_threshold=1)
    sm.add(BOX, now=1000.0)
    sm.save()
    data = path.read_bytes()
    path.write_bytes(data[: len(data) * 3 // 4])   # what a power cut mid-save leaves

    again = StaticMap(path, hot_threshold=1)

    assert again.heat.shape == GRID and not again.heat.any()
    assert not path.exists()
    assert (tmp_path / "cam.npz.corrupt").read_bytes() == data[: len(data) * 3 // 4]
    again.add(BOX, now=2000.0)
    again.save()   # and it saves a good map again
    assert StaticMap(path, hot_threshold=1).is_hot(BOX, now=2000.0)


def test_wrong_grid_starts_empty(tmp_path):
    path = tmp_path / "cam.npz"
    np.savez(path, heat=np.ones((4, 4), np.float32), updated=1.0)
    assert not StaticMap(path).heat.any()
    assert (tmp_path / "cam.npz.corrupt").exists()
