import os

import cv2
import numpy as np
import pytest
from conftest import Plant, decode

from sproutreel import measure as measure_module
from sproutreel.align import find_features
from sproutreel.make import make_video
from sproutreel.manifest import load_photos
from sproutreel.measure import measure, read_small
from sproutreel.settings import parse_settings


def quiet(*_):
    pass


def run(folder):
    return measure(load_photos(folder).photos, True, 4, quiet)


def errors(shots, truths, plant):
    """Average distance, in pixels of the small copy, from the true position."""
    w, h = plant.size
    f = shots[0].small[0] / w
    to_small = np.array([[f, 0, (f - 1) / 2], [0, f, (f - 1) / 2], [0, 0, 1]])
    points = np.array([[200, 1000, 600, 200, 1000], [150, 150, 700, 700, 700], [1] * 5]) * 1.0
    points[:2] *= f
    result = []
    for shot, truth in zip(shots, truths, strict=True):
        true = to_small @ truth @ np.linalg.inv(to_small)
        d = ((np.array(shot.transform) - true) @ points)[:2]
        result.append(np.hypot(*d).mean())
    return np.array(result)


def test_known_camera_shift_is_recovered_while_the_plant_grows(tmp_path):
    plant = Plant()
    gains = np.random.default_rng(0).uniform(0.8, 1.2, 40)
    truths = plant.shoot(tmp_path / "p", 40, gain=lambda i: gains[i])
    shots = run(tmp_path / "p").shots
    found = errors(shots, truths, plant)
    assert all(s.aligned for s in shots)
    assert found.mean() < 0.1
    assert found.max() < 0.25


def edge(profile, level=84):
    """Position, to a fraction of a pixel, where a profile first rises above a level."""
    i = int(np.argmax(profile > level))
    assert i > 0
    return i - 1 + (level - profile[i - 1]) / (profile[i] - profile[i - 1])


def pot_edges(frame):
    """Left, right and bottom edge of the pot, below the leaves. Red is 150 there, cloth 18."""
    red = frame[:, :, 2].astype(float)
    h, w = red.shape
    middle = red[:, w // 2 - 40 : w // 2 + 40].mean(1)
    bottom = h - 1 - edge(middle[::-1])
    columns = red[int(bottom) - 60 : int(bottom) - 20].mean(0)
    return edge(columns), w - 1 - edge(columns[::-1]), bottom


def test_pot_stands_still_in_the_video(tmp_path):
    """Fails if the shift is ignored, or applied in the wrong direction."""
    plant = Plant()
    plant.shoot(tmp_path / "p", 25, shake=6)
    settings = parse_settings("shadows.enabled=false\nvideo.crf=5\nstabilize.min_keep=0.8")
    summary = make_video(tmp_path / "p", tmp_path / "v.mp4", settings)
    assert 0.8 < summary.plan.kept < 1
    assert not summary.plan.filled_edges
    frames = decode(tmp_path / "v.mp4")
    pots = np.array([pot_edges(frame) for frame in frames])
    assert np.ptp(pots, axis=0).max() < 0.5


def test_dark_photo_gets_a_position_between_its_neighbours(tmp_path):
    plant = Plant()
    plant.shoot(tmp_path / "p", 12)
    cv2.imwrite(str(tmp_path / "p/p005.jpg"), np.zeros((800, 1200, 3), np.uint8))
    os.utime(tmp_path / "p/p005.jpg", (1005, 1005))
    shots = run(tmp_path / "p").shots
    assert [s.key for s in shots if not s.aligned] == ["p005.jpg"]
    middle = (np.array(shots[4].transform) + np.array(shots[6].transform)) / 2
    assert np.allclose(shots[5].transform, middle, atol=1e-3)


def test_moved_camera_starts_a_new_position(tmp_path):
    plant = Plant()
    plant.shoot(tmp_path / "p", 24)
    for i in range(12, 24):
        path = tmp_path / f"p/p{i:03d}.jpg"
        cv2.imwrite(str(path), np.roll(cv2.imread(str(path)), (0, -300), (0, 1)))
        os.utime(path, (1000 + i, 1000 + i))
    shots = run(tmp_path / "p").shots
    assert [s.segment for s in shots] == [0] * 12 + [1] * 12
    assert all(s.aligned for s in shots)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_very_short_series(tmp_path, count):
    Plant().shoot(tmp_path / "p", count)
    assert make_video(tmp_path / "p", tmp_path / "v.mp4").frames == count
    assert len(decode(tmp_path / "v.mp4")) == count


@pytest.mark.parametrize("neighbours_match", [True, False])
def test_photo_that_does_not_match_the_reference(tmp_path, monkeypatch, neighbours_match):
    """The photo before it helps to place it. Only without that help is its position estimated."""
    plant = Plant()
    truths = plant.shoot(tmp_path / "p", 30, shake=8)
    photos = load_photos(tmp_path / "p").photos
    odd, first = (find_features(read_small(photos[i].file)[0]).points for i in (24, 0))
    real = measure_module.rough_align

    def rough_align(reference, other):
        if np.array_equal(other.points, odd):
            if not neighbours_match or np.array_equal(reference.points, first):
                return None
        return real(reference, other)

    monkeypatch.setattr(measure_module, "rough_align", rough_align)
    shots = run(tmp_path / "p").shots
    assert [s.aligned for s in shots] == [neighbours_match or i != 24 for i in range(30)]
    if neighbours_match:
        assert errors(shots, truths, plant)[24] < 0.25
        assert shots[24].level == pytest.approx(shots[23].level, rel=0.03)
