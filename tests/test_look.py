import os

import cv2
import numpy as np
import pytest
from conftest import Plant, decode

from sproutreel import make as make_module
from sproutreel import measure as measure_module
from sproutreel.cli import main
from sproutreel.cloth import Darkener, find_cloth
from sproutreel.make import make_video
from sproutreel.noise import reduce_noise, windows
from sproutreel.render import adjust_brightness
from sproutreel.settings import parse_settings


def test_flicker_is_removed_and_slow_change_is_kept(tmp_path):
    plant = Plant()
    count = 40
    jitter = np.random.default_rng(1).uniform(0.75, 1.3, count)
    plant.shoot(tmp_path / "p", count, gain=lambda i: jitter[i] * (1 + 0.5 * i / count))
    make_video(tmp_path / "p", tmp_path / "v.mp4", parse_settings("shadows.enabled=false"))
    pot = [f[-60:-30, f.shape[1] // 2 - 60 :][:, :120].mean() for f in decode(tmp_path / "v.mp4")]
    assert np.abs(np.diff(pot)).max() < 4  # the photos themselves jump by up to 25
    assert pot[-1] - pot[0] > 8


def scene(plant_at):
    """Dark cloth, a dark blue pot with dark soil in it, and a thin grey-brown stem."""
    image = np.full((400, 600, 3), (22, 22, 24), np.uint8)
    cv2.rectangle(image, (200, 250), (400, 370), (58, 38, 16), -1)
    cv2.rectangle(image, (220, 265), (380, 300), (12, 14, 18), -1)
    if plant_at:
        cv2.line(image, (300, 280), (plant_at, 100), (40, 50, 55), 5, cv2.LINE_AA)
        cv2.circle(image, (plant_at, 100), 14, (50, 170, 160), -1, cv2.LINE_AA)
    noise = np.random.default_rng(plant_at).normal(0, 2, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def test_only_the_cloth_turns_black():
    cloth = find_cloth(np.stack([scene(x) for x in range(200, 400, 20)]))
    photo = scene(240)
    dark = Darkener(cloth, np.eye(3), (600, 400), 1.0, 10).apply(photo, 1.0)
    assert dark[:200, 420:].max() == 0
    assert dark[380:, :].max() == 0
    for part in (np.s_[310:365, 205:395], np.s_[270:295, 225:375], np.s_[95:105, 235:245]):
        assert np.abs(dark[part].astype(int) - photo[part]).max() <= 1  # pot, soil, leaf
    assert dark[145, 255].mean() > 0.7 * photo[145, 255].mean()  # stem

    same = Darkener(cloth, np.eye(3), (600, 400), 0.0, 10).apply(photo, 1.0)
    assert (same == photo).all()


def test_wide_reflection_on_the_cloth_turns_black_and_the_plant_stays():
    cloth = find_cloth(np.stack([scene(x) for x in range(200, 400, 20)]))
    spot = np.zeros((400, 600), np.float32)
    cv2.ellipse(spot, (300, 120), (110, 60), 0, 0, 360, 20, -1)
    spot = cv2.GaussianBlur(spot, (0, 0), 15)[:, :, None]
    photo = np.clip(scene(240) + spot, 0, 255).astype(np.uint8)
    without = Darkener(cloth, np.eye(3), (600, 400), 1.0, 10).apply(photo, 1.0)
    dark = Darkener(cloth, np.eye(3), (600, 400), 1.0, 10, 25).apply(photo, 1.0)
    beside = np.s_[90:150, 330:380]
    assert without[beside].mean() > 5 > 1 > dark[beside].mean()
    assert np.abs(dark[95:105, 235:245].astype(int) - photo[95:105, 235:245]).max() <= 1  # leaf
    assert dark[145, 255].mean() > 0.7 * photo[145, 255].mean()  # stem


def test_almost_black_photo_is_left_out_and_reported(tmp_path, capsys):
    Plant().shoot(tmp_path / "p", 12, gain=lambda i: 0.003 if i == 6 else 1.0)
    out = tmp_path / "v.mp4"
    assert main(["make", str(tmp_path / "p"), "-o", str(out)]) == 0
    assert "Almost black, left out (1): p006.jpg" in capsys.readouterr().out
    assert len(decode(out)) == 11
    make_video(tmp_path / "p", out, parse_settings("brightness.skip_dark=false"))
    assert len(decode(out)) == 12


def test_every_frame_is_grouped_with_its_neighbours():
    groups = [(list(near), near[middle]) for near, middle in windows(range(5), 1)]
    assert groups == [([0, 1], 0), ([0, 1, 2], 1), ([1, 2, 3], 2), ([2, 3, 4], 3), ([3, 4], 4)]
    assert [near[middle] for near, middle in windows(range(2), 4)] == [0, 1]
    assert [near for near, _ in windows(range(3), 0)] == [[0], [1], [2]]


def test_grain_is_reduced_and_movement_leaves_no_trail():
    rng = np.random.default_rng(3)
    clean = []
    for i in range(5):
        image = np.full((400, 600, 3), 60, np.uint8)
        clean.append(cv2.circle(image, (150 + 60 * i, 200), 25, (60, 200, 90), -1))
    frames = [np.clip(c + rng.normal(0, 4, c.shape), 0, 255).astype(np.uint8) for c in clean]
    before = [f.copy() for f in frames]
    difference = reduce_noise(frames, 2).astype(float) - clean[2]
    assert all((a == b).all() for a, b in zip(frames, before, strict=True))
    assert difference[300:].std() < 0.55 * 4
    assert np.abs(cv2.GaussianBlur(difference, (0, 0), 3)).max() < 6


def test_bright_background_is_left_alone(tmp_path, capsys):
    (tmp_path / "p").mkdir()
    for i in range(4):
        photo = np.clip(scene(200 + 20 * i).astype(int) + 150, 0, 255).astype(np.uint8)
        cv2.imwrite(str(tmp_path / f"p/{i}.png"), photo)
    assert main(["make", str(tmp_path / "p"), "-o", str(tmp_path / "v.mp4")]) == 0
    assert "No dark background found" in capsys.readouterr().out
    assert decode(tmp_path / "v.mp4")[0][20, 20].mean() > 160


def test_cloth_is_black_in_the_video(tmp_path):
    Plant().shoot(tmp_path / "p", 20)
    make_video(tmp_path / "p", tmp_path / "v.mp4")
    for frame in decode(tmp_path / "v.mp4"):
        h, w = frame.shape[:2]
        assert np.quantile(frame[: h // 2, : w // 4], 0.99) <= 4
        assert frame[h * 6 // 7, w // 2].max() > 100  # the pot


def test_brightness_gain_never_wraps():
    ramp = np.arange(256, dtype=np.uint8).reshape(1, -1, 1).repeat(3, 2)
    brighter = adjust_brightness(ramp, 2.0)[0, :, 0].astype(int)
    assert (np.diff(brighter) >= 0).all() and brighter[-1] == 255


@pytest.fixture
def count_measuring(monkeypatch):
    calls = []
    real = measure_module.measure

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(measure_module, "measure", counted)
    monkeypatch.setattr(make_module, "measure", counted)
    return calls


def test_changed_setting_changes_the_video_without_measuring_again(tmp_path, count_measuring):
    Plant().shoot(tmp_path / "p", 6)
    out = tmp_path / "v.mp4"
    make_video(tmp_path / "p", out, parse_settings("shadows.strength=0.0"))
    before = decode(out)
    make_video(tmp_path / "p", out, parse_settings("shadows.strength=1.0"))
    after = decode(out)
    assert len(count_measuring) == 1
    assert before[0, :100, :100].mean() > 10 > 3 > after[0, :100, :100].mean()


def test_replaced_photo_is_measured_again(tmp_path, count_measuring):
    plant = Plant()
    plant.shoot(tmp_path / "p", 6)
    out = tmp_path / "v.mp4"
    make_video(tmp_path / "p", out)
    path = tmp_path / "p/p003.jpg"
    cv2.imwrite(str(path), plant.draw(0.9))
    os.utime(path, (1003, 1003))  # same date as before, as some copy tools leave it
    make_video(tmp_path / "p", out)
    assert len(count_measuring) == 2
