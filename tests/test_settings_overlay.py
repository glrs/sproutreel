from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from sproutreel.cli import main
from sproutreel.errors import SproutreelError
from sproutreel.manifest import Photo
from sproutreel.overlay import Overlay, readings
from sproutreel.settings import Settings, parse_settings

START = datetime(2025, 9, 20, 22, 30, tzinfo=UTC)


def test_example_file_lists_the_real_defaults(capsys):
    assert main(["settings"]) == 0
    text = capsys.readouterr().out
    assert parse_settings(text) == Settings()
    # The commented examples must work too.
    active = "\n".join(
        line[2:] if line.startswith("# ") and ("=" in line or "[[" in line) else line
        for line in text.splitlines()
        if "Use this file" not in line
    )
    settings = parse_settings(active)
    assert [w.type for w in settings.overlay] == ["day", "text", "gauge", "climate"]
    Overlay(settings, 640, 360, START)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[video]\nfsp = 3", "unknown setting 'video.fsp'"),
        ("[video]\nfps = '3'", "'video.fps' must be a number"),
        ("[video]\ncrf = 99", "from 0 to 51"),
        ("[[overlay]]\ntype = 'clock'", "must be one of"),
        ("timezone = 'Mars/Base'", "unknown timezone"),
        ("[video", "not valid TOML"),
    ],
)
def test_mistakes_are_explained(text, message):
    with pytest.raises(SproutreelError, match=message):
        parse_settings(text)


def test_unknown_text_field_is_refused():
    settings = parse_settings("[[overlay]]\ntext = '{humidity}'")
    with pytest.raises(SproutreelError, match="humidity"):
        Overlay(settings, 640, 360, START)


def texts(toml, photo):
    overlay = Overlay(parse_settings(toml), 640, 360, START)
    return [overlay._text(w, photo) for w in overlay.settings.overlay]


def test_text_values():
    toml = """
timezone = "Europe/Stockholm"
[[overlay]]
type = "day"
[[overlay]]
text = "{temp:.1f} °C {rh} {date} {time}"
"""
    later = Photo(Path("x"), "x", START + timedelta(days=2, hours=1), 21.25, None)
    assert texts(toml, later) == ["Day 3", "21.2 °C – 2025-09-23 01:30"]


def drawn(toml, photo, size=(640, 360)):
    frame = np.zeros((size[1], size[0], 3), np.uint8)
    Overlay(parse_settings(toml), *size, START).draw(frame, photo)
    return frame


@pytest.mark.parametrize("style", ["linear", "circular"])
def test_gauge_follows_value_and_shows_missing_as_empty(style):
    toml = f"[[overlay]]\ntype='gauge'\nstyle='{style}'\nmax=40\nwidth=0.3\nheight=0.05\ntext=' '"
    solid = [
        int((drawn(toml, Photo(Path("x"), "x", START, temp, None)) > 200).sum())
        for temp in (None, 10, 20, 40)
    ]
    assert solid[0] == 0
    assert solid[0] < solid[1] < solid[2] < solid[3]


def test_overlay_scales_and_stays_inside():
    toml = "[[overlay]]\ntype='day'\nx=1.0\ny=1.0\nanchor='bottom-right'\nsize=0.1\ncolor='#ff0000'"
    photo = Photo(Path("x"), "x", START)
    boxes = []
    for size in ((640, 360), (1280, 720)):
        rows, cols = np.nonzero(drawn(toml, photo, size)[:, :, 2] > 128)
        boxes.append(np.array([cols.min() / size[0], rows.min() / size[1]]))
    assert np.allclose(*boxes, atol=0.02)
    assert boxes[0].min() > 0.5


CLIMATE = "[[overlay]]\ntype='climate'\nmin=0\nmax=40\nwidth=0.3\nsize=0.05\nstyle='{style}'"


@pytest.mark.parametrize("style", ["linear", "circular"])
def test_climate_leaves_out_a_reading_that_no_photo_has(style):
    settings = parse_settings(CLIMATE.format(style=style))

    def tile(has, temp, rh):
        photo = Photo(Path("x"), "x", START, temp, rh)
        (placed,) = Overlay(settings, 640, 360, START, has).tiles(photo)
        return placed and np.asarray(placed[0])

    both, alone = tile(("temp", "rh"), 20, 50), tile(("temp",), 20, None)
    ink = [int((t[:, :, 3] > 60).sum()) for t in (both, alone)]
    assert ink[0] > 1.3 * ink[1] > 0
    assert tile((), None, None) is None
    # A reading that is missing in one photo only keeps its place.
    assert tile(("temp", "rh"), 20, None).shape == both.shape
    photos = [Photo(None, "a", START, 20.0, None), Photo(None, "b", START, None, None)]
    assert readings(photos) == {"temp"}


@pytest.mark.parametrize("style", ["linear", "circular"])
@pytest.mark.parametrize(
    ("zones", "temp", "color"),
    [
        ("off", 10, (0, 0, 255)),
        ("two", 10, (0, 255, 0)),
        ("two", 35, (255, 0, 0)),
        ("three", 10, (0, 0, 200)),
        ("three", 25, (0, 255, 0)),
        ("three", 35, (255, 0, 0)),
    ],
)
def test_bar_takes_the_color_of_its_zone_and_the_text_keeps_its_own(style, zones, temp, color):
    settings = parse_settings(
        f"[[overlay]]\ntype='gauge'\nstyle='{style}'\nzones='{zones}'\nmax=40\nwidth=0.4\n"
        "height=0.1\nsize=0.1\nlow=18\nhigh=28\ncolor='#ffffff'\nbar_color='#0000ff'\n"
        "low_color='#0000c8'\ngood_color='#00ff00'\nhigh_color='#ff0000'"
    )
    frame = np.zeros((360, 640, 3), np.uint8)
    Overlay(settings, 640, 360, START).draw(frame, Photo(None, "x", START, temp, None))
    rgb = frame[:, :, ::-1].reshape(-1, 3).astype(int)
    assert (np.abs(rgb - color).max(1) < 3).sum() > 300
    assert (rgb.min(1) > 250).sum() > 50  # text


def test_changing_number_does_not_move_a_gauge():
    settings = parse_settings(
        "[[overlay]]\ntype='gauge'\nanchor='top-right'\nx=1.0\nmin=-20\nmax=100\ntext='{temp:.1f}'"
    )
    overlay = Overlay(settings, 640, 360, START)
    spots = [overlay.tiles(Photo(None, "x", START, t, None))[0][1] for t in (-20, 5, 100, None)]
    assert len(set(spots)) == 1


def test_backdrop_surrounds_the_element():
    plain, boxed = (
        drawn(f"[[overlay]]\ntext='Hi'\nsize=0.1\nbackdrop={b}\nbackdrop_color='#0000ff'",
              Photo(None, "x", START))
        for b in (0.0, 1.0)
    )  # fmt: skip
    assert (boxed[:, :, 0] > 250).sum() > 2 * (plain[:, :, 0] > 250).sum()
