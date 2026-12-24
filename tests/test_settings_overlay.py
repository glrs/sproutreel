from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from sproutreel.cli import main
from sproutreel.errors import SproutreelError
from sproutreel.manifest import Photo
from sproutreel.overlay import Overlay, _own_scale, readings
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
        ("two-low", 10, (0, 0, 200)),
        ("two-low", 35, (0, 255, 0)),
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


def count(frame, color):
    rgb = frame[:, :, ::-1].reshape(-1, 3).astype(int)
    return int((np.abs(rgb - color).max(1) < 3).sum())


@pytest.mark.parametrize("style", ["linear", "circular"])
def test_temperature_and_humidity_have_their_own_zones(style):
    toml = CLIMATE.format(style=style) + (
        "\nheight=0.05\nzones='two'\nhigh=28\nhigh_color='#ff0000'\nrh_zones='two-low'\n"
        "rh_low=40\nrh_low_color='#ff8000'\nrh_good_color='#0000ff'"
    )
    red, orange, blue = (255, 0, 0), (255, 128, 0), (0, 0, 255)
    hot_dry = drawn(toml, Photo(None, "x", START, 38.0, 30.0))
    assert count(hot_dry, red) > 100 and count(hot_dry, orange) > 50
    assert not count(hot_dry, blue)
    cool_damp = drawn(toml, Photo(None, "x", START, 20.0, 90.0))
    assert not count(cool_damp, red) and not count(cool_damp, orange)
    assert count(cool_damp, blue) > 100


@pytest.mark.parametrize("style", ["linear", "circular"])
def test_needle_moves_and_the_zones_stay(style):
    toml = (
        f"[[overlay]]\ntype='gauge'\nstyle='{style}'\npointer='needle'\nzones='three'\n"
        "numbers=false\nmax=40\nwidth=0.4\nheight=0.1\n"
        "low_color='#0000ff'\ngood_color='#00ff00'\nhigh_color='#ff0000'"
    )
    cold, hot, unknown = (drawn(toml, Photo(None, "x", START, t, None)) for t in (4, 36, None))
    for frame in (cold, hot, unknown):
        assert all(count(frame, c) > 200 for c in ((0, 0, 255), (0, 255, 0), (255, 0, 0)))
    needles = [np.nonzero(frame.min(2) > 250)[1] for frame in (cold, hot, unknown)]
    assert needles[0].mean() + 20 < needles[1].mean()
    assert not needles[2].size


@pytest.mark.parametrize("style", ["linear", "circular"])
@pytest.mark.parametrize("pointer", ["fill", "needle"])
def test_ticks_and_numbers_can_be_combined(style, pointer):
    ink = []
    for ticks, numbers in (("false", "false"), ("true", "false"), ("true", "true")):
        toml = CLIMATE.format(style=style) + (
            f"\npointer='{pointer}'\nticks={ticks}\nnumbers={numbers}\nx=0.5\ny=0.5\nanchor='center'"
        )
        frame = drawn(toml, Photo(None, "x", START, 38.0, 97.0))
        ink.append(int((frame.max(2) > 200).sum()))
    assert 0 < ink[0] < ink[1] < ink[2]


def test_ticks_are_round_numbers():
    def ticks(low, high, parts=5):
        toml = f"[[overlay]]\ntype='gauge'\nmin={low}\nmax={high}"
        return _own_scale(parse_settings(toml).overlay[0]).ticks(parts)

    assert ticks(10, 35) == [10, 15, 20, 25, 30, 35]
    assert ticks(0, 100, 2) == [0, 50, 100]
    assert ticks(-0.3, 0.72) == [-0.25, 0, 0.25, 0.5]


@pytest.mark.parametrize("style", ["linear", "circular"])
def test_parts_of_a_gauge_have_their_own_size_and_color(style):
    base = (
        f"[[overlay]]\ntype='gauge'\nstyle='{style}'\nlabel='HHHH'\npointer='needle'\nticks=true\n"
        "max=40\nwidth=0.3\nheight=0.05\nsize=0.1\nbar_color='#808080'\ncolor='#ffffff'\n"
    )
    colors = {"label_color": (255, 0, 0), "tick_color": (0, 255, 0), "needle_color": (0, 0, 255)}
    own = "".join(f"{name}='#%02x%02x%02x'\n" % color for name, color in colors.items())
    photo = Photo(None, "x", START, 20.0, None)
    plain, colored, large = (
        drawn(base + more, photo) for more in ("", own, own + "label_size=0.2\ntick_size=0.14")
    )
    assert not any(count(plain, color) for color in colors.values())
    assert all(count(colored, color) > 20 for color in colors.values())
    assert count(colored, (255, 255, 255)) > 20  # the value
    assert count(large, (255, 0, 0)) > 2 * count(colored, (255, 0, 0))
    assert count(large, (0, 255, 0)) > 1.5 * count(colored, (0, 255, 0))
    assert count(large, (255, 255, 255)) == count(colored, (255, 255, 255))


TEXT_ZONES = """
[[overlay]]
text = "Day {day}\\n{temp:.0f} °C, {rh:.0f} %"
size = 0.1
zones = "three"
low = 15
high = 30
low_color = "#0000ff"
good_color = "#00ff00"
high_color = "#ff0000"
rh_good_color = "#ff00ff"
"""


@pytest.mark.parametrize(
    ("temp", "color"), [(10, (0, 0, 255)), (20, (0, 255, 0)), (31, (255, 0, 0)), (None, None)]
)
def test_reading_in_a_text_takes_the_color_of_its_zone(temp, color):
    photo = Photo(None, "x", START, temp, 50.0)
    frame = drawn(TEXT_ZONES, photo)
    for zone in ((0, 0, 255), (0, 255, 0), (255, 0, 0)):
        assert (count(frame, zone) > 100) == (zone == color)
    assert count(frame, (255, 255, 255)) > 100  # the other words keep the text color
    assert count(frame, (255, 0, 255)) == 0  # the humidity has its own zones, here off
    both = drawn(TEXT_ZONES + "rh_zones='two'", photo)
    assert count(both, (255, 0, 255)) > 100
    # Only the colors differ from a plain text.
    plain = drawn(TEXT_ZONES.replace("three", "off"), photo)
    assert np.array_equal(plain.max(2) > 128, both.max(2) > 128)
