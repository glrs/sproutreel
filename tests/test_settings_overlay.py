from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from sproutreel.cli import main
from sproutreel.errors import SproutreelError
from sproutreel.manifest import Photo
from sproutreel.overlay import Overlay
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
    assert [w.type for w in settings.overlay] == ["day", "text", "gauge"]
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
