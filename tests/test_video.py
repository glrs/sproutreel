import json

import numpy as np
import pytest
from conftest import decode, numbered_photo, read_number

from sproutreel.cli import main
from sproutreel.encode import VideoWriter, count_frames
from sproutreel.errors import SproutreelError
from sproutreel.make import make_video
from sproutreel.settings import Video, parse_settings

PLAIN = parse_settings(
    "stabilize.enabled=false\nbrightness.enabled=false\nshadows.enabled=false\n"
    "video.preset='ultrafast'"
)


@pytest.mark.parametrize("count", [1, 2, 61])
def test_every_photo_becomes_exactly_one_frame(tmp_path, count):
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(count):
        numbered_photo(photos / f"{i}.png", i, mtime=1000 + i)
    summary = make_video(photos, tmp_path / "v.mp4", PLAIN)
    frames = decode(tmp_path / "v.mp4")
    assert [read_number(f) for f in frames] == list(range(count))
    assert summary.frames == count


def test_frames_follow_manifest_not_names_or_dates(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    count = 40
    names = np.random.default_rng(3).permutation(count)
    dates = np.random.default_rng(4).permutation(count)
    lines = []
    for i in range(count):
        numbered_photo(photos / f"img{names[i]}.png", i, mtime=1000 + int(dates[i]))
        ts = f"2025-09-20T{i // 60:02d}:{i % 60:02d}:00Z"
        lines.append(json.dumps({"file": f"img{names[i]}.png", "ts": ts}))
    np.random.default_rng(5).shuffle(lines)
    (photos / "manifest.jsonl").write_text("\n".join(lines))
    make_video(photos, tmp_path / "v.mp4", PLAIN)
    assert [read_number(f) for f in decode(tmp_path / "v.mp4")] == list(range(count))


def test_damaged_photo_is_left_out_and_reported(tmp_path, capsys):
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(6):
        numbered_photo(photos / f"{i}.jpg", i, mtime=1000 + i)
    cut = photos / "3.jpg"
    cut.write_bytes(cut.read_bytes()[: cut.stat().st_size // 2])
    settings = tmp_path / "s.toml"
    settings.write_text("stabilize.enabled=false\nshadows.enabled=false\nbrightness.enabled=false")
    code = main(["make", str(photos), "-o", str(tmp_path / "v.mp4"), "-s", str(settings)])
    assert code == 0
    assert [read_number(f) for f in decode(tmp_path / "v.mp4")] == [0, 1, 2, 4, 5]
    assert "Damaged photos, left out (1): 3.jpg" in capsys.readouterr().out


def test_failed_render_keeps_the_old_video(tmp_path):
    target = tmp_path / "v.mp4"
    target.write_bytes(b"old")
    with pytest.raises(RuntimeError), VideoWriter(target, 64, 48, Video()) as video:
        video.write(np.zeros((48, 64, 3), np.uint8))
        raise RuntimeError
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["v.mp4"]


def test_ffmpeg_error_is_shown_and_keeps_the_old_video(tmp_path):
    target = tmp_path / "v.mp4"
    target.write_bytes(b"old")
    # H.264 in yuv420p refuses odd sizes.
    with pytest.raises(SproutreelError, match="not divisible by 2"):
        with VideoWriter(target, 63, 47, Video()) as video:
            for _ in range(500):
                video.write(np.zeros((47, 63, 3), np.uint8))
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["v.mp4"]


def test_missing_frames_are_noticed(tmp_path):
    with pytest.raises(SproutreelError, match="2 frames instead of 3"):
        with VideoWriter(tmp_path / "v.mp4", 64, 48, Video()) as video:
            video.write(np.zeros((48, 64, 3), np.uint8))
            video.write(np.zeros((48, 64, 3), np.uint8))
            video.written += 1
    assert not list(tmp_path.iterdir())


def test_count_frames(tmp_path):
    with VideoWriter(tmp_path / "v.mp4", 64, 48, Video(fps=12.5)) as video:
        for _ in range(7):
            video.write(np.zeros((48, 64, 3), np.uint8))
    assert count_frames(tmp_path / "v.mp4") == 7


def test_colours_survive(tmp_path):
    colours = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (128, 128, 128), (5, 5, 5)]
    with VideoWriter(tmp_path / "v.mp4", 64, 48, Video(crf=5)) as video:
        for colour in colours:
            video.write(np.full((48, 64, 3), colour, np.uint8))
    for frame, colour in zip(decode(tmp_path / "v.mp4"), colours, strict=True):
        assert np.abs(frame[24, 32].astype(int) - colour).max() <= 4
