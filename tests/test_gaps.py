import json
from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
import pytest
from conftest import Plant, decode, numbered_photo, read_number

from sproutreel.cli import main
from sproutreel.gaps import Frame, close_up, find_gaps, later, plan_frames, rebuild, with_pictures
from sproutreel.make import make_video
from sproutreel.manifest import Photo
from sproutreel.settings import parse_settings

PLAIN = (
    "stabilize.enabled=false\nbrightness.enabled=false\nshadows.enabled=false\n"
    "noise.enabled=false\nvideo.preset='ultrafast'\nvideo.fps=10\n"
)
START = datetime(2025, 9, 28, tzinfo=UTC)


def taken(*minutes):
    return [Photo(None, f"{i}.jpg", START + timedelta(minutes=m)) for i, m in enumerate(minutes)]


def shoot(folder, minutes):
    """Numbered photos taken at these minutes."""
    folder.mkdir()
    lines = []
    for i, minute in enumerate(minutes):
        numbered_photo(folder / f"{i}.png", i)
        ts = (START + timedelta(minutes=minute)).isoformat()
        lines.append(json.dumps({"file": f"{i}.png", "ts": ts, "temp": 20 + i}))
    (folder / "manifest.jsonl").write_text("\n".join(lines))
    return folder


def test_gaps_are_found_and_counted():
    # Photos every 4 minutes that come a little early or late, later every 10 minutes.
    minutes = [0, 4.2, 8, 12.1, 20, 24, 28, 32, 72, 76, 80, 84, 88, 92, 96, 100]
    minutes += [100 + 10 * i for i in range(1, 30)]
    settings = parse_settings("gaps.fill_up_to=3\ngaps.long_from=5\ngaps.long='fade'")
    gaps = find_gaps(taken(*minutes), settings)
    found = [(g.after, g.missing, g.choice.use) for g in gaps]
    assert found[:2] == [(3, 1, "fill"), (7, 9, "fade")]
    # Photos taken less often are no gaps, apart from where the change happens.
    assert all(g.after < 25 for g in gaps)
    assert find_gaps(taken(0), settings) == find_gaps(taken(0, 5), settings) == []
    assert find_gaps(taken(0, 0, 0, 0, 5), settings) == []


def test_a_choice_for_one_gap_wins():
    settings = parse_settings(
        "gaps.long='fade'\ngaps.long_from=2\n[[gap]]\nafter='2.jpg'\nuse='split'"
    )
    minutes = [0, 1, 2, 9, 10, 11, 12, 20, 21, 22]
    assert [g.choice.use for g in find_gaps(taken(*minutes), settings)] == ["split", "fade"]


@pytest.mark.parametrize("use", ["stitch", "closeup", "fade", "dissolve", "split", "fill"])
@pytest.mark.parametrize("captions", [True, False])
def test_every_photo_stays_once_and_in_order(use, captions):
    # Cuts closer together than the effects are long, also right at the start and end.
    minutes = [0, 20, 21, 22, 23, 24, 25, 40, 41, 60, 61, 62, 63, 64, 65, 66, 67, 68, 90]
    fill = use == "fill"
    settings = parse_settings(
        f"gaps.long='{'stitch' if fill else use}'\ngaps.long_from=5\n"
        f"gaps.fill_up_to={30 if fill else 0}"
    )
    gaps = find_gaps(taken(*minutes), settings)
    assert [g.after for g in gaps] == [0, 6, 8, 17]
    videos = plan_frames(len(minutes), gaps, 10, captions)
    assert len(videos) == (5 if use == "split" else 1)
    frames = [f for video in videos for f in video]
    pauses = 12 if use == "fade" else 0
    real = [f.photo for f in frames if not f.ahead]
    assert list(dict.fromkeys(real)) == list(range(len(minutes)))
    assert len(real) == len(minutes) + 4 * pauses
    if use == "fill":
        assert len(frames) == 91
    if not captions:
        assert not any(f.caption for f in frames)


def test_frames_get_the_right_pictures():
    frames = [Frame(0), Frame(0, ahead=0.5), Frame(1), Frame(2, before=1, share=0.7),
              Frame(3, before=1, share=0.2), Frame(4)]  # fmt: skip
    pictures = ((i, np.array(i)) for i in range(5))
    got = [[int(p) for p in images] for _, images in with_pictures(frames, pictures)]
    assert got == [[0], [0, 1], [1], [2, 1], [3, 1], [4]]


def test_rebuilt_picture_is_closer_than_both_neighbours():
    """The plant grows. The picture in the middle is hidden and rebuilt."""
    plant = Plant()
    first, hidden, second = (plant.draw(g) for g in (0.5, 0.504, 0.508))
    moving = cv2.dilate(cv2.absdiff(first, second).max(2), np.ones((9, 9))) > 8

    def error(image):
        return cv2.absdiff(image, hidden)[moving].mean()

    got = rebuild(first, second, 0.5)
    assert error(got) < 0.6 * min(error(first), error(second))
    assert np.array_equal(rebuild(first, first, 0.3), first)


def test_close_up_stays_inside():
    image = np.zeros((200, 300, 3), np.uint8)
    image[:100, :150] = 200
    assert (close_up(image, 2, 0, 0)[:190, :290] == 200).all()
    assert (close_up(image, 2, 1, 1)[10:, 10:] == 0).all()


def test_missing_time_in_words():
    assert [later(60 * m) for m in (1, 45, 60 * 9.55, 60 * 16, 60 * 24 * 3)] == [
        "1 minute later", "45 minutes later", "9.5 hours later", "16 hours later", "3 days later",
    ]  # fmt: skip


def test_video_with_filled_and_faded_gaps(tmp_path):
    folder = shoot(tmp_path / "photos", [0, 1, 2, 4, 5, 6, 7, 8, 60, 61, 62, 63, 64])
    settings = parse_settings(PLAIN + "gaps.fill_up_to=2\ngaps.long='fade'")
    summary = make_video(folder, tmp_path / "v.mp4", settings)
    frames = decode(tmp_path / "v.mp4")
    assert summary.frames == len(frames) == 13 + 1 + 12
    assert summary.rebuilt == 1
    assert [read_number(f) for f in frames[:3]] == [0, 1, 2]
    assert read_number(frames[4]) == 3
    assert read_number(frames[-1]) == 12
    pause = frames[15]
    assert pause[:80].max() < 5 and pause[80:160].max() > 150  # only the words in the middle


def test_split_makes_numbered_videos(tmp_path, capsys):
    folder = shoot(tmp_path / "photos", [0, 1, 2, 3, 30, 31, 32, 33, 34, 35])
    settings = tmp_path / "s.toml"
    settings.write_text(PLAIN + "[[gap]]\nafter='3.png'\nuse='split'\n[[gap]]\nafter='x.png'")
    target = tmp_path / "v.mp4"
    assert main(["make", str(folder), "-o", str(target), "-s", str(settings)]) == 0
    assert not target.exists()
    assert [read_number(f) for f in decode(tmp_path / "v-1.mp4")] == [0, 1, 2, 3]
    assert [read_number(f) for f in decode(tmp_path / "v-2.mp4")] == [4, 5, 6, 7, 8, 9]
    text = capsys.readouterr().out
    assert "3.png (about 26 missing, split)" in text
    assert "there is no gap after (1): x.png" in text


def test_closeup_and_dissolve_end_in_the_plain_photo(tmp_path):
    folder = shoot(tmp_path / "photos", [*range(4), *range(100, 130)])
    plain = parse_settings(PLAIN)
    make_video(folder, tmp_path / "plain.mp4", plain)
    expected = decode(tmp_path / "plain.mp4").astype(int)
    for use in ("closeup", "dissolve"):
        settings = parse_settings(PLAIN + f"gaps.long='{use}'")
        make_video(folder, tmp_path / "v.mp4", settings)
        frames = decode(tmp_path / "v.mp4").astype(int)
        assert len(frames) == 34
        difference = np.abs(frames - expected).mean((1, 2, 3))
        assert difference[:4].max() < 1 and difference[-10:].max() < 1
        assert difference[4] > 5
