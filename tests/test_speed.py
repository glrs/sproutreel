from dataclasses import replace

import numpy as np
import pytest
from conftest import decode, numbered_photo, read_number
from test_gaps import taken

from sproutreel.gaps import Frame, Pace, find_gaps, find_pace, plan_frames, with_pictures
from sproutreel.make import make_video
from sproutreel.settings import Settings, Video, parse_settings

PLAIN = parse_settings(
    "stabilize.enabled=false\nbrightness.enabled=false\nshadows.enabled=false\n"
    "noise.enabled=false\nvideo.preset='ultrafast'"
)
MINUTES = [0, 20, 21, 22, 23, 24, 25, 40, 41, 60, 61, 62, 63, 64, 65, 66, 67, 68, 90]


def shoot(folder, count):
    folder.mkdir()
    for i in range(count):
        numbered_photo(folder / f"{i}.png", i, mtime=1000 + i)
    return folder


def with_video(**changes):
    return replace(PLAIN, video=replace(PLAIN.video, **changes))


def test_speed_and_fps_are_separate():
    def pace(**video):
        return find_pace(100, [], Video(**video))

    assert pace() == Pace(30, 1)
    assert pace(speed=2.0) == Pace(30, 2)
    assert pace(speed=2.0, fps=60.0) == Pace(60, 1)
    assert pace(speed=3.0, fps=60.0) == Pace(60, 1.5)
    assert pace(fps=24.0) == Pace(24, 1.25)
    # More frames than photos would only repeat them.
    assert pace(fps=60.0) == Pace(30, 1)
    assert pace(speed=0.5) == Pace(15, 1)
    assert pace(length=10.0, speed=9.0) == Pace(10, 1)
    assert pace(length=1.0) == Pace(30, 100 / 30)


def test_old_settings_keep_their_speed():
    old = parse_settings("video.fps=60").video
    assert find_pace(100, [], old) == Pace(60, 1)
    assert parse_settings("video.fps=60\nvideo.speed=1").video.speed == 1
    assert parse_settings("video.fps=60\nvideo.length=9").video.speed == 1
    assert parse_settings("video.crf=20").video.speed == 1
    for fps in (0.1, 7, 23.976, 29.97, 240):
        assert find_pace(100, [], parse_settings(f"video.fps={fps}").video).step == 1


@pytest.mark.parametrize("use", ["stitch", "closeup", "fade", "dissolve", "split", "fill"])
@pytest.mark.parametrize("step", [1.01, 1.5, 2, 2.7, 10, 1000])
def test_blending_uses_every_photo_in_order(use, step):
    fill = use == "fill"
    settings = parse_settings(
        f"gaps.long='{'stitch' if fill else use}'\ngaps.long_from=5\n"
        f"gaps.fill_up_to={30 if fill else 0}"
    )
    gaps = find_gaps(taken(*MINUTES), settings)
    cuts = {g.after for g in gaps} if use not in ("stitch", "fill") else set()
    for blend in (True, False):
        videos = plan_frames(len(MINUTES), gaps, 30, False, step, blend)
        frames = [f for video in videos for f in video]
        used = [i for f in frames if not f.ahead for i in (dict(f.mix) or [f.photo])]
        assert used == sorted(used)
        if blend:
            assert set(used) == set(range(len(MINUTES)))
        else:
            shown = [(f.photo, f.ahead) for f in frames if f.light == 1 and f.before is None]
            assert len(set(shown)) == len(shown) and not any(f.mix for f in frames)
        for f in frames:
            assert not f.mix or sum(dict(f.mix).values()) == pytest.approx(1)
            # Photos from both sides of a cut are never blended.
            assert not any(min(dict(f.mix)) <= cut < max(dict(f.mix)) for cut in cuts if f.mix)
        assert max(max(f.photo, f.until) for f in frames) == len(MINUTES) - 1
        # The frames can be made from pictures that come once and in order.
        needed = sorted(set().union(*(f.needs for f in frames)))
        pictures = ((i, np.full((2, 2, 3), i, np.uint8)) for i in needed)
        for f, images in with_pictures(frames, pictures):
            expected = sum(i * share for i, share in f.mix) if f.mix else f.photo
            assert abs(int(images[0][0, 0, 0]) - expected) <= 0.51
            if f.before is not None:
                assert images[-1][0, 0, 0] == f.before


@pytest.mark.parametrize("use", ["stitch", "closeup", "fade", "split", "fill"])
@pytest.mark.parametrize("length", [7.0, 10.0, 25.0, 300.0])
def test_the_video_gets_the_wanted_length(use, length):
    fill = use == "fill"
    settings = parse_settings(
        f"gaps.long='{'stitch' if fill else use}'\ngaps.fill_up_to={30 if fill else 0}"
    )
    minutes = [m + 25 * (m // 200) for m in range(1000)]
    gaps = find_gaps(taken(*minutes), settings)
    assert len(gaps) == 4
    pace = find_pace(1000, gaps, replace(settings.video, length=length))
    videos = plan_frames(1000, gaps, pace.fps, True, pace.step)
    assert sum(map(len, videos)) / pace.fps == pytest.approx(length, abs=3 / pace.fps)


def test_skipping_shows_photos_evenly():
    (frames,) = plan_frames(10, [], 30, False, 3, False)
    assert [f.photo for f in frames] == [1, 4, 8]
    (frames,) = plan_frames(10, [], 30, False, 2, False)
    assert [f.photo for f in frames] == [0, 2, 4, 6, 8]


def test_blended_pictures_are_the_average():
    pictures = ((i, np.full((4, 4, 3), 50 * i, np.uint8)) for i in range(4))
    frames = [Frame(0, mix=((0, 0.5), (1, 0.5))), Frame(2, mix=((1, 0.25), (2, 0.5), (3, 0.25)))]
    got = [images[0] for _, images in with_pictures(frames, pictures)]
    assert [(g == g[0, 0, 0]).all() and int(g[0, 0, 0]) for g in got] == [25, 100]


def test_videos_at_different_speeds(tmp_path):
    folder, target = shoot(tmp_path / "photos", 24), tmp_path / "v.mp4"

    def make(**video):
        summary = make_video(folder, target, with_video(**video))
        frames = decode(target)
        assert summary.frames == len(frames)
        return frames, summary.pace.fps

    frames, fps = make()
    assert ([read_number(f) for f in frames], fps) == (list(range(24)), 30)
    frames, fps = make(speed=2.0, fps=60.0)
    assert ([read_number(f) for f in frames], fps) == (list(range(24)), 60)
    frames, fps = make(speed=2.0, extra_photos="skip")
    assert ([read_number(f) for f in frames], fps) == (list(range(0, 24, 2)), 30)
    frames, fps = make(length=0.2)
    assert (len(frames), fps) == (6, 30)
    # Blocks 0 and 1 are the lowest bits, which are half white over any four photos.
    lit = frames[:, 90, [20, 60]].astype(int)
    assert np.abs(lit - 127).max() < 12
    frames, fps = make(length=240.0)
    assert ([read_number(f) for f in frames], fps) == (list(range(24)), 0.1)


def test_default_settings_are_unchanged_at_normal_speed():
    assert find_pace(9, [], Settings().video) == Pace(30, 1)
