"""Finds missing photos and decides what the video shows in their place.

Small gaps can be filled with pictures rebuilt from the photos on both sides. For large gaps
nothing believable can be rebuilt, so they can be hidden by a cut, marked, or used to divide
the video. Every real photo stays in the video, once and in order, unless the speed calls for
more photos per second than there are frames. Then neighbouring photos are blended or skipped.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .errors import SproutreelError
from .manifest import Photo
from .overlay import load_font
from .settings import USUAL_PACE, GapChoice, Settings, Video

NEARBY = 10  # pauses on each side that tell how often photos were taken around a gap
FLOW_SIDE = 1280  # movement is measured on copies this large

# Seconds
FADE = 0.5
PAUSE = 1.2
CLOSE = 1.1
RETURN = 0.7
DISSOLVE = 0.7
CAPTION_OUT = 0.25


@dataclass(frozen=True)
class Gap:
    after: int  # number of the last photo before the gap
    seconds: float
    missing: int  # about how many photos are missing
    name: str  # of the last photo before the gap; settings refer to the gap by it
    choice: GapChoice  # what to do with it


@dataclass(frozen=True)
class Frame:
    """What one frame of the video shows."""

    photo: int
    ahead: float = 0.0  # over 0: rebuilt, this far on the way to the next photo
    light: float = 1.0
    zoom: float = 1.0
    x: float = 0.5  # middle of the close-up, as a share of the width and height
    y: float = 0.5
    before: int | None = None  # a photo that is still partly visible
    share: float = 0.0  # how visible it is
    caption: str = ""
    caption_light: float = 1.0
    large: bool = False  # caption in the middle instead of small in the corner
    mix: tuple[tuple[int, float], ...] = ()  # photos blended into one, and their shares
    until: int = -1  # the last photo whose turn passes during this frame, if after `photo`

    @property
    def needs(self) -> set[int]:
        """The photos that this frame is made from."""
        needed = {i for i, _ in self.mix} or {self.photo}
        if self.ahead:
            needed.add(self.photo + 1)
        if self.before is not None:
            needed.add(self.before)
        return needed


@dataclass(frozen=True)
class Pace:
    fps: float  # frames per second of the video
    step: float  # photos per frame, at least 1


def find_gaps(photos: Sequence[Photo], settings: Settings) -> list[Gap]:
    """Every place where at least one photo seems to be missing."""
    seconds = [p.time.timestamp() for p in photos]
    steps = [b - a for a, b in zip(seconds, seconds[1:], strict=False)]
    choices = {choice.after: choice for choice in settings.gap}
    gaps = []
    for i, step in enumerate(steps):
        usual = median(steps[max(0, i - NEARBY) : i + NEARBY + 1])
        if usual <= 0 or (missing := round(step / usual) - 1) < 1:
            continue
        choice = choices.get(photos[i].name)
        if choice is None:
            if missing <= settings.gaps.fill_up_to:
                use = "fill"
            elif missing >= settings.gaps.long_from:
                use = settings.gaps.long
            else:
                use = "stitch"
            choice = GapChoice(photos[i].name, use)
        gaps.append(Gap(i, step, missing, photos[i].name, choice))
    return gaps


def unused_choices(gaps: Sequence[Gap], settings: Settings) -> list[str]:
    """Choices in the settings for gaps that these photos do not have."""
    names = {gap.name for gap in gaps}
    return [choice.after for choice in settings.gap if choice.after not in names]


def duration(seconds: float) -> tuple[float, str]:
    if seconds < 90 * 60:
        return max(1, round(seconds / 60)), "min"
    hours = seconds / 3600
    if hours < 48:
        return round(hours * 2) / 2 if hours < 10 else round(hours), "h"
    return round(hours / 24), "d"


def later(seconds: float) -> str:
    number, unit = duration(seconds)
    word = {"min": "minute", "h": "hour", "d": "day"}[unit]
    return f"{number:g} {word}{'' if number == 1 else 's'} later"


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def find_pace(count: int, gaps: Sequence[Gap], video: Video) -> Pace:
    """How fast `count` photos go by. Rebuilt pictures take as long as real ones."""
    rate = USUAL_PACE * video.speed
    if video.length:
        pictures = count + sum(gap.missing for gap in gaps if gap.choice.use == "fill")
        pauses = PAUSE * sum(gap.choice.use == "fade" for gap in gaps)
        if video.length <= pauses:
            raise SproutreelError(
                f"The pauses at the gaps alone take {pauses:.1f} seconds. "
                "Choose a longer video, or something else than a fade at some gaps."
            )
        rate = pictures / (video.length - pauses)
    if rate <= video.fps * (1 + 1e-6):
        return Pace(rate, 1.0)  # repeating photos to get more frames would look the same
    return Pace(video.fps, rate / video.fps)


def _gather(section: list[Frame], count: int, blend: bool) -> list[Frame]:
    """Shows the pictures of a section, one frame each, in only `count` frames.

    Each frame stands for an equally long stretch of the section. A picture belongs to the frame
    that its middle falls into. Rebuilt pictures are used only where no real photo is.
    """
    total = len(section)
    if count >= total:
        return section
    result = []
    for k in range(count):
        # Positions are counted in steps of 1/count of a picture, to be exact.
        start, end = k * total, (k + 1) * total
        first, last = start // count, (end - 1) // count
        own = [j for j in range(first, last + 1) if start <= j * count + count / 2 < end]
        real = [j for j in own if not section[j].ahead]
        # The one nearest to the middle, or the earlier of two.
        chosen = min(real or own, key=lambda j: (abs((2 * j + 1) * count - start - end), j))
        mix = []
        if blend and real:
            mix = [
                (section[j].photo, min(end, (j + 1) * count) - max(start, j * count))
                for j in range(first, last + 1)
                if not section[j].ahead
            ]
        whole = sum(share for _, share in mix)
        result.append(
            replace(
                section[chosen],
                mix=tuple((i, share / whole) for i, share in mix) if len(mix) > 1 else (),
                until=section[own[-1]].photo,
            )
        )
    return result


def plan_frames(
    count: int,
    gaps: Sequence[Gap],
    fps: float,
    captions: bool,
    step: float = 1.0,
    blend: bool = True,
) -> list[list[Frame]]:
    """The frames of the video, or of each video if a gap divides it."""

    def length(seconds: float) -> int:
        return max(1, round(seconds * fps))

    videos: list[list[Frame]] = []
    frames: list[Frame] = []  # of the current video
    section: list[Frame] = []  # since the last cut
    after = {gap.after: gap for gap in gaps}
    opened: Gap | None = None  # the cut that the section starts with
    passed = 0  # pictures in the sections before

    def close(cut: Gap | None) -> None:
        """Add the finished section, which ends at `cut`, to the video."""
        nonlocal section, passed
        # Rounding the running total keeps the whole video as long as it should be.
        frames_before = int(passed / step + 0.5)
        passed += len(section)
        section = _gather(section, max(1, int(passed / step + 0.5) - frames_before), blend)
        if opened is not None:
            section = _enter(section, opened, length, captions)
        if cut is not None and cut.choice.use == "fade":
            n = min(length(FADE), len(section) // 2)
            section[len(section) - n :] = [
                replace(f, light=f.light * _ease((n - 1 - k) / n))
                for k, f in enumerate(section[len(section) - n :])
            ]
        frames.extend(section)
        section = []

    for i in range(count):
        section.append(Frame(i))
        gap = after.get(i)
        if gap is None or gap.choice.use == "stitch":
            continue
        if gap.choice.use == "fill":
            parts = gap.missing + 1
            section += [Frame(i, ahead=k / parts) for k in range(1, parts)]
            continue
        close(gap)
        opened = gap
        if gap.choice.use == "split":
            videos.append(frames)
            frames = []
        elif gap.choice.use == "fade":
            n, edge = length(PAUSE), length(CAPTION_OUT)
            text = later(gap.seconds) if captions else ""
            frames += [
                Frame(i, light=0, caption=text, large=True,
                      caption_light=_ease(min(k + 1, n - k) / edge))
                for k in range(n)
            ]  # fmt: skip
    close(None)
    return [*videos, frames]


def _enter(
    section: list[Frame], gap: Gap, length: Callable[[float], int], captions: bool
) -> list[Frame]:
    """Changes the first frames after a cut."""
    choice = gap.choice
    result = list(section)
    if choice.use == "fade":
        n = min(length(FADE), len(section) // 2)
        for k in range(n):
            result[k] = replace(section[k], light=_ease((k + 1) / n))
    elif choice.use == "dissolve":
        n = min(length(DISSOLVE), len(section))
        for k in range(n):
            share = 1 - _ease((k + 1) / (n + 1))
            result[k] = replace(section[k], before=gap.after, share=share)
    elif choice.use == "closeup":
        hold, back, edge = length(CLOSE), length(RETURN), length(CAPTION_OUT)
        number, unit = duration(gap.seconds)
        text = f"+{number:g} {unit}" if captions else ""
        for k in range(min(hold + back, len(section))):
            wide = _ease((k + 1 - hold) / back)
            result[k] = replace(
                section[k],
                zoom=choice.zoom + (1 - choice.zoom) * wide,
                x=choice.x,
                y=choice.y,
                caption=text if k < hold + edge else "",
                caption_light=_ease((hold + edge - k) / edge),
            )
    return result


def video_paths(output: Path, count: int) -> list[Path]:
    if count == 1:
        return [output]
    return [output.with_name(f"{output.stem}-{i}{output.suffix}") for i in range(1, count + 1)]


def with_pictures(
    frames: Sequence[Frame], pictures: Iterator[tuple[int, np.ndarray]]
) -> Iterator[tuple[Frame, list[np.ndarray]]]:
    """Gives every frame the pictures it needs, holding only those that are still of use."""
    held: dict[int, np.ndarray] = {}

    def get(wanted: int) -> np.ndarray:
        while wanted not in held:
            number, picture = next(pictures)
            held[number] = picture
        return held[wanted]

    def forget(before: int, frame: Frame) -> None:
        for number in [i for i in held if i < before and i != frame.before]:
            del held[number]

    for frame in frames:
        # From the first to the last, because the pictures come in this order.
        old = [] if frame.before is None else [get(frame.before)]
        if frame.mix:
            # Added up one by one, as many large pictures would not fit into memory.
            total = None
            for number, share in frame.mix:
                total = _add(total, get(number), share)
                forget(number, frame)
            yield frame, [cv2.convertScaleAbs(total), *old]
        else:
            following = [get(frame.photo + 1)] if frame.ahead else []
            yield frame, [get(frame.photo), *following, *old]
            # The last photo may still be needed for dissolving, if a cut follows.
            forget(frame.photo, frame)


def _add(total: np.ndarray | None, picture: np.ndarray, share: float) -> np.ndarray:
    if total is None:
        return cv2.multiply(picture, (share,) * 4, dtype=cv2.CV_32F)
    return cv2.addWeighted(total, 1, picture, share, 0, dst=total, dtype=cv2.CV_32F)


def compose(frame: Frame, pictures: list[np.ndarray]) -> np.ndarray:
    """The frame at full light, without overlay and caption. Always a new image."""
    image = pictures[0]
    if frame.ahead:
        image = rebuild(pictures[0], pictures[1], frame.ahead)
    if frame.before is not None:
        image = cv2.addWeighted(image, 1 - frame.share, pictures[-1], frame.share, 0)
    if frame.zoom > 1:
        image = close_up(image, frame.zoom, frame.x, frame.y)
    return image.copy() if image is pictures[0] else image


def shown_photo(frame: Frame, photos: Sequence[Photo]) -> Photo:
    """What the overlay tells about the frame. Rebuilt pictures keep the last known readings."""
    photo = photos[frame.photo]
    if not frame.ahead:
        return photo
    step = photos[frame.photo + 1].time - photo.time
    return replace(photo, time=photo.time + step * frame.ahead)


def finish(image: np.ndarray, frame: Frame) -> np.ndarray:
    """Fades the image and writes the caption on it."""
    if frame.light < 1:
        image = cv2.convertScaleAbs(image, alpha=max(frame.light, 0))
    if frame.caption and frame.caption_light > 0:
        h, w = image.shape[:2]
        font = load_font(max(8, round(h * (0.045 if frame.large else 0.035))))
        left, top, right, bottom = font.getbbox(frame.caption)
        margin = round(h * 0.04)
        size = (min(right - left + 2, w), min(bottom - top + 2, h))
        tile = Image.new("L", size)
        ImageDraw.Draw(tile).text((1 - left, 1 - top), frame.caption, fill=255, font=font)
        if frame.large:
            x, y = (w - size[0]) // 2, (h - size[1]) // 2
        else:
            x, y = max(0, w - margin - size[0]), max(0, h - margin - size[1])
        part = image[y : y + size[1], x : x + size[0]]
        cover = np.asarray(tile)[:, :, None] * (0.92 * frame.caption_light / 255)
        part[:] = np.rint(part * (1 - cover) + 255 * cover)
    return image


def close_up(image: np.ndarray, zoom: float, x: float, y: float) -> np.ndarray:
    """Part of the image, enlarged to its full size. It never reaches over the edge."""
    h, w = image.shape[:2]
    left = min(max(x * w - w / zoom / 2, 0), w - w / zoom)
    top = min(max(y * h - h / zoom / 2, 0), h - h / zoom)
    to_image = np.array(
        [[1 / zoom, 0, left + 0.5 / zoom - 0.5], [0, 1 / zoom, top + 0.5 / zoom - 0.5]]
    )
    return cv2.warpAffine(
        image,
        to_image,
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def rebuild(first: np.ndarray, second: np.ndarray, t: float) -> np.ndarray:
    """The picture that is missing a share `t` of the way from the first to the second.

    The movement between the two is measured in both directions. Each picture is moved to the
    point in time wanted, and the two are blended.
    """
    h, w = first.shape[:2]
    scale = min(1, FLOW_SIDE / max(h, w))
    size = (max(16, round(w * scale)), max(16, round(h * scale)))
    a, b = (
        cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
        for p in (first, second)
    )
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    onward, backward = flow.calc(a, b, None), flow.calc(b, a, None)

    def moved(picture: np.ndarray, movement: np.ndarray, share: float) -> np.ndarray:
        movement = cv2.resize(movement, (w, h), interpolation=cv2.INTER_LINEAR)
        columns = np.arange(w, dtype=np.float32) - movement[:, :, 0] * (share * w / size[0])
        rows = np.arange(h, dtype=np.float32)[:, None] - movement[:, :, 1] * (share * h / size[1])
        return cv2.remap(
            picture,
            columns.astype(np.float32),
            rows.astype(np.float32),
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    return cv2.addWeighted(moved(first, onward, t), 1 - t, moved(second, backward, 1 - t), t, 0)
