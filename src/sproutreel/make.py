"""Makes the video: order, measure, decide, render, check."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from .cloth import Darkener
from .encode import VideoWriter
from .errors import SproutreelError
from .gaps import (
    Frame,
    Gap,
    Pace,
    compose,
    find_gaps,
    find_pace,
    finish,
    plan_frames,
    shown_photo,
    unused_choices,
    video_paths,
    with_pictures,
)
from .manifest import PhotoList, Range, load_photos
from .measure import Measurement, measure, measure_cached
from .noise import reduce_noise, windows
from .overlay import Overlay, readings
from .plan import Plan, find_dark, make_plan
from .render import light, render_photo
from .settings import Settings
from .threads import Progress, ordered_map


@dataclass
class Summary:
    videos: list[Path]  # one, unless a gap divides it
    frames: int  # in all of them
    pace: Pace
    listed: PhotoList
    measured: Measurement
    plan: Plan
    unaligned: list[str] = field(default_factory=list)
    dark: list[str] = field(default_factory=list)  # almost black and left out
    camera_moves: list[str] = field(default_factory=list)  # first photo after each move
    gaps: list[Gap] = field(default_factory=list)
    rebuilt: int = 0  # frames that are no real photo
    unused_choices: list[str] = field(default_factory=list)  # gaps in the settings, not found


def _no_progress(step: str, done: int, total: int) -> None:
    pass


def default_workers() -> int:
    return min(os.cpu_count() or 1, 8)


def check_output(output: Path) -> None:
    if output.suffix.lower() != ".mp4":
        raise SproutreelError(f"The video's name must end in .mp4, not '{output.name}'")
    if not output.parent.is_dir():
        raise SproutreelError(f"Folder not found: {output.parent}")


def list_photos(
    inputs: Sequence[Path],
    settings: Settings,
    *,
    manifest: Path | None = None,
    span: Range = Range(),  # noqa: B008 - immutable
    workers: int | None = None,
    progress: Progress = _no_progress,
) -> PhotoList:
    """The photos to use, at least one."""
    workers = workers or default_workers()
    listed = load_photos(inputs, manifest, settings.zone, span, workers, progress)
    if not listed.photos:
        where = " in this range" if span.start or span.end else ""
        raise SproutreelError(f"No photos found{where} in {', '.join(map(str, inputs))}")
    return listed


def measure_photos(
    inputs: Sequence[Path],
    listed: PhotoList,
    settings: Settings,
    *,
    use_cache: bool = True,
    workers: int | None = None,
    progress: Progress = _no_progress,
) -> Measurement:
    """Pass 1. At least one photo could be read."""
    # Photos are already processed side by side. More threads inside each step only add load.
    cv2.setNumThreads(1)
    workers = workers or default_workers()
    stabilize = settings.stabilize.enabled
    if use_cache:
        measured = measure_cached(inputs, listed.photos, stabilize, workers, progress)
    else:
        measured = measure(listed.photos, stabilize, workers, progress)
    if not measured.shots:
        raise SproutreelError(f"None of the {len(listed.photos)} photos can be read")
    return measured


def without_dark(measured: Measurement, settings: Settings) -> tuple[Measurement, list[str]]:
    """The measurement without almost black photos, and the names of those photos."""
    if not settings.brightness.skip_dark:
        return measured, []
    found = find_dark(measured.shots, settings.brightness.window)
    shots = [s for i, s in enumerate(measured.shots) if i not in found]
    return replace(measured, shots=shots), [measured.shots[i].key for i in sorted(found)]


class Renderer:
    """Makes the frames of the video. Safe to use from several threads."""

    def __init__(
        self,
        listed: PhotoList,
        measured: Measurement,
        settings: Settings,
        like: Renderer | None = None,
    ):
        """`like` saves work. It must differ only in noise, shadows and overlay."""
        self.measured, self.dark = without_dark(measured, settings)
        by_key = {photo.key: photo for photo in listed.photos}
        self.photos = [by_key[shot.key] for shot in self.measured.shots]
        self.plan = plan = like.plan if like else make_plan(self.measured, settings)
        self.overlay = Overlay(
            settings, plan.width, plan.height, self.photos[0].time, readings(self.photos)
        )
        self.reach = settings.noise.photos // 2 if settings.noise.enabled else 0
        shadows = settings.shadows
        self.darkeners = [
            Darkener(
                cloth,
                plan.view,
                (plan.width, plan.height),
                shadows.strength,
                shadows.contrast,
                shadows.reflections,
            )
            if cloth and shadows.enabled
            else None
            for cloth in measured.cloths
        ]
        self._lock = threading.Lock()
        self._recent: OrderedDict[int, np.ndarray] = OrderedDict()
        if like:
            with like._lock:
                self._recent.update(like._recent)

    def _straighten(self, i: int) -> np.ndarray:
        return render_photo(self.photos[i], self.measured.shots[i], self.plan, i)

    def _finish(self, i: int, images: list[np.ndarray], middle: int) -> np.ndarray:
        # Neighbours need the image as it is, so this always returns a new one.
        image = reduce_noise(images, middle) if len(images) > 1 else images[0].copy()
        shot = self.measured.shots[i]
        if darkener := self.darkeners[shot.segment]:
            image = darkener.apply(image, light(shot, self.plan, i))
        return image

    def picture(self, i: int, workers: int = 1) -> np.ndarray:
        """Frame `i` without the overlay. Recently used photos are not read again."""
        near = range(max(0, i - self.reach), min(len(self.photos), i + self.reach + 1))

        def straight(k: int) -> np.ndarray:
            with self._lock:
                if k in self._recent:
                    self._recent.move_to_end(k)
                    return self._recent[k]
            image = self._straighten(k)
            with self._lock:
                self._recent[k] = image
                while len(self._recent) > 2 * self.reach + 2:
                    self._recent.popitem(last=False)
            return image

        images = list(ordered_map(straight, near, workers))
        return self._finish(i, images, i - near.start)

    def pictures(self, only: Collection[int], workers: int) -> Iterator[np.ndarray]:
        """What picture() gives for many photos in order, with every photo read once."""
        near = range(
            max(0, min(only) - self.reach), min(len(self.photos), max(only) + self.reach + 1)
        )

        def finish(item: tuple[int, tuple[list[np.ndarray], int]]) -> np.ndarray:
            i, (images, middle) = item
            return self._finish(i, images, middle)

        groups = enumerate(
            windows(ordered_map(self._straighten, near, workers), self.reach), near.start
        )
        return ordered_map(finish, (g for g in groups if g[0] in only), workers)

    def frames(self, planned: Sequence[Frame], workers: int) -> Iterator[np.ndarray]:
        """Finished frames of the video, in order."""
        needed = set().union(*(f.needs for f in planned))

        def draw(item: tuple[Frame, list[np.ndarray]]) -> np.ndarray:
            frame, pictures = item
            image = compose(frame, pictures)
            self.overlay.draw(image, shown_photo(frame, self.photos))
            return finish(image, frame)

        pictures = zip(sorted(needed), self.pictures(needed, workers), strict=True)
        return ordered_map(draw, with_pictures(planned, pictures), workers)


def plan_all(count: int, gaps: list[Gap], pace: Pace, settings: Settings) -> list[list[Frame]]:
    blend = settings.video.extra_photos == "blend"
    return plan_frames(count, gaps, pace.fps, settings.gaps.show_time, pace.step, blend)


def render_video(
    listed: PhotoList,
    measured: Measurement,
    output: Path,
    settings: Settings,
    *,
    only: range | None = None,
    workers: int | None = None,
    progress: Progress = _no_progress,
) -> Summary:
    """Pass 2. `only` renders the frames of some photos, as they are in the whole video.

    Where the settings divide the video at a gap, several numbered videos are made instead.
    A part chosen with `only` always becomes one video.
    """
    check_output(output)
    cv2.setNumThreads(1)
    renderer = Renderer(listed, measured, settings)
    plan, measured = renderer.plan, renderer.measured
    gaps = find_gaps(renderer.photos, settings)
    pace = find_pace(len(renderer.photos), gaps, settings.video)
    videos = plan_all(len(renderer.photos), gaps, pace, settings)
    if only is not None:
        videos = [[f for frames in videos for f in frames if f.photo in only]]
    paths = video_paths(output, len(videos))
    encoding = replace(settings.video, fps=pace.fps)
    total, done = sum(map(len, videos)), 0
    for path, frames in zip(paths, videos, strict=True):
        with VideoWriter(path, plan.width, plan.height, encoding) as video:
            for image in renderer.frames(frames, workers or default_workers()):
                video.write(image)
                done += 1
                progress("Rendering", done, total)

    shots = measured.shots
    return Summary(
        paths,
        done,
        pace,
        listed,
        measured,
        plan,
        [s.key for s in shots if not s.aligned],
        renderer.dark,
        [b.key for a, b in zip(shots, shots[1:], strict=False) if a.segment != b.segment],
        gaps,
        sum(f.ahead > 0 for frames in videos for f in frames),
        unused_choices(gaps, settings),
    )


def make_video(
    inputs: Path | Sequence[Path],
    output: Path,
    settings: Settings | None = None,
    *,
    manifest: Path | None = None,
    span: Range = Range(),  # noqa: B008 - immutable
    use_cache: bool = True,
    workers: int | None = None,
    progress: Progress = _no_progress,
) -> Summary:
    settings = settings or Settings()
    inputs = [inputs] if isinstance(inputs, Path) else list(inputs)
    check_output(output)
    listed = list_photos(
        inputs, settings, manifest=manifest, span=span, workers=workers, progress=progress
    )
    measured = measure_photos(
        inputs, listed, settings, use_cache=use_cache, workers=workers, progress=progress
    )
    return render_video(listed, measured, output, settings, workers=workers, progress=progress)
