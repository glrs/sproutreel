"""Makes the video: order, measure, decide, render, check."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .cloth import Darkener
from .encode import VideoWriter
from .errors import SproutreelError
from .manifest import PhotoList, Range, load_photos
from .measure import Measurement, measure, measure_cached
from .overlay import Overlay
from .plan import Plan, make_plan
from .render import render_photo
from .settings import Settings
from .threads import Progress, ordered_map


@dataclass
class Summary:
    output: Path
    frames: int
    fps: float
    listed: PhotoList
    measured: Measurement
    plan: Plan
    unaligned: list[str] = field(default_factory=list)
    camera_moves: list[str] = field(default_factory=list)  # first photo after each move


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


class Renderer:
    """Makes any frame of the video, in any order. Safe to use from several threads."""

    def __init__(
        self,
        listed: PhotoList,
        measured: Measurement,
        settings: Settings,
        plan: Plan | None = None,  # if it has been made already
    ):
        by_key = {photo.key: photo for photo in listed.photos}
        self.measured = measured
        self.photos = [by_key[shot.key] for shot in measured.shots]
        self.plan = plan = plan or make_plan(measured, settings)
        self.overlay = Overlay(settings, plan.width, plan.height, self.photos[0].time)
        shadows, size = settings.shadows, (plan.width, plan.height)
        self.darkeners = [
            Darkener(cloth, plan.view, size, shadows.strength, shadows.contrast)
            if cloth and shadows.enabled
            else None
            for cloth in measured.cloths
        ]

    def picture(self, i: int) -> np.ndarray:
        """Frame `i` without the overlay."""
        shot = self.measured.shots[i]
        return render_photo(self.photos[i], shot, self.plan, i, self.darkeners[shot.segment])

    def frame(self, i: int) -> np.ndarray:
        image = self.picture(i)
        self.overlay.draw(image, self.photos[i])
        return image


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
    """Pass 2. `only` renders a part of the frames, exactly as they are in the whole video."""
    check_output(output)
    cv2.setNumThreads(1)
    renderer = Renderer(listed, measured, settings)
    plan = renderer.plan
    frames = range(len(renderer.photos)) if only is None else only
    with VideoWriter(output, plan.width, plan.height, settings.video) as video:
        images = ordered_map(renderer.frame, frames, workers or default_workers())
        for done, image in enumerate(images, 1):
            video.write(image)
            progress("Rendering", done, len(frames))

    shots = measured.shots
    return Summary(
        output,
        video.written,
        settings.video.fps,
        listed,
        measured,
        plan,
        [s.key for s in shots if not s.aligned],
        [b.key for a, b in zip(shots, shots[1:], strict=False) if a.segment != b.segment],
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
