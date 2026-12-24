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
from .noise import reduce_noise, windows
from .overlay import Overlay
from .plan import Plan, find_dark, make_plan
from .render import light, render_photo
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
    dark: list[str] = field(default_factory=list)  # almost black and left out
    camera_moves: list[str] = field(default_factory=list)  # first photo after each move


def make_video(
    inputs: Path | Sequence[Path],
    output: Path,
    settings: Settings | None = None,
    *,
    manifest: Path | None = None,
    span: Range = Range(),  # noqa: B008 - immutable
    use_cache: bool = True,
    workers: int | None = None,
    progress: Progress = lambda step, done, total: None,
) -> Summary:
    settings = settings or Settings()
    inputs = [inputs] if isinstance(inputs, Path) else list(inputs)
    workers = workers or min(os.cpu_count() or 1, 8)
    if output.suffix.lower() != ".mp4":
        raise SproutreelError(f"The video's name must end in .mp4, not '{output.name}'")
    if not output.parent.is_dir():
        raise SproutreelError(f"Folder not found: {output.parent}")
    listed = load_photos(inputs, manifest, settings.zone, span, workers, progress)
    if not listed.photos:
        where = " in this range" if span.start or span.end else ""
        raise SproutreelError(f"No photos found{where} in {', '.join(map(str, inputs))}")

    # Photos are already processed side by side. More threads inside each step only add load.
    cv2.setNumThreads(1)
    stabilize = settings.stabilize.enabled
    if use_cache:
        measured = measure_cached(inputs, listed.photos, stabilize, workers, progress)
    else:
        measured = measure(listed.photos, stabilize, workers, progress)
    if not measured.shots:
        raise SproutreelError(f"None of the {len(listed.photos)} photos can be read")

    dark: list[str] = []
    if settings.brightness.skip_dark:
        found = find_dark(measured.shots, settings.brightness.window)
        dark = [measured.shots[i].key for i in sorted(found)]
        measured.shots = [s for i, s in enumerate(measured.shots) if i not in found]

    by_key = {photo.key: photo for photo in listed.photos}
    photos = [by_key[shot.key] for shot in measured.shots]
    plan = make_plan(measured, settings)
    overlay = Overlay(settings, plan.width, plan.height, photos[0].time)

    shadows = settings.shadows
    darkeners = [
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

    def straighten(i: int) -> np.ndarray:
        return render_photo(photos[i], measured.shots[i], plan, i)

    def finish(item: tuple[int, tuple[list[np.ndarray], int]]) -> np.ndarray:
        i, (images, middle) = item
        # Neighbours need the image as it is, so it is copied before anything is drawn on it.
        image = reduce_noise(images, middle) if len(images) > 1 else images[0]
        shot = measured.shots[i]
        if darkener := darkeners[shot.segment]:
            image = darkener.apply(image, light(shot, plan, i))
        overlay.draw(image, photos[i])
        return image

    straight = ordered_map(straighten, range(len(photos)), workers)
    reach = settings.noise.photos // 2 if settings.noise.enabled else 0
    frames = ordered_map(finish, enumerate(windows(straight, reach)), workers)

    with VideoWriter(output, plan.width, plan.height, settings.video) as video:
        for i, image in enumerate(frames):
            video.write(image)
            progress("Rendering", i + 1, len(photos))

    shots = measured.shots
    return Summary(
        output,
        video.written,
        settings.video.fps,
        listed,
        measured,
        plan,
        [s.key for s in shots if not s.aligned],
        dark,
        [b.key for a, b in zip(shots, shots[1:], strict=False) if a.segment != b.segment],
    )
