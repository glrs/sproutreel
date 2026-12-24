"""Pass 1: measure shake and brightness, and find the cloth, on small copies of all photos.

Each photo is read twice as a small copy: once to match it roughly and learn where the plant
is, and once to measure it precisely with the plant masked out. Small copies are not kept, so
memory use does not grow with the number of photos.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np
from PIL import Image, ImageOps

from .align import (
    Features,
    corner_shift,
    find_features,
    refine,
    rough_align,
    static_area,
    warp_to_reference,
)
from .cloth import Cloth, find_cloth
from .manifest import Photo

SMALL = 1000  # long side of the small copy
RUN = 5  # this many photos in a row that agree with each other start a new reference
SAMPLES = 40  # photos compared to find the plant
GAMMA = 2.2

# Raise this when a change in this file, align.py or cloth.py can change the results.
CACHE_VERSION = 1

T = TypeVar("T")
R = TypeVar("R")
Progress = Callable[[str, int, int], None]


@dataclass
class Shot:
    """What pass 1 found out about one photo."""

    name: str
    size: tuple[int, int]  # full size, width and height, as displayed
    small: tuple[int, int]  # size of the small copy the transform refers to
    transform: list[list[float]]
    level: float  # brightness compared with the reference, in linear light
    segment: int  # photos in one segment share a camera position
    aligned: bool


@dataclass
class Measurement:
    shots: list[Shot]
    unreadable: list[str] = field(default_factory=list)
    # The bare cloth of each segment, or None where no dark cloth was found.
    cloths: list[Cloth | None] = field(default_factory=list)


def ordered_map(work: Callable[[T], R], items: Iterable[T], workers: int) -> Iterator[R]:
    """Run work in threads and yield the results in the order of the items.

    Only a few items are in progress at a time, so finished results cannot pile up in memory.
    """
    items = iter(items)
    pool = ThreadPoolExecutor(workers)
    try:
        waiting = []
        for item in items:
            waiting.append(pool.submit(work, item))
            if len(waiting) > workers:
                yield waiting.pop(0).result()
        while waiting:
            yield waiting.pop(0).result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def read_small(path: Path, color: bool = False) -> tuple[np.ndarray, tuple[int, int]] | None:
    """A small grayscale or BGR copy and the full size, or None if the photo is damaged."""
    try:
        with Image.open(path) as image:
            full = image.size
            if image.format == "JPEG":
                # JPEG can be decoded straight to a smaller size, which is much faster.
                turned = image.getexif().get(0x0112, 1) in (5, 6, 7, 8)
                mode = "RGB" if color else "L"
                image.draft(mode, _fit(full))
                copy = np.asarray(ImageOps.exif_transpose(image).convert(mode))
                if color:
                    copy = cv2.cvtColor(copy, cv2.COLOR_RGB2BGR)
                if turned:
                    full = full[::-1]
            else:
                image.load()  # raises on a cut-off file
                copy = None
    except Exception:  # Pillow raises many different types for damaged files
        return None
    if copy is None:
        copy = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
        if copy is None:
            return None
        full = copy.shape[1::-1]
    return cv2.resize(copy, _fit(full), interpolation=cv2.INTER_AREA), full


def _fit(size: tuple[int, int]) -> tuple[int, int]:
    scale = min(1, SMALL / max(size))
    return max(1, round(size[0] * scale)), max(1, round(size[1] * scale))


def measure(photos: list[Photo], stabilize: bool, workers: int, progress: Progress) -> Measurement:
    """Measure all photos. Photos that cannot be read are left out and reported."""
    readable: list[Photo] = []
    sizes: list[tuple[int, int]] = []
    features: list[Features | None] = []
    result = Measurement([])

    def look(photo: Photo) -> tuple[tuple[int, int], Features | None] | None:
        copy = read_small(photo.path)
        return copy and (copy[1], find_features(copy[0]) if stabilize else None)

    for i, (photo, found) in enumerate(
        zip(photos, ordered_map(look, photos, workers), strict=True)
    ):
        progress("Looking at photos", i + 1, len(photos))
        if found is None:
            result.unreadable.append(photo.name)
        else:
            readable.append(photo)
            sizes.append(found[0])
            features.append(found[1])
    if not readable:
        return result

    if stabilize:
        rough, segments = _follow_camera(features, workers)
    else:
        rough, segments = [np.eye(3) for _ in readable], [0] * len(readable)
    features.clear()

    order = {photo.name: i for i, photo in enumerate(readable)}
    done = 0
    for segment in sorted(set(segments)):
        members = [i for i, s in enumerate(segments) if s == segment]
        group = _measure_segment(
            [readable[i] for i in members], [rough[i] for i in members], stabilize, workers
        )
        result.cloths.append(next(group))
        for i, (transform, level) in zip(members, group, strict=True):
            done += 1
            progress("Measuring shake and brightness", done, len(readable))
            result.shots.append(
                Shot(
                    readable[i].name,
                    sizes[i],
                    _fit(sizes[i]),
                    transform.tolist(),
                    level,
                    segment,
                    rough[i] is not None,
                )
            )
    result.shots.sort(key=lambda shot: order[shot.name])
    return result


def _follow_camera(
    features: list[Features], workers: int
) -> tuple[list[np.ndarray | None], list[int]]:
    """Rough transform (None = failed) and segment number for every photo.

    Everything is compared with one reference, because comparing neighbours lets small errors
    and the plant's growth add up. A new reference is only taken when several photos in a row
    fail but agree with each other. If the first of them still matches the last good photo,
    the scene has changed and the new reference is tied to the old one. If not, the camera was
    moved, and a new segment starts.
    """
    n = len(features)
    # Start with the first photo that others agree with, in case the first ones are bad.
    first = next(
        (
            i
            for i in range(min(n - 1, 20))
            if any(
                rough_align(features[i], features[j]) is not None
                for j in range(i + 1, min(i + 4, n))
            )
        ),
        0,
    )
    rough: list[np.ndarray | None] = [None] * n
    segments = [0] * n
    reference, base, segment = first, np.eye(3), 0
    while True:
        # Photos that already match an earlier reference keep it, so a camera that is moved
        # and put back does not cause a second jump.
        rough[reference], segments[reference] = base, segment
        todo = [i for i in range(n) if rough[i] is None and (segment == 0 or i > reference)]
        found = ordered_map(
            lambda i, ref=features[reference]: rough_align(ref, features[i]), todo, workers
        )
        for i, transform in zip(todo, found, strict=True):
            if transform is not None:
                rough[i], segments[i] = transform @ base, segment

        new = _next_reference(features, rough, reference + 1)
        if new is None:
            break
        good = max(i for i in range(new) if rough[i] is not None)
        link = rough_align(features[good], features[new])
        if link is not None:
            base, segment = link @ rough[good], segments[good]
        else:
            base, segment = np.eye(3), max(segments) + 1
        reference = new

    current = segments[next(i for i in range(n) if rough[i] is not None)]
    for i in range(n):
        if rough[i] is None:
            segments[i] = current
        else:
            current = segments[i]
    return rough, segments


def _next_reference(
    features: list[Features], rough: list[np.ndarray | None], start: int
) -> int | None:
    for i in range(start, len(features) - RUN + 1):
        if any(rough[j] is not None for j in range(i, i + RUN)):
            continue
        if all(rough_align(features[i], features[j]) is not None for j in range(i + 1, i + RUN)):
            return i
    return None


def _fill_gaps(transforms: list[np.ndarray | None]) -> list[np.ndarray]:
    """Give photos that could not be aligned a position between their neighbours."""
    known = [i for i, t in enumerate(transforms) if t is not None]
    angle = [np.arctan2(transforms[i][1, 0], transforms[i][0, 0]) for i in known]
    x = [transforms[i][0, 2] for i in known]
    y = [transforms[i][1, 2] for i in known]
    filled = []
    for i, t in enumerate(transforms):
        if t is None:
            a = np.interp(i, known, angle)
            t = np.array(
                [
                    [np.cos(a), -np.sin(a), np.interp(i, known, x)],
                    [np.sin(a), np.cos(a), np.interp(i, known, y)],
                    [0, 0, 1],
                ]
            )
        filled.append(t)
    return filled


def _linear(tones: np.ndarray) -> np.ndarray:
    return (tones.astype(np.float32) / 255) ** GAMMA


def _measure_segment(
    photos: list[Photo], rough: list[np.ndarray | None], stabilize: bool, workers: int
) -> Iterator:
    """Yields the cloth, then (transform, brightness level) for every photo in order."""
    good = [i for i, t in enumerate(rough) if t is not None]
    # The reference is the photo that every transform starts from.
    anchor = min(good, key=lambda i: corner_shift(rough[i], np.eye(3), (SMALL, SMALL)))

    def read(i: int, color: bool = False) -> np.ndarray:
        copy = read_small(photos[i].path, color)
        if copy is None:
            raise OSError(f"{photos[i].path} changed while it was being measured")
        return copy[0]

    reference = read(anchor)
    if stabilize:
        # `anchor` may sit a little off the origin after a change of reference.
        reference = warp_to_reference(reference, rough[anchor], reference.shape)
    picks = [good[int(k)] for k in np.linspace(0, len(good) - 1, min(SAMPLES, len(good)))]
    aligned = np.stack(
        list(
            ordered_map(
                lambda i: warp_to_reference(read(i, True), rough[i], reference.shape),
                dict.fromkeys(picks),
                workers,
            )
        )
    )
    static = static_area(reference, [cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in aligned])
    still = static > 0
    yield find_cloth(aligned)
    del aligned

    # Pixels to judge brightness by: still, and neither lost in the dark nor overexposed.
    usable = still & (reference > 40) & (reference < 230)
    if usable.sum() < 500:
        usable = still & (reference >= np.quantile(reference[still], 0.95)) & (reference < 250)
    if usable.sum() < 50:
        usable = still
    base = _linear(reference[usable]) + 1e-4

    def refined(i: int) -> tuple[np.ndarray | None, float]:
        small = read(i)
        transform = rough[i]
        if transform is not None and stabilize and i != anchor:
            transform = refine(reference, small, transform, static)
        seen = warp_to_reference(
            small, transform if transform is not None else np.eye(3), reference.shape
        )
        # Dark photos have few distinct tones, so a median would jump between them. The mean
        # of the middle part ignores odd pixels as well and has no steps.
        ratios = np.sort((_linear(seen[usable]) + 1e-4) / base)
        cut = len(ratios) // 5
        level = float(ratios[cut : len(ratios) - cut].mean())
        return transform, level

    measured = list(ordered_map(refined, range(len(photos)), workers))
    transforms = _fill_gaps([t for t, _ in measured])
    yield from zip(transforms, (level for _, level in measured), strict=True)


# --- Cache ---


def cache_folder() -> Path:
    if custom := os.environ.get("SPROUTREEL_CACHE"):
        return Path(custom)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "sproutreel"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "sproutreel"


def _fingerprint(photos: list[Photo], stabilize: bool) -> str:
    parts: list = [CACHE_VERSION, cv2.__version__, SMALL, RUN, SAMPLES, stabilize]
    for photo in photos:
        info = photo.path.stat()
        parts.append([photo.name, info.st_size, info.st_mtime_ns, info.st_ctime_ns])
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def measure_cached(
    folder: Path, photos: list[Photo], stabilize: bool, workers: int, progress: Progress
) -> Measurement:
    """Measure, or reuse the last result for this folder if nothing it depends on changed."""
    key = _fingerprint(photos, stabilize)
    name = hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:24] + ".json"
    path = cache_folder() / name
    with suppress(OSError, ValueError, KeyError, TypeError):
        saved = json.loads(path.read_text())
        if saved["key"] == key:
            result = saved["result"]
            return Measurement(
                [Shot(**shot) for shot in result["shots"]],
                result["unreadable"],
                [c and Cloth.from_json(c) for c in result["cloths"]],
            )
    result = measure(photos, stabilize, workers, progress)
    # The cache only saves time, so a full or read-only disk must not stop the run.
    with suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.partial")
        saved = {
            "shots": [asdict(shot) for shot in result.shots],
            "unreadable": result.unreadable,
            "cloths": [c and c.to_json() for c in result.cloths],
        }
        partial.write_text(json.dumps({"key": key, "result": saved}))
        partial.replace(path)
    return result
