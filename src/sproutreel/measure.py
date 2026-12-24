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
from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path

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
from .manifest import LooseFile, PackedFile, Photo
from .threads import Progress, ordered_map

SMALL = 1000  # long side of the small copy
RUN = 5  # this many photos in a row that agree with each other start a new reference
SAMPLES = 40  # photos compared to find the plant
GAMMA = 2.2

# Raise this when a change in this file, align.py or cloth.py can change the results.
CACHE_VERSION = 3


@dataclass
class Shot:
    """What pass 1 found out about one photo."""

    key: str  # Photo.key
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


def read_small(
    file: LooseFile | PackedFile, color: bool = False
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """A small grayscale or BGR copy and the full size, or None if the photo is damaged."""
    try:
        data = file.read()
        with Image.open(BytesIO(data)) as image:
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
        copy = cv2.imdecode(
            np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
        )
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
    result = Measurement([])
    camera = _CameraFollower()

    def look(photo: Photo) -> tuple[tuple[int, int], Features | None] | None:
        copy = read_small(photo.file)
        return copy and (copy[1], find_features(copy[0]) if stabilize else None)

    looked = zip(photos, ordered_map(look, photos, workers), strict=True)
    for i, (photo, found) in enumerate(looked):
        progress("Looking at photos", i + 1, len(photos))
        if found is None:
            result.unreadable.append(photo.key)
            continue
        readable.append(photo)
        sizes.append(found[0])
        if stabilize:
            camera.add(found[1])
    if not readable:
        return result

    if stabilize:
        rough, segments = camera.finish()
    else:
        rough, segments = [np.eye(3) for _ in readable], [0] * len(readable)

    order = {photo.key: i for i, photo in enumerate(readable)}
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
                    readable[i].key,
                    sizes[i],
                    _fit(sizes[i]),
                    transform.tolist(),
                    level,
                    segment,
                    rough[i] is not None,
                )
            )
    result.shots.sort(key=lambda shot: order[shot.key])
    return result


@dataclass
class _Reference:
    features: Features
    base: np.ndarray  # from the first photo of the segment to this one
    segment: int


class _CameraFollower:
    """Gives every photo a rough transform (None = failed) and a segment number.

    Everything is compared with one reference, because comparing neighbours lets small errors
    and the plant's growth add up. A new reference is only taken when several photos in a row
    fail but agree with each other. If the first of them still matches the last good photo,
    the scene has changed and the new reference is tied to the old one. If not, the camera was
    moved, and a new segment starts.

    Photos are added one by one, and only the few that are still needed are remembered.
    """

    OPENING = 20  # photos among which the first reference is chosen
    OLD = 4  # earlier references to try, for a camera that is put back

    def __init__(self) -> None:
        self.rough: list[np.ndarray | None] = []
        self.segments: list[int] = []
        self.references: list[_Reference] = []  # newest first
        self.opening: list[Features] = []
        self.last_good: tuple[Features, np.ndarray, int] | None = None
        self.failed: list[tuple[int, Features]] = []  # the latest failures in a row

    def add(self, features: Features) -> None:
        self.rough.append(None)
        self.segments.append(0)
        if self.references:
            self._place(len(self.rough) - 1, features)
        else:
            self.opening.append(features)
            if len(self.opening) == self.OPENING:
                self._open()

    def _open(self) -> None:
        """Start with the first photo that others agree with, in case the first ones are bad."""
        photos, self.opening = self.opening, []
        first = next(
            (
                i
                for i in range(len(photos))
                if any(rough_align(photos[i], other) is not None for other in photos[i + 1 : i + 4])
            ),
            0,
        )
        self.references = [_Reference(photos[first], np.eye(3), 0)]
        for i, features in enumerate(photos):
            if i == first:
                self._succeed(i, features, np.eye(3), 0)
            else:
                self._place(i, features)

    def _succeed(self, i: int, features: Features, transform: np.ndarray, segment: int) -> None:
        self.rough[i], self.segments[i] = transform, segment
        self.last_good = (features, transform, segment)
        self.failed = []

    def _place(self, i: int, features: Features) -> None:
        for reference in self.references:
            found = rough_align(reference.features, features)
            if found is not None:
                self._succeed(i, features, found @ reference.base, reference.segment)
                return
        # As the plant grows, less and less of the reference is left to match. A photo from
        # shortly before still looks the same, and the small error of this step is removed later
        # by the precise one. The photo still counts as a failure, so these never form a chain.
        if self.last_good is not None:
            good, transform, segment = self.last_good
            link = rough_align(good, features)
            if link is not None:
                self.rough[i], self.segments[i] = link @ transform, segment
        self.failed = [*self.failed, (i, features)][-RUN:]
        if len(self.failed) < RUN or self.last_good is None:
            return
        first = self.failed[0][1]
        relative = [rough_align(first, other) for _, other in self.failed[1:]]
        if any(r is None for r in relative):
            return
        good, transform, segment = self.last_good
        link = rough_align(good, first)
        if link is not None:
            base = link @ transform
        else:
            base = np.eye(3)
            segment = max(self.segments) + 1
        self.references = [_Reference(first, base, segment), *self.references][: self.OLD + 1]
        for (j, other), r in zip(list(self.failed), [np.eye(3), *relative], strict=True):
            self._succeed(j, other, r @ base, segment)

    def finish(self) -> tuple[list[np.ndarray | None], list[int]]:
        if self.opening:
            self._open()
        # A failed photo belongs with the photo before it.
        current = next(s for r, s in zip(self.rough, self.segments, strict=True) if r is not None)
        for i, transform in enumerate(self.rough):
            if transform is None:
                self.segments[i] = current
            else:
                current = self.segments[i]
        return self.rough, self.segments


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
        copy = read_small(photos[i].file, color)
        if copy is None:
            raise OSError(f"{photos[i].key} changed while it was being measured")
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

    def level(small: np.ndarray, transform: np.ndarray) -> float:
        seen = warp_to_reference(small, transform, reference.shape)
        # Dark photos have few distinct tones, so a median would jump between them. The mean
        # of the middle part ignores odd pixels as well and has no steps.
        ratios = np.sort((_linear(seen[usable]) + 1e-4) / base)
        cut = len(ratios) // 5
        return float(ratios[cut : len(ratios) - cut].mean())

    def refined(i: int) -> tuple[np.ndarray | None, float | None]:
        transform = rough[i]
        if transform is None:
            return None, None
        small = read(i)
        if stabilize and i != anchor:
            transform = refine(reference, small, transform, static)
        return transform, level(small, transform)

    measured = list(ordered_map(refined, range(len(photos)), workers))
    transforms = _fill_gaps([t for t, _ in measured])
    for i, (transform, (_, bright)) in enumerate(zip(transforms, measured, strict=True)):
        # Brightness is only comparable in the right place, so these had to wait for one.
        yield transform, level(read(i), transform) if bright is None else bright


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
        parts.append([photo.key, *photo.file.fingerprint()])
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def measure_cached(
    inputs: Sequence[Path],
    photos: list[Photo],
    stabilize: bool,
    workers: int,
    progress: Progress,
) -> Measurement:
    """Measure, or reuse the last result for these inputs if nothing it depends on changed."""
    key = _fingerprint(photos, stabilize)
    # With and without stabilizing are kept side by side, so switching does not measure again.
    paths = json.dumps([str(p.resolve()) for p in inputs] + [""] * (not stabilize))
    name = hashlib.sha256(paths.encode()).hexdigest()[:24] + ".json"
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
