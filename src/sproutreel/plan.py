"""Decides crop and brightness for the whole video from the measurements."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .align import corner_shift
from .measure import Measurement, Shot
from .settings import Settings

TOO_DARK = 0.2  # share of the usual light below which a photo shows nothing useful


@dataclass
class Plan:
    width: int
    height: int
    # For each photo: maps a pixel of the video to a pixel of the small copy.
    transforms: list[np.ndarray]
    gains: list[float]  # brightness correction in linear light
    view: np.ndarray  # maps a pixel of the video to a pixel of the reference copy
    filled_edges: list[str] = field(default_factory=list)
    kept: float = 1.0  # share of the photo's width that is left after cropping


def make_plan(measured: Measurement, settings: Settings) -> Plan:
    shots = measured.shots
    first = shots[0]
    kept, center, filled = _crop(shots, settings.stabilize.min_keep)

    small_w, small_h = first.small
    width, height = _size(first, kept, settings.video.max_side)

    # Video pixel -> reference copy. Pixel centres sit at half positions, hence the 0.5s.
    sx, sy = small_w * kept / width, small_h * kept / height
    left, top = center[0] - small_w * kept / 2, center[1] - small_h * kept / 2
    view = np.array(
        [[sx, 0, left + sx / 2 - 0.5], [0, sy, top + sy / 2 - 0.5], [0, 0, 1]], dtype=float
    )

    gains = [1.0] * len(shots)
    if settings.brightness.enabled:
        gains = _gains(shots, settings.brightness.window)
    return Plan(
        width,
        height,
        [np.array(s.transform) @ view for s in shots],
        gains,
        view,
        [shots[i].key for i in sorted(filled)],
        kept,
    )


def video_size(measured: Measurement, settings: Settings) -> tuple[int, int]:
    """Width and height that the video gets, without planning the rest."""
    kept, _, _ = _crop(measured.shots, settings.stabilize.min_keep)
    return _size(measured.shots[0], kept, settings.video.max_side)


def _size(first: Shot, kept: float, max_side: int) -> tuple[int, int]:
    full_w, full_h = (side * kept for side in first.size)
    scale = min(1, max_side / max(full_w, full_h))
    return _even(full_w * scale), _even(full_h * scale)


def _even(length: float) -> int:
    """H.264 needs even sizes. Rounds down, so nothing outside the crop is needed."""
    return max(2, int(length + 1e-6) // 2 * 2)


def _crop(shots: list[Shot], min_keep: float) -> tuple[float, np.ndarray, set[int]]:
    """Largest view, in the photo's shape, that lies inside every photo.

    If a few photos moved so much that the view would get smaller than `min_keep`, those
    with the largest movement are left out of the decision and get their edges filled.
    """
    w, h = shots[0].small
    transforms = np.array([s.transform for s in shots])
    limits = np.array([s.small for s in shots], dtype=float)
    shifts = [corner_shift(t, np.eye(3), (h, w)) for t in transforms]
    by_shift = np.argsort(shifts, kind="stable")

    def best(count: int) -> tuple[float, np.ndarray]:
        chosen = by_shift[:count]
        return _largest_view(transforms[chosen], limits[chosen], w, h)

    kept, center = best(len(shots))
    if kept >= min_keep:
        return kept, center, set()
    low, high = 0, len(shots)  # best(low) is large enough, best(high) is not
    while high - low > 1:
        middle = (low + high) // 2
        if best(middle)[0] >= min_keep:
            low = middle
        else:
            high = middle
    if low == 0:
        return 1.0, np.array([w / 2, h / 2]), set(range(len(shots)))
    kept, center = best(low)
    return kept, center, {int(i) for i in by_shift[low:]}


def _largest_view(
    transforms: np.ndarray, limits: np.ndarray, w: int, h: int
) -> tuple[float, np.ndarray]:
    """Scale (at most 1) and centre of the largest w:h view inside all photos.

    A view of scale s around c fits a photo if its four corners do. Every such condition
    limits s by a straight line in c, so the best s is a concave function of c and closing in
    on the best grid point finds the maximum.
    """
    # Positions here are edges of the image, not pixel centres: pixel p covers p-0.5..p+0.5.
    a = transforms[:, :2, :2]
    t = transforms[:, :2, 2] + 0.5 - np.einsum("nij,j->ni", a, np.array([0.5, 0.5]))
    corners = np.array([[-w, -h], [w, -h], [-w, h], [w, h]]) / 2
    reach = np.abs(np.einsum("nij,kj->nki", a, corners)).max(1)  # per photo and direction

    center, span = np.array([w / 2, h / 2]), np.array([w, h]) / 2
    best = -np.inf
    steps = np.linspace(-1, 1, 9)
    for _ in range(18):
        grid = center + np.stack(np.meshgrid(steps, steps), -1).reshape(-1, 2) * span
        middle = np.einsum("nij,gj->gni", a, grid) + t
        room = np.minimum(middle, limits - middle) / reach
        scale = room.min((1, 2))
        k = int(scale.argmax())
        if scale[k] > best:
            best, center = float(scale[k]), grid[k]
        span = span / 2
    return (1.0, np.array([w / 2, h / 2])) if best > 1 - 1e-9 else (max(best, 0.0), center)


def find_dark(shots: list[Shot], window: int) -> set[int]:
    """Photos that are almost black although most of their neighbours are not."""
    levels = np.array([s.level for s in shots])
    half = window // 2
    return {
        i
        for i, level in enumerate(levels)
        if level < TOO_DARK * np.median(levels[max(0, i - half) : i + half + 1])
    }


def _gains(shots: list[Shot], window: int) -> list[float]:
    """Bring every photo to the usual brightness of its neighbours.

    The median ignores single odd photos, and the smoothing after it turns steps into gentle
    changes. Slow changes of the light stay visible.
    """
    logs = np.log([max(s.level, 1e-3) for s in shots])
    target = np.empty_like(logs)
    segments = np.array([s.segment for s in shots])
    for segment in np.unique(segments):
        index = np.flatnonzero(segments == segment)
        own = logs[index]
        half = window // 2
        middle = np.array(
            [np.median(own[max(0, i - half) : i + half + 1]) for i in range(len(own))]
        )
        target[index] = cv2.GaussianBlur(
            middle.reshape(-1, 1),
            (1, 2 * half + 1),
            sigmaX=max(window / 6, 0.5),
            borderType=cv2.BORDER_REPLICATE,
        ).ravel()
    return np.exp(np.clip(target - logs, np.log(0.4), np.log(2.5))).tolist()
