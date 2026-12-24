"""Removes grain by averaging each frame with its neighbours wherever nothing moves.

Grain is different in every photo, so on a still pot or cloth the average of five photos has
less than half of it. Where something moves, the frame keeps its own pixels.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator

import cv2
import numpy as np

SHRINK = 4  # movement is judged on copies this much smaller, where grain hardly shows
TOLERANCE = 8  # tones by which small copies may differ and still show the same thing
STRIP = 256  # rows averaged at a time, to need little memory


def windows(frames: Iterable[np.ndarray], reach: int) -> Iterator[tuple[list[np.ndarray], int]]:
    """For every frame: the frames up to `reach` away from it, and its position among them."""
    held: deque[np.ndarray] = deque()
    middle = 0
    for frame in frames:
        held.append(frame)
        if len(held) > middle + reach:
            yield list(held), middle
            middle += 1
            if middle > reach:
                held.popleft()
                middle -= 1
    while middle < len(held):
        yield list(held), middle
        middle += 1
        if middle > reach:
            held.popleft()
            middle -= 1


def reduce_noise(frames: list[np.ndarray], middle: int) -> np.ndarray:
    """Average frames[middle] with the others where they show the same thing. Always a new image."""
    frame = frames[middle]
    h, w = frame.shape[:2]
    own = _soft(frame)
    others, weights = [], []
    for i, other in enumerate(frames):
        if i == middle:
            continue
        difference = cv2.absdiff(own, _soft(other)).max(2)
        # Movement counts for its surroundings too, or a moving edge would leave a trail.
        difference = cv2.dilate(difference, np.ones((3, 3), np.uint8))
        still = np.clip(2 - 2 * difference / TOLERANCE, 0, 1)
        if still.any():
            others.append(other)
            weights.append(cv2.resize(still, (w, h), interpolation=cv2.INTER_LINEAR))
    if not others:
        return frame.copy()
    result = np.empty_like(frame)
    for top in range(0, h, STRIP):
        rows = np.s_[top : top + STRIP]
        total = frame[rows].astype(np.float32)
        count = np.ones(total.shape[:2], np.float32)
        for other, weight in zip(others, weights, strict=True):
            total += cv2.multiply(other[rows], cv2.merge([weight[rows]] * 3), dtype=cv2.CV_32F)
            count += weight[rows]
        result[rows] = cv2.divide(total, cv2.merge([count] * 3), dtype=cv2.CV_8U)
    return result


def _soft(frame: np.ndarray) -> np.ndarray:
    size = (max(1, frame.shape[1] // SHRINK), max(1, frame.shape[0] // SHRINK))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(small, (0, 0), 1)
