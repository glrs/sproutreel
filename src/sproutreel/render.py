"""Pass 2 for one photo: load, straighten, crop, resize and correct the brightness."""

from __future__ import annotations

import cv2
import numpy as np

from .errors import SproutreelError
from .manifest import Photo
from .measure import GAMMA, Shot
from .plan import Plan

_REDUCED = {
    1: cv2.IMREAD_COLOR,
    2: cv2.IMREAD_REDUCED_COLOR_2,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    8: cv2.IMREAD_REDUCED_COLOR_8,
}


def render_photo(photo: Photo, shot: Shot, plan: Plan, index: int) -> np.ndarray:
    small_w, small_h = shot.small
    to_small = plan.transforms[index]
    # Photo pixels per video pixel. Reading at half size is enough when this is over 2.
    ratio = np.hypot(to_small[0, 0], to_small[1, 0]) * shot.size[0] / small_w
    reduce = max(r for r in _REDUCED if r <= max(ratio, 1))
    image = cv2.imdecode(np.frombuffer(photo.file.read(), np.uint8), _REDUCED[reduce])
    if image is None:
        raise SproutreelError(f"Cannot read {photo.key}. It was readable a moment ago.")

    h, w = image.shape[:2]
    fx, fy = w / small_w, h / small_h
    to_photo = np.array([[fx, 0, (fx - 1) / 2], [0, fy, (fy - 1) / 2], [0, 0, 1]]) @ to_small
    ratio /= reduce
    if ratio > 1.1:  # soften details finer than a video pixel, or edges would shimmer
        image = cv2.GaussianBlur(image, (0, 0), 0.45 * np.sqrt(ratio**2 - 1))
    frame = cv2.warpAffine(
        image,
        to_photo[:2],
        (plan.width, plan.height),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return adjust_brightness(frame, plan.gains[index])


def light(shot: Shot, plan: Plan, index: int) -> float:
    """How bright tones are in the finished frame compared with the reference."""
    return (shot.level * plan.gains[index]) ** (1 / GAMMA)


def adjust_brightness(frame: np.ndarray, gain: float) -> np.ndarray:
    if abs(gain - 1) < 1e-3:
        return frame
    tones = np.arange(256) / 255
    table = np.rint(255 * np.minimum(tones * gain ** (1 / GAMMA), 1)).astype(np.uint8)
    return cv2.LUT(frame, table)
