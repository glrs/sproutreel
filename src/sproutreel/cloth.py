"""Finds the dark cloth behind the plant, and fades it to black.

Darkening every dark tone would also remove dark pots, soil and thin stems. Instead, the
photos of the whole timelapse show where the cloth is and how it looks without the plant. Only
that area is darkened, and only where a photo still looks like the bare cloth.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np

COLOR_LIMIT = 0.2  # colour difference up to which a dark area counts as cloth
WIDE = 0.06  # light spots wider than this share of the frame are reflections, not plants
NEARLY_BLACK = 8  # too dark to judge the colour of a single photo


@dataclass
class Cloth:
    """The bare cloth, on the reference copy."""

    tone: np.ndarray  # grey picture of the scene without moving parts
    area: np.ndarray  # 255 where that picture shows cloth
    color: tuple[float, float]

    def to_json(self) -> dict:
        def png(image: np.ndarray) -> str:
            return base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()

        return {"tone": png(self.tone), "area": png(self.area), "color": self.color}

    @staticmethod
    def from_json(data: dict) -> Cloth:
        def image(text: str) -> np.ndarray:
            raw = np.frombuffer(base64.b64decode(text), np.uint8)
            return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)

        return Cloth(image(data["tone"]), image(data["area"]), tuple(data["color"]))


def _color_difference(bgr: np.ndarray, color: tuple[float, float] | None = None) -> np.ndarray:
    """Colour regardless of brightness, or its distance from a given colour."""
    blue, green, red = cv2.split(bgr.astype(np.float32))
    bright = (blue + green + red) / 3 + 6
    a, b = (red - green) / bright, (blue - (red + green) / 2) / bright
    return np.dstack([a, b]) if color is None else cv2.magnitude(a - color[0], b - color[1])


def find_cloth(aligned: np.ndarray) -> Cloth | None:
    """Look for dark cloth in a stack of aligned colour copies taken over the whole time."""
    soft = np.stack([cv2.GaussianBlur(a, (0, 0), 1.5) for a in aligned])
    # A plant is brighter than the cloth, so a low value over time looks past a moving plant.
    bare = np.quantile(soft, 0.15, axis=0).astype(np.uint8)
    tone = cv2.cvtColor(bare, cv2.COLOR_BGR2GRAY)
    margin = max(2, max(tone.shape) // 50)
    border = np.ones(tone.shape, bool)
    border[margin:-margin, margin:-margin] = False
    if np.median(tone[border]) > 70:
        return None
    color = tuple(float(c) for c in np.median(_color_difference(bare)[border], axis=0))

    split, _ = cv2.threshold(tone, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    limit = min(1.8 * float(np.quantile(tone[border], 0.9)) + 5, max(split, 12))
    similar = _color_difference(bare, color) < COLOR_LIMIT
    found = (tone <= limit) & similar
    found = cv2.morphologyEx(found.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    # The cloth reaches the edge of the photo. Dark soil inside a pot does not.
    _, parts = cv2.connectedComponents(found)
    cloth = np.isin(parts, np.setdiff1d(parts[border], [0]))
    # Of the rest, small specks are dust or folds, and dark parts at the edge of the photo are
    # cloth too dark to judge its colour. Everything else is the subject.
    count, parts, stats, _ = cv2.connectedComponentsWithStats((~cloth).astype(np.uint8))
    brightest = np.zeros(count, np.uint8)
    np.maximum.at(brightest, parts.ravel(), tone.ravel())
    specks = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 0.002 * tone.size)
    unlit = np.intersect1d(np.flatnonzero(brightest <= limit), parts[border])
    cloth |= np.isin(parts, np.setdiff1d(np.union1d(specks, unlit), [0]))
    if cloth.mean() < 0.1:
        return None
    return Cloth(tone, cloth.astype(np.uint8) * 255, color)


class Darkener:
    """Fades the cloth to black in the finished frames of one camera position."""

    def __init__(
        self,
        cloth: Cloth,
        view: np.ndarray,
        size: tuple[int, int],
        strength: float,
        contrast: int,
        reflections: int = 0,
    ):
        self.color, self.strength, self.contrast = cloth.color, strength, contrast
        self.reflections = reflections
        w, h = size
        # Decisions are made at half size on a soft copy. Single noisy pixels then do not
        # flicker between black and grey, and it costs little.
        self.half = ((w + 1) // 2, (h + 1) // 2)
        fx, fy = w / self.half[0], h / self.half[1]
        view = view @ np.array([[fx, 0, (fx - 1) / 2], [0, fy, (fy - 1) / 2], [0, 0, 1]])

        def fit(image: np.ndarray) -> np.ndarray:
            return cv2.warpAffine(
                image,
                view[:2],
                self.half,
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )

        self.tone = fit(cloth.tone).astype(np.float32)
        self.subject = 1 - fit(cv2.GaussianBlur(cloth.area, (0, 0), 2)).astype(np.float32) / 255

    def apply(self, frame: np.ndarray, light: float) -> np.ndarray:
        """`light`: how bright tones are in this frame compared with the reference."""
        soft = cv2.resize(frame, self.half, interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(soft, (0, 0), 1.5)
        tone = cv2.cvtColor(soft, cv2.COLOR_BGR2GRAY).astype(np.float32)
        above = tone - self.tone * light
        if self.reflections:
            above -= self._reflection(above)
        brighter = _ramp(above, 0.5 * self.contrast, 1.5 * self.contrast)
        colored = _ramp(_color_difference(soft, self.color), 0.35, 0.7)
        colored *= _ramp(tone, NEARLY_BLACK, 2.5 * NEARLY_BLACK)
        keep = cv2.max(cv2.max(brighter, colored), self.subject)
        keep = 255 * (1 - self.strength * (1 - keep))
        h, w = frame.shape[:2]
        mask = cv2.resize(np.rint(keep).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.multiply(frame, cv2.merge([mask] * 3), scale=1 / 255)

    def _reflection(self, above: np.ndarray) -> np.ndarray:
        """The part of the extra brightness that is wide and soft.

        Taking the lowest and then the highest value nearby removes everything narrower than
        the neighbourhood, such as stems and leaves, and keeps wide light spots.
        """
        w, h = self.half
        small = cv2.resize(above, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        across = max(3, int(max(small.shape) * WIDE)) | 1
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (across, across))
        wide = cv2.morphologyEx(small, cv2.MORPH_OPEN, shape)
        wide = cv2.GaussianBlur(np.clip(wide, 0, self.reflections), (0, 0), across / 6)
        return cv2.resize(wide, (w, h), interpolation=cv2.INTER_LINEAR)


def _ramp(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """0 up to `low`, 1 from `high`, smooth in between."""
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)
