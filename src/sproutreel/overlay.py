"""Draws text, a day counter and temperature and humidity gauges onto finished frames."""

from __future__ import annotations

import string
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache
from importlib import resources
from io import BytesIO

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from .errors import SproutreelError
from .manifest import Photo
from .settings import Settings, Widget

MISSING = "–"
_SMOOTH = 4  # gauges are drawn this much larger and scaled down, for smooth edges
_FAINT = 80  # opacity, up to 255, of the part of a gauge above the value


@dataclass(frozen=True)
class _Scale:
    """The ends of a gauge, and where its good zone starts and ends."""

    min: float
    max: float
    low: float
    high: float

    def part(self, value: float) -> float:
        return min(max((value - self.min) / (self.max - self.min), 0.0), 1.0)


class _Fields(string.Formatter):
    """Text templates such as "{temp:.1f} °C". Missing values become a dash."""

    def format_field(self, value: object, spec: str) -> str:
        return MISSING if value is None else super().format_field(value, spec)


def _values(photo: Photo, start: datetime, settings: Settings) -> dict[str, object]:
    local = photo.time.astimezone(settings.zone)
    return {
        "temp": photo.temp,
        "rh": photo.rh,
        "day": (photo.time - start).days + 1,
        "date": local.strftime("%Y-%m-%d"),
        "time": local.strftime("%H:%M"),
        "name": photo.name,
    }


@lru_cache(maxsize=64)
def load_font(size: int) -> ImageFont.FreeTypeFont:
    data = resources.files("sproutreel").joinpath("fonts/DejaVuSans.ttf").read_bytes()
    return ImageFont.truetype(BytesIO(data), size)


class Overlay:
    """Ready-to-draw overlay for one video. Drawing is safe from several threads."""

    def __init__(
        self,
        settings: Settings,
        width: int,
        height: int,
        start: datetime,
        readings: Collection[str] = ("temp", "rh"),
    ):
        """`readings`: which of temp and rh any photo has. Climate elements leave out the rest."""
        self.settings = settings
        self.width, self.height = width, height
        self.start = start
        self.readings = readings
        example = Photo(None, "", start, 20.0, 50.0)
        for widget in settings.overlay:
            if widget.type in ("gauge", "climate") and widget.max <= widget.min:
                raise SproutreelError("Settings: a gauge's 'max' must be larger than its 'min'")
            if widget.zones == "three" and (
                widget.high < widget.low
                or (widget.type == "climate" and widget.rh_high < widget.rh_low)
            ):
                raise SproutreelError("Settings: a gauge's 'high' must not be below its 'low'")
            try:
                for color in _colors(widget):
                    ImageColor.getrgb(color)
                self._text(widget, example)
            except (ValueError, KeyError, IndexError, AttributeError, TypeError) as e:
                raise SproutreelError(
                    f"Settings: cannot draw the overlay element with text {widget.text!r} and "
                    f"colors {', '.join(_colors(widget))}: {e}. "
                    "Text can use {temp}, {rh}, {day}, {date}, {time} and {name}."
                ) from e

    def draw(self, frame: np.ndarray, photo: Photo) -> None:
        """Draw every element onto a BGR frame, in place."""
        for widget, placed in zip(self.settings.overlay, self.tiles(photo), strict=True):
            if placed:
                self._paste(frame, *placed, widget.opacity)

    def tiles(self, photo: Photo) -> list[tuple[Image.Image, int, int] | None]:
        """The picture and top left corner of every element. None if there is nothing to draw."""
        result: list[tuple[Image.Image, int, int] | None] = []
        for widget in self.settings.overlay:
            if widget.type == "gauge":
                tile = self._gauge(widget, photo)
            elif widget.type == "climate":
                tile = self._climate(widget, photo)
            else:
                tile = self._text_tile(widget, self._text(widget, photo), widget.size)
            if tile and widget.backdrop:
                tile = self._on_backdrop(widget, tile)
            result.append(tile and (tile, *self._corner(tile, widget)))
        return result

    def _text(self, widget: Widget, photo: Photo) -> str:
        template = widget.text
        if not template:
            template = {"day": "Day {day}", "gauge": f"{{{widget.value}:.0f}}"}.get(widget.type, "")
        return _Fields().vformat(template, (), _values(photo, self.start, self.settings))

    def _text_tile(self, widget: Widget, text: str, size: float) -> Image.Image | None:
        if not text.strip():
            return None
        font = load_font(max(6, round(size * self.height)))
        box = ImageDraw.Draw(Image.new("L", (1, 1))).multiline_textbbox((0, 0), text, font=font)
        # Full line height, so text does not move up and down as its letters change.
        ascent, descent = font.getmetrics()
        height = max(int(np.ceil(box[3])), ascent + descent)
        tile = Image.new("RGBA", (int(np.ceil(box[2])) + 1, height), _clear(widget.color))
        ImageDraw.Draw(tile).multiline_text((0, 0), text, font=font, fill=widget.color)
        return tile

    def _gauge(self, widget: Widget, photo: Photo) -> Image.Image:
        number = self._text_tile(widget, self._text(widget, photo), widget.size)
        # Room for the widest number, so nothing moves when it gets longer or shorter.
        ends = [replace(photo, **{widget.value: end}) for end in (widget.min, widget.max)]
        room = self._widest(widget, [self._text(widget, p) for p in ends])
        scale = _Scale(widget.min, widget.max, widget.low, widget.high)
        meter = (getattr(photo, widget.value), scale, number)
        return self._meters(widget, [meter], room)

    def _climate(self, widget: Widget, photo: Photo) -> Image.Image | None:
        """Temperature and humidity together. A reading that no photo has is left out."""
        meters, texts = [], []
        for name, form, scale in (
            ("temp", "{:.1f} °C", _Scale(widget.min, widget.max, widget.low, widget.high)),
            ("rh", "{:.0f} %", _Scale(0, 100, widget.rh_low, widget.rh_high)),
        ):
            if name not in self.readings:
                continue
            value = getattr(photo, name)
            text = _Fields().format(form, value)
            meters.append((value, scale, self._text_tile(widget, text, widget.size)))
            texts += [form.format(scale.min), form.format(scale.max)]
        return self._meters(widget, meters, self._widest(widget, texts)) if meters else None

    def _widest(self, widget: Widget, texts: Iterable[str]) -> int:
        tiles = [self._text_tile(widget, text, widget.size) for text in texts]
        return max((tile.width for tile in tiles if tile), default=0)

    def _meters(
        self,
        widget: Widget,
        meters: list[tuple[float | None, _Scale, Image.Image | None]],
        room: int,
    ) -> Image.Image:
        """Bars below each other, or rings inside each other, with their numbers and heading."""
        numbers = [number for _, _, number in meters if number]
        if widget.style == "circular":
            side = max(8, round(widget.width * self.width))
            body = Image.new("RGBA", (side, side), _clear(widget.color))
            thick = max(2, side // 12)
            for i, (value, scale, _) in enumerate(meters):
                inset = round(1.6 * thick * i)
                ring = self._shape(widget, value, scale, side - 2 * inset, None, thick)
                body.alpha_composite(ring, (inset, inset))
            top = (side - sum(n.height for n in numbers)) // 2
            for number in numbers:
                _put(body, number, (side - number.width) // 2, top)
                top += number.height
        else:
            w = max(8, round(widget.width * self.width))
            h = max(4, round(widget.height * self.height))
            gap = round(widget.size * self.height / 2)
            line = max([h, *(n.height for n in numbers)])
            apart = gap // 2
            size = (w + (gap + room if numbers else 0), len(meters) * (line + apart) - apart)
            size = (max([size[0], *(w + gap + n.width for n in numbers)]), size[1])
            body = Image.new("RGBA", size, _clear(widget.color))
            for i, (value, scale, number) in enumerate(meters):
                top = i * (line + apart)
                _put(body, self._shape(widget, value, scale, w, h), 0, top + (line - h) // 2)
                if number:
                    _put(body, number, w + gap, top + (line - number.height) // 2)
        heading = self._text_tile(widget, widget.label, widget.size)
        if not heading:
            return body
        size = (max(body.width, heading.width), body.height + heading.height)
        tile = Image.new("RGBA", size, _clear(widget.color))
        for part, top in ((heading, 0), (body, heading.height)):
            left = (tile.width - part.width) // 2 if widget.style == "circular" else 0
            _put(tile, part, left, top)
        return tile

    def _shape(
        self,
        widget: Widget,
        value: float | None,
        scale: _Scale,
        w: int,
        h: int | None = None,
        thick: int = 0,
    ) -> Image.Image:
        """A faint full bar, with the part up to the value drawn solid. Without `h`: a ring."""
        big = (w * _SMOOTH, (h or w) * _SMOOTH)
        part = None if value is None else scale.part(value)
        plain = widget.bar_color or widget.color
        bands = [(0.0, 1.0, plain)]
        if widget.zones != "off":
            low = scale.part(scale.low) if widget.zones == "three" else 0.0
            high = max(low, scale.part(scale.high))
            bands = [
                (0.0, low, widget.low_color),
                (low, high, widget.good_color),
                (high, 1.0, widget.high_color),
            ]
            if value is not None:
                too_low = widget.zones == "three" and value < scale.low
                plain = widget.high_color if value > scale.high else widget.good_color
                plain = widget.low_color if too_low else plain

        def draw(image: Image.Image, start: float, end: float, fill: object) -> None:
            pen = ImageDraw.Draw(image)
            if h is None:
                box = (0, 0, big[0] - 1, big[1] - 1)
                angles = (135 + 270 * start, 135 + 270 * end)
                pen.arc(box, *angles, fill=fill, width=thick * _SMOOTH)
            else:
                pen.rectangle((round(big[0] * start), 0, round(big[0] * end), big[1]), fill=fill)

        color = Image.new("RGB", big, ImageColor.getrgb(plain)[:3])
        for start, end, name in bands:
            if end > start:
                draw(color, start, end, ImageColor.getrgb(name)[:3])
        alpha = Image.new("L", big, 0)
        if h is None:
            draw(alpha, 0, 1, _FAINT)
        else:
            ImageDraw.Draw(alpha).rounded_rectangle(
                (0, 0, big[0] - 1, big[1] - 1), big[1] // 2, fill=_FAINT
            )
        if part:
            solid = Image.new("L", big, 0)
            if h is None:
                draw(solid, 0, part, 255)
            else:
                end = max(big[1], round(big[0] * part)) - 1
                ImageDraw.Draw(solid).rounded_rectangle(
                    (0, 0, end, big[1] - 1), big[1] // 2, fill=255
                )
            color.paste(ImageColor.getrgb(plain)[:3], mask=solid)
            alpha.paste(255, mask=solid)
        size = (w, h or w)
        tile = color.resize(size, Image.Resampling.BOX).convert("RGBA")
        tile.putalpha(alpha.resize(size, Image.Resampling.BOX))
        return tile

    def _on_backdrop(self, widget: Widget, tile: Image.Image) -> Image.Image:
        pad = max(2, round(0.5 * widget.size * self.height))
        size = (tile.width + 2 * pad, tile.height + 2 * pad)
        alpha = Image.new("L", (size[0] * _SMOOTH, size[1] * _SMOOTH), 0)
        ImageDraw.Draw(alpha).rounded_rectangle(
            (0, 0, alpha.width - 1, alpha.height - 1),
            pad * _SMOOTH * 0.7,
            fill=round(255 * widget.backdrop),
        )
        result = Image.new("RGBA", size, _clear(widget.backdrop_color))
        result.putalpha(alpha.resize(size, Image.Resampling.BOX))
        result.alpha_composite(tile, (pad, pad))
        return result

    def _corner(self, tile: Image.Image, widget: Widget) -> tuple[int, int]:
        x, y = round(widget.x * self.width), round(widget.y * self.height)
        if widget.anchor == "center":
            x, y = x - tile.width // 2, y - tile.height // 2
        else:
            x -= tile.width if widget.anchor.endswith("right") else 0
            y -= tile.height if widget.anchor.startswith("bottom") else 0
        return x, y

    def _paste(self, frame: np.ndarray, tile: Image.Image, x: int, y: int, opacity: float) -> None:
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + tile.width, self.width), min(y + tile.height, self.height)
        if x0 >= x1 or y0 >= y1:
            return
        pixels = np.asarray(tile)[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32)
        alpha = pixels[:, :, 3:] / 255 * opacity
        area = frame[y0:y1, x0:x1]
        area[:] = np.rint(area * (1 - alpha) + pixels[:, :, 2::-1] * alpha).astype(np.uint8)


def _colors(widget: Widget) -> list[str]:
    return [
        color
        for color in (
            widget.color,
            widget.bar_color,
            widget.backdrop_color,
            widget.low_color,
            widget.good_color,
            widget.high_color,
        )
        if color
    ]


def _clear(color: str) -> tuple[int, int, int, int]:
    """Fully transparent, but in the given colour, so smooth edges have no dark rim."""
    return (*ImageColor.getrgb(color)[:3], 0)


def _put(onto: Image.Image, tile: Image.Image, x: int, y: int) -> None:
    """Draw a tile. What is outside is cut off."""
    source = (max(0, -x), max(0, -y))
    if source[0] < tile.width and source[1] < tile.height:
        onto.alpha_composite(tile, (max(0, x), max(0, y)), source)


def readings(photos: Iterable[Photo]) -> set[str]:
    """Which of temperature and humidity at least one photo has."""
    found = set()
    for photo in photos:
        found |= {name for name in ("temp", "rh") if getattr(photo, name) is not None}
        if len(found) == 2:
            break
    return found
