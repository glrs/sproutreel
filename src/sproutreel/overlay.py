"""Draws text, a day counter and temperature or humidity gauges onto finished frames."""

from __future__ import annotations

import string
from collections.abc import Callable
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

    def __init__(self, settings: Settings, width: int, height: int, start: datetime):
        self.settings = settings
        self.width, self.height = width, height
        self.start = start
        example = Photo(None, "", start, 20.0, 50.0)
        for widget in settings.overlay:
            if widget.type == "gauge" and widget.max <= widget.min:
                raise SproutreelError("Settings: a gauge's 'max' must be larger than its 'min'")
            try:
                ImageColor.getrgb(widget.color)
                self._text(widget, example)
            except (ValueError, KeyError, IndexError, AttributeError, TypeError) as e:
                raise SproutreelError(
                    f"Settings: cannot draw the overlay element with text {widget.text!r} and "
                    f"color {widget.color!r}: {e}. Text can use {{temp}}, {{rh}}, {{day}}, "
                    "{date}, {time} and {name}."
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
            else:
                tile = self._text_tile(widget, self._text(widget, photo), widget.size)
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
        tile = Image.new("RGBA", (int(np.ceil(box[2])) + 1, height), _clear(widget))
        ImageDraw.Draw(tile).multiline_text((0, 0), text, font=font, fill=widget.color)
        return tile

    def _gauge(self, widget: Widget, photo: Photo) -> Image.Image:
        value = getattr(photo, widget.value)
        part = None
        if value is not None:
            part = min(max((value - widget.min) / (widget.max - widget.min), 0), 1)
        parts = [self._text_tile(widget, widget.label, widget.size)]
        number = self._text_tile(widget, self._text(widget, photo), widget.size)
        if widget.style == "circular":
            side = max(8, round(widget.width * self.width))
            dial = self._shape(widget, side, side, lambda d, w, h, on: _arc(d, w, on), part)
            if number:
                dial.alpha_composite(
                    number.crop((0, 0, min(number.width, side), min(number.height, side))),
                    (max(0, (side - number.width) // 2), max(0, (side - number.height) // 2)),
                )
            parts.append(dial)
        else:
            size = (
                max(8, round(widget.width * self.width)),
                max(4, round(widget.height * self.height)),
            )
            bar = self._shape(widget, *size, _bar, part)
            gap = round(widget.size * self.height / 2)
            row = Image.new(
                "RGBA",
                (bar.width + (gap + number.width if number else 0),
                 max(bar.height, number.height if number else 0)),
                _clear(widget),
            )  # fmt: skip
            row.paste(bar, (0, (row.height - bar.height) // 2))
            if number:
                row.paste(number, (bar.width + gap, (row.height - number.height) // 2))
            parts.append(row)
        parts = [p for p in parts if p]
        tile = Image.new(
            "RGBA", (max(p.width for p in parts), sum(p.height for p in parts)), _clear(widget)
        )
        top = 0
        for p in parts:
            left = (tile.width - p.width) // 2 if widget.style == "circular" else 0
            tile.paste(p, (left, top))
            top += p.height
        return tile

    def _shape(
        self, widget: Widget, w: int, h: int, shape: Callable, part: float | None
    ) -> Image.Image:
        """A faint full shape with the part up to the value drawn solid."""
        alpha = Image.new("L", (w * _SMOOTH, h * _SMOOTH), 0)
        draw = ImageDraw.Draw(alpha)
        for amount, strength in ((1.0, 70), (part, 255)):
            if amount:
                shape(draw, w * _SMOOTH, h * _SMOOTH, (amount, strength))
        tile = Image.new("RGBA", (w, h), _clear(widget))
        tile.putalpha(alpha.resize((w, h), Image.Resampling.BOX))
        return tile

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


def _clear(widget: Widget) -> tuple[int, int, int, int]:
    """Fully transparent, but in the widget's colour, so smooth edges have no dark rim."""
    return (*ImageColor.getrgb(widget.color)[:3], 0)


def _bar(draw: ImageDraw.ImageDraw, w: int, h: int, on: tuple[float, int]) -> None:
    amount, strength = on
    draw.rounded_rectangle((0, 0, max(h, round(w * amount)) - 1, h - 1), h // 2, fill=strength)


def _arc(draw: ImageDraw.ImageDraw, side: int, on: tuple[float, int]) -> None:
    amount, strength = on
    draw.arc((0, 0, side - 1, side - 1), 135, 135 + 270 * amount, fill=strength, width=side // 12)
