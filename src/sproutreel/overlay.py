"""Draws text, a day counter and temperature and humidity gauges onto finished frames."""

from __future__ import annotations

import math
import re
import string
from collections.abc import Collection, Iterable
from dataclasses import dataclass, fields, replace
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
TICK_SIZE = 0.7  # of the text height, unless the ticks have their own
# A reading in a text, with its unit
_READING = re.compile(r"(?<!\{)\{(temp|rh)\b[^{}]*\}(?:[ \u00a0]?(?:°[ \u00a0]?[CF]?|%))?")
_FAINT = 80  # opacity, up to 255, of the part of a gauge above the value


@dataclass(frozen=True)
class _Scale:
    """The ends of a gauge, and its color zones."""

    min: float
    max: float
    zones: str
    low: float
    high: float
    colors: tuple[str, str, str]  # too low, good, too high
    plain: str  # without zones

    def part(self, value: float) -> float:
        return min(max((value - self.min) / (self.max - self.min), 0.0), 1.0)

    def bands(self) -> list[tuple[float, float, str]]:
        """Start, end and color of every zone, as parts of the gauge."""
        if self.zones == "off":
            return [(0.0, 1.0, self.plain)]
        low = self.part(self.low) if self.zones in ("two-low", "three") else 0.0
        high = max(low, self.part(self.high)) if self.zones in ("two", "three") else 1.0
        ends = ((0.0, low), (low, high), (high, 1.0))
        return [(a, b, color) for (a, b), color in zip(ends, self.colors, strict=True) if b > a]

    def color(self, value: float) -> str:
        if self.zones == "off":
            return self.plain
        if self.zones in ("two-low", "three") and value < self.low:
            return self.colors[0]
        return self.colors[2 if self.zones in ("two", "three") and value > self.high else 1]

    def ticks(self, parts: int = 5) -> list[float]:
        """Round numbers that divide the gauge into about this many parts."""
        rough = (self.max - self.min) / parts
        power = 10.0 ** math.floor(math.log10(rough))
        step = next(power * m for m in (1, 2, 2.5, 5, 10) if power * m >= rough * 0.999)
        first = math.ceil(self.min / step - 1e-6)
        last = math.floor(self.max / step + 1e-6)
        return [round(i * step, 9) + 0.0 for i in range(first, last + 1)]


@dataclass(frozen=True)
class _Meter:
    value: float | None
    scale: _Scale
    number: Image.Image | None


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
            zones = [(widget.zones, widget.low, widget.high)]
            if widget.type != "gauge":
                zones.append((widget.rh_zones, widget.rh_low, widget.rh_high))
            if any(zone == "three" and high < low for zone, low, high in zones):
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
                text, spans = self._text(widget, photo), self._colored(widget, photo)
                tile = self._text_tile(text, widget.size, widget.color, spans)
            if tile and widget.backdrop:
                tile = self._on_backdrop(widget, tile)
            result.append(tile and (tile, *self._corner(tile, widget)))
        return result

    def _text(self, widget: Widget, photo: Photo) -> str:
        template = widget.text
        if not template:
            template = {"day": "Day {day}", "gauge": f"{{{widget.value}:.0f}}"}.get(widget.type, "")
        return self._fill(template, photo)

    def _fill(self, template: str, photo: Photo) -> str:
        return _Fields().vformat(template, (), _values(photo, self.start, self.settings))

    def _colored(self, widget: Widget, photo: Photo) -> list[tuple[int, int, str]]:
        """Where the readings are in the text of an element, and the colors of their zones."""
        spans = []
        for found in _READING.finditer(widget.text):
            scale = _own_scale(widget) if found[1] == "temp" else _humidity_scale(widget)
            value = getattr(photo, found[1])
            if scale.zones == "off" or value is None:
                continue
            start, end = (len(self._fill(widget.text[:i], photo)) for i in found.span())
            spans.append((start, end, scale.color(value)))
        return spans

    def _text_tile(
        self, text: str, size: float, color: str, spans: Iterable[tuple[int, int, str]] = ()
    ) -> Image.Image | None:
        """A text. `spans` are parts of it with another color: start, end and the color."""
        if not text.strip():
            return None
        font = load_font(max(6, round(size * self.height)))
        box = ImageDraw.Draw(Image.new("L", (1, 1))).multiline_textbbox((0, 0), text, font=font)
        # Full line height, so text does not move up and down as its letters change.
        ascent, descent = font.getmetrics()
        height = max(int(np.ceil(box[3])), ascent + descent)
        tile = Image.new("RGBA", (int(np.ceil(box[2])) + 1, height), _clear(color))
        pen = ImageDraw.Draw(tile)
        pen.multiline_text((0, 0), text, font=font, fill=color)
        if not spans:
            return tile
        # Color what is drawn already, so that every letter stays exactly where it is.
        alpha = tile.getchannel("A")
        step = pen.multiline_textbbox((0, 0), "0\n0", font=font)[3] - font.getbbox("0")[3]
        _, top, _, bottom = font.getbbox("0°%C")
        for start, end, other in spans:
            line = text.count("\n", 0, start)
            first = text.rfind("\n", 0, start) + 1
            left, right = (font.getlength(text[first:i]) for i in (start, end))
            y = line * step
            area = tuple(round(edge) for edge in (left, y + top - 1, right, y + bottom + 1))
            pen.rectangle(area, fill=_clear(other))
        tile.putalpha(alpha)
        return tile

    def _gauge(self, widget: Widget, photo: Photo) -> Image.Image:
        number, room = None, 0
        if widget.numbers:
            number = self._text_tile(self._text(widget, photo), widget.size, widget.color)
            # Room for the widest number, so nothing moves when it gets longer or shorter.
            ends = [replace(photo, **{widget.value: end}) for end in (widget.min, widget.max)]
            room = self._widest(widget, [self._text(widget, p) for p in ends])
        value = getattr(photo, widget.value)
        return self._meters(widget, [_Meter(value, _own_scale(widget), number)], room)

    def _climate(self, widget: Widget, photo: Photo) -> Image.Image | None:
        """Temperature and humidity together. A reading that no photo has is left out."""
        meters, texts = [], []
        for name, form, scale in (
            ("temp", "{:.1f} °C", _own_scale(widget)),
            ("rh", "{:.0f} %", _humidity_scale(widget)),
        ):
            if name not in self.readings:
                continue
            value, number = getattr(photo, name), None
            if widget.numbers:
                number = self._text_tile(_Fields().format(form, value), widget.size, widget.color)
                texts += [form.format(scale.min), form.format(scale.max)]
            meters.append(_Meter(value, scale, number))
        return self._meters(widget, meters, self._widest(widget, texts)) if meters else None

    def _widest(self, widget: Widget, texts: Iterable[str]) -> int:
        tiles = [self._text_tile(text, widget.size, widget.color) for text in texts]
        return max((tile.width for tile in tiles if tile), default=0)

    def _meters(self, widget: Widget, meters: list[_Meter], room: int) -> Image.Image:
        """Bars below each other, or rings inside each other, with their numbers and heading."""
        draw = self._dial if widget.style == "circular" else self._bars
        body = draw(widget, meters, room)
        heading = self._text_tile(
            widget.label, widget.label_size or widget.size, widget.label_color or widget.color
        )
        if not heading:
            return body
        size = (max(body.width, heading.width), body.height + heading.height)
        tile = Image.new("RGBA", size, _clear(widget.color))
        for part, top in ((heading, 0), (body, heading.height)):
            left = (tile.width - part.width) // 2 if widget.style == "circular" else 0
            _put(tile, part, left, top)
        return tile

    def _tick_tiles(
        self, widget: Widget, scale: _Scale, parts: int = 5
    ) -> list[tuple[float, Image.Image]]:
        """Where each tick is along the gauge, and its label."""
        size = widget.tick_size or TICK_SIZE * widget.size
        color = widget.tick_color or widget.color
        return [(scale.part(t), self._text_tile(f"{t:g}", size, color)) for t in scale.ticks(parts)]

    def _dial(self, widget: Widget, meters: list[_Meter], room: int) -> Image.Image:
        side = max(8, round(widget.width * self.width))
        thick = max(2, side // 12)
        needle = widget.pointer == "needle"
        # The first ring has its labels outside. A second one has them inside, where few fit.
        ticks = [
            self._tick_tiles(widget, m.scale, 2 if i else 5) if widget.ticks else []
            for i, m in enumerate(meters)
        ]
        mark = max(1, thick // 3)
        margin = max((max(t.size) for _, t in ticks[0]), default=0)
        margin += 2 * mark if margin else 0
        middle = margin + side / 2

        numbers = [m.number for m in meters if m.number]
        below = needle or (len(meters) > 1 and widget.ticks)
        if below:  # out of the way of the needle and the inner labels
            top = round(middle + (0.5 if len(meters) > 1 else 0.36) * side / 2)
        else:
            top = round(middle - sum(n.height for n in numbers) / 2)
        width = side + 2 * margin
        height = max(width, top + sum(n.height for n in numbers))
        body = Image.new("RGBA", (max(width, room), height), _clear(widget.color))
        left = (body.width - width) // 2
        middle_x = left + middle

        def spot(part: float, radius: float) -> tuple[float, float]:
            angle = math.radians(135 + 270 * part)
            return middle_x + radius * math.cos(angle), middle + radius * math.sin(angle)

        lines: list[tuple[tuple[float, float], tuple[float, float], float]] = []
        needles = []
        for i, meter in enumerate(meters):
            inset = round(1.6 * thick * i)
            ring = self._shape(widget, meter, side - 2 * inset, None, thick)
            _put(body, ring, left + margin + inset, margin + inset)
            outer = side / 2 - inset
            edge, way = (outer, 1) if i == 0 else (outer - thick, -1)
            for part, label in ticks[i]:
                lines.append((spot(part, edge), spot(part, edge + way * mark), mark / 2))
                away = edge + way * (2 * mark + max(label.size) / 2)
                x, y = spot(part, away)
                _put(body, label, round(x - label.width / 2), round(y - label.height / 2))
            if needle and meter.value is not None:
                needles.append((meter.scale.part(meter.value), outer - 0.6 * thick))
        self._lines(body, lines, widget.tick_color or widget.color)
        for part, length in needles[::-1]:  # the longest on top
            self._needle(body, widget, (middle_x, middle), spot(part, length), thick)
        for number in numbers:
            _put(body, number, round(middle_x - number.width / 2), top)
            top += number.height
        return body

    def _bars(self, widget: Widget, meters: list[_Meter], room: int) -> Image.Image:
        w = max(8, round(widget.width * self.width))
        h = max(4, round(widget.height * self.height))
        gap = round(widget.size * self.height / 2)
        ticks = [self._tick_tiles(widget, m.scale) if widget.ticks else [] for m in meters]
        mark = max(2, h // 3)
        # Labels and needles can stick out at both ends of the bar.
        side = max((t.width // 2 for tiles in ticks for _, t in tiles), default=0)
        rise = 0
        if widget.pointer == "needle":
            rise = max(2, round(0.4 * h))
            side = max(side, rise)
        numbers = [m.number for m in meters if m.number]
        line = max([h + 2 * rise, *(n.height for n in numbers)])
        under = max((t.height for tiles in ticks for _, t in tiles), default=0)
        # The labels start below the bar, which may be less high than the number beside it.
        row = max(line, (line + h) // 2 + max(rise, mark if under else 0) + under)
        apart = gap // 2
        room = max([room, *(n.width for n in numbers)]) if numbers else 0
        beside = w + side + max(side, gap)
        size = (beside + room if numbers else w + 2 * side, len(meters) * (row + apart) - apart)
        body = Image.new("RGBA", size, _clear(widget.color))
        lines = []
        for i, meter in enumerate(meters):
            top = i * (row + apart)
            bar = top + (line - h) // 2
            _put(body, self._shape(widget, meter, w, h), side, bar)
            for part, label in ticks[i]:
                x = side + part * w
                lines.append(((x, bar + h), (x, bar + h + mark), max(1, mark / 3)))
                _put(body, label, round(x - label.width / 2), bar + h + max(rise, mark))
            if widget.pointer == "needle" and meter.value is not None:
                x = side + meter.scale.part(meter.value) * w
                self._marker(body, widget, x, bar - rise, bar + h + rise)
            if meter.number:
                _put(body, meter.number, beside, top + (line - meter.number.height) // 2)
        self._lines(body, lines, widget.tick_color or widget.color)
        return body

    def _lines(self, body: Image.Image, lines: list, color: str) -> None:
        if not lines:
            return
        alpha = Image.new("L", (body.width * _SMOOTH, body.height * _SMOOTH), 0)
        pen = ImageDraw.Draw(alpha)
        for start, end, width in lines:
            points = [(x * _SMOOTH, y * _SMOOTH) for x, y in (start, end)]
            pen.line(points, fill=255, width=max(1, round(width * _SMOOTH)))
        self._stamp(body, alpha, color)

    def _stamp(self, body: Image.Image, alpha: Image.Image, color: str) -> None:
        tile = Image.new("RGBA", body.size, _clear(color))
        tile.putalpha(alpha.resize(body.size, Image.Resampling.BOX))
        body.alpha_composite(tile)

    def _needle(
        self,
        body: Image.Image,
        widget: Widget,
        hub: tuple[float, float],
        tip: tuple[float, float],
        thick: int,
    ) -> None:
        """A needle with a dark rim, so that it can be told from what is behind it."""
        length = math.hypot(tip[0] - hub[0], tip[1] - hub[1])
        ahead = ((tip[0] - hub[0]) / length, (tip[1] - hub[1]) / length)
        rim = max(1.0, thick / 8)
        for extra, color in ((rim, "#000000"), (0.0, widget.needle_color or widget.color)):
            alpha = Image.new("L", (body.width * _SMOOTH, body.height * _SMOOTH), 0)
            pen = ImageDraw.Draw(alpha)
            wide, narrow, knob = 0.26 * thick + extra, 0.08 * thick + extra, 0.5 * thick + extra
            end = (tip[0] + ahead[0] * extra, tip[1] + ahead[1] * extra)
            corners = [
                (hub[0] - ahead[1] * wide, hub[1] + ahead[0] * wide),
                (end[0] - ahead[1] * narrow, end[1] + ahead[0] * narrow),
                (end[0] + ahead[1] * narrow, end[1] - ahead[0] * narrow),
                (hub[0] + ahead[1] * wide, hub[1] - ahead[0] * wide),
            ]
            pen.polygon([(x * _SMOOTH, y * _SMOOTH) for x, y in corners], fill=255)
            box = (hub[0] - knob, hub[1] - knob, hub[0] + knob, hub[1] + knob)
            pen.ellipse([edge * _SMOOTH for edge in box], fill=255)
            self._stamp(body, alpha, color)

    def _marker(
        self, body: Image.Image, widget: Widget, x: float, top: float, bottom: float
    ) -> None:
        """The needle of a bar: an upright line across it."""
        half = max(1.0, (bottom - top) / 14)
        for extra, color in (
            (max(1.0, half / 1.5), "#000000"),
            (0.0, widget.needle_color or widget.color),
        ):
            alpha = Image.new("L", (body.width * _SMOOTH, body.height * _SMOOTH), 0)
            box = (x - half - extra, top, x + half + extra, bottom)
            ImageDraw.Draw(alpha).rounded_rectangle(
                [edge * _SMOOTH for edge in box], half * _SMOOTH, fill=255
            )
            self._stamp(body, alpha, color)

    def _shape(
        self, widget: Widget, meter: _Meter, w: int, h: int | None = None, thick: int = 0
    ) -> Image.Image:
        """A bar, or without `h` a ring, in the colors of its zones.

        With a needle all of it is solid. Without, only the part up to the value is, in the
        color of the zone that the value is in.
        """
        big = (w * _SMOOTH, (h or w) * _SMOOTH)
        value, scale = meter.value, meter.scale
        needle = widget.pointer == "needle"

        def draw(image: Image.Image, start: float, end: float, fill: object) -> None:
            pen = ImageDraw.Draw(image)
            if h is None:
                box = (0, 0, big[0] - 1, big[1] - 1)
                angles = (135 + 270 * start, 135 + 270 * end)
                pen.arc(box, *angles, fill=fill, width=thick * _SMOOTH)
            else:
                pen.rectangle((round(big[0] * start), 0, round(big[0] * end), big[1]), fill=fill)

        color = Image.new("RGB", big, ImageColor.getrgb(scale.colors[1])[:3])
        for start, end, name in scale.bands():
            draw(color, start, end, ImageColor.getrgb(name)[:3])
        alpha = Image.new("L", big, 0)
        strength = 255 if needle else _FAINT
        if h is None:
            draw(alpha, 0, 1, strength)
        else:
            ImageDraw.Draw(alpha).rounded_rectangle(
                (0, 0, big[0] - 1, big[1] - 1), big[1] // 2, fill=strength
            )
        if not needle and value is not None and (part := scale.part(value)):
            solid = Image.new("L", big, 0)
            if h is None:
                draw(solid, 0, part, 255)
            else:
                end = max(big[1], round(big[0] * part)) - 1
                ImageDraw.Draw(solid).rounded_rectangle(
                    (0, 0, end, big[1] - 1), big[1] // 2, fill=255
                )
            color.paste(ImageColor.getrgb(scale.color(value))[:3], mask=solid)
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


def _own_scale(widget: Widget) -> _Scale:
    return _Scale(
        widget.min,
        widget.max,
        widget.zones,
        widget.low,
        widget.high,
        (widget.low_color, widget.good_color, widget.high_color),
        widget.bar_color or widget.color,
    )


def _humidity_scale(widget: Widget) -> _Scale:
    return _Scale(
        0,
        100,
        widget.rh_zones,
        widget.rh_low,
        widget.rh_high,
        (widget.rh_low_color, widget.rh_good_color, widget.rh_high_color),
        widget.rh_bar_color or widget.color,
    )


def _colors(widget: Widget) -> list[str]:
    names = [f.name for f in fields(widget) if f.name == "color" or f.name.endswith("_color")]
    return [color for name in names if (color := getattr(widget, name))]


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
