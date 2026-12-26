"""Settings: every value has a default, and a TOML file can change any of them."""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, get_type_hints
from zoneinfo import ZoneInfo

from .errors import SproutreelError


def _range(low: float, high: float) -> dict[str, Any]:
    return {"range": (low, high)}


def _choice(*values: str) -> dict[str, Any]:
    return {"choice": values}


USUAL_PACE = 30  # photos per second at speed 1


@dataclass(frozen=True)
class Video:
    # How fast the photos go by. At 1, 30 of them take a second.
    speed: float = field(default=1.0, metadata=_range(0.001, 1000))
    # Seconds the whole video takes, whatever `speed` says. 0: `speed` decides.
    length: float = field(default=0.0, metadata=_range(0, 86400))
    # At most this many frames per second. With fewer photos per second, each is one frame.
    fps: float = field(default=30.0, metadata=_range(0.1, 240))
    # What to do when more photos than frames go by.
    extra_photos: str = field(default="blend", metadata=_choice("blend", "skip"))
    max_side: int = field(default=3840, metadata=_range(16, 16384))
    crf: int = field(default=18, metadata=_range(0, 51))
    preset: str = field(
        default="medium",
        metadata=_choice(
            "ultrafast", "superfast", "veryfast", "faster", "fast",
            "medium", "slow", "slower", "veryslow",
        ),
    )  # fmt: skip


@dataclass(frozen=True)
class Stabilize:
    enabled: bool = True
    # The crop keeps at least this share of the photo's width. Photos that would need a
    # tighter crop have their edges filled instead.
    min_keep: float = field(default=0.85, metadata=_range(0.3, 1))


@dataclass(frozen=True)
class Brightness:
    enabled: bool = True
    # Number of neighbouring photos that decide what the brightness should be.
    window: int = field(default=15, metadata=_range(3, 999))
    # Leave out single photos that are almost black, such as when the light failed.
    skip_dark: bool = True


@dataclass(frozen=True)
class Noise:
    enabled: bool = True
    # Each frame is averaged with its neighbours, up to this many photos together.
    photos: int = field(default=5, metadata=_range(3, 15))


@dataclass(frozen=True)
class Shadows:
    enabled: bool = True
    strength: float = field(default=1.0, metadata=_range(0, 1))
    # How much brighter than the bare cloth (in tones of 0-255) something must be to stay.
    contrast: int = field(default=10, metadata=_range(1, 100))
    # Wide, soft light spots on the cloth are darkened up to this much above the bare cloth.
    reflections: int = field(default=25, metadata=_range(0, 100))


ZONES = ("off", "two", "two-low", "three")


@dataclass(frozen=True)
class Widget:
    """One overlay element. Positions and sizes are fractions of the video's width or height."""

    type: str = field(default="text", metadata=_choice("text", "day", "gauge", "climate"))
    x: float = field(default=0.03, metadata=_range(0, 1))
    y: float = field(default=0.03, metadata=_range(0, 1))
    anchor: str = field(
        default="top-left",
        metadata=_choice("top-left", "top-right", "bottom-left", "bottom-right", "center"),
    )
    size: float = field(default=0.035, metadata=_range(0.005, 0.5))  # text height
    color: str = "#FFFFFF"  # of the text
    opacity: float = field(default=1.0, metadata=_range(0, 1))
    # A box behind the element, for busy or bright pictures. 0: none, 1: solid.
    backdrop: float = field(default=0.0, metadata=_range(0, 1))
    backdrop_color: str = "#000000"
    text: str = ""  # text: the template; day: defaults to "Day {day}"; gauge: the value
    # Gauges and the combined "climate" element, which shows temperature and humidity
    value: str = field(default="temp", metadata=_choice("temp", "rh"))  # gauge only
    style: str = field(default="linear", metadata=_choice("linear", "circular"))
    min: float = 0.0  # climate: of the temperature; humidity always goes from 0 to 100
    max: float = 100.0
    width: float = field(default=0.2, metadata=_range(0.01, 1))
    height: float = field(default=0.02, metadata=_range(0.005, 1))
    label: str = ""
    # Sizes and colors of the other parts. 0 or empty: they follow `size` and `color`.
    label_size: float = field(default=0.0, metadata=_range(0, 0.5))
    label_color: str = ""
    tick_size: float = field(default=0.0, metadata=_range(0, 0.5))
    tick_color: str = ""
    needle_color: str = ""
    bar_color: str = ""  # empty: the same as the text
    # fill: the bar is solid up to the value. needle: the bar stays, and a needle points at it.
    pointer: str = field(default="fill", metadata=_choice("fill", "needle"))
    numbers: bool = True  # the value as a number
    ticks: bool = False  # a scale with numbers along the bar
    # Color zones, also of {temp} in a text. two: good, and too high above `high`.
    # two-low: too low below `low`, and good. three: all of them.
    zones: str = field(default="off", metadata=_choice(*ZONES))
    low: float = 18.0
    high: float = 28.0
    low_color: str = "#4AA3FF"
    good_color: str = "#5CC46B"
    high_color: str = "#F0564A"
    # The same for the humidity in climate elements, and for {rh} in a text
    rh_bar_color: str = ""
    rh_zones: str = field(default="off", metadata=_choice(*ZONES))
    rh_low: float = 40.0
    rh_high: float = 70.0
    rh_low_color: str = "#F0564A"
    rh_good_color: str = "#5CC46B"
    rh_high_color: str = "#4AA3FF"


GAP_USES = ("stitch", "closeup", "fade", "dissolve", "split")


@dataclass(frozen=True)
class Gaps:
    # Rebuild missing pictures where at most this many photos in a row are missing. 0: never.
    fill_up_to: int = field(default=0, metadata=_range(0, 30))
    # What to do where at least `long_from` photos are missing, unless [[gap]] says otherwise.
    long: str = field(default="stitch", metadata=_choice(*GAP_USES))
    long_from: int = field(default=10, metadata=_range(1, 100000))
    show_time: bool = True  # say how much time is missing, in a close-up or fade


@dataclass(frozen=True)
class GapChoice:
    """What to do with one gap."""

    after: str = ""  # file name of the last photo before the gap
    use: str = field(default="stitch", metadata=_choice(*GAP_USES, "fill"))
    # Close-ups only: the middle, as a share of the width and height, and the enlargement
    x: float = field(default=0.5, metadata=_range(0, 1))
    y: float = field(default=0.5, metadata=_range(0, 1))
    zoom: float = field(default=2.0, metadata=_range(1, 5))


@dataclass(frozen=True)
class Settings:
    # Used for the overlay's date and time, and for photo times that carry no time zone.
    # Empty means this computer's time zone.
    timezone: str = ""
    video: Video = field(default_factory=Video)
    stabilize: Stabilize = field(default_factory=Stabilize)
    brightness: Brightness = field(default_factory=Brightness)
    noise: Noise = field(default_factory=Noise)
    shadows: Shadows = field(default_factory=Shadows)
    gaps: Gaps = field(default_factory=Gaps)
    gap: tuple[GapChoice, ...] = ()
    overlay: tuple[Widget, ...] = ()

    @property
    def zone(self) -> ZoneInfo | None:
        return ZoneInfo(self.timezone) if self.timezone else None


_LISTS = {"gap": GapChoice, "overlay": Widget}  # settings that can be given several times


def _build(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise SproutreelError(f"Settings: [{where}] must be a table")
    known = {f.name: f for f in fields(cls)}
    hints = get_type_hints(cls)
    values = {}
    for key, value in data.items():
        name = f"{where}.{key}" if where else key
        if key not in known:
            raise SproutreelError(
                f"Settings: unknown setting '{name}'. Known here: {', '.join(known)}"
            )
        if cls is Settings and key in _LISTS:
            if not isinstance(value, list):
                raise SproutreelError(f"Settings: write [[{key}]] with two brackets on each side")
            values[key] = tuple(
                _build(_LISTS[key], v, f"{key} #{i}") for i, v in enumerate(value, 1)
            )
        elif is_dataclass(hints[key]):
            values[key] = _build(hints[key], value, name)
        else:
            values[key] = _check(value, hints[key], known[key].metadata, name)
    return cls(**values)


def _check(value: Any, kind: type, rules: Any, name: str) -> Any:
    if kind is float and type(value) is int:
        value = float(value)
    if type(value) is not kind:
        words = {bool: "true or false", int: "a whole number", float: "a number", str: "text"}
        raise SproutreelError(f"Settings: '{name}' must be {words[kind]}, not {value!r}")
    if "range" in rules:
        low, high = rules["range"]
        if not low <= value <= high:
            raise SproutreelError(f"Settings: '{name}' must be from {low} to {high}, not {value}")
    if "choice" in rules and value not in rules["choice"]:
        raise SproutreelError(
            f"Settings: '{name}' must be one of {', '.join(rules['choice'])}, not {value!r}"
        )
    return value


def parse_settings(text: str) -> Settings:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise SproutreelError(f"Settings: not valid TOML: {e}") from e
    return settings_from(data)


def settings_from(data: dict[str, Any]) -> Settings:
    """Settings from plain values, as they are in a settings file."""
    settings = _build(Settings, data, "")
    given = data.get("video", {})
    if "fps" in given and "speed" not in given and "length" not in given:
        # Before there was a speed, every photo was one frame, so fps decided the speed.
        video = settings.video
        settings = replace(settings, video=replace(video, speed=video.fps / USUAL_PACE))
    try:
        _ = settings.zone
    except Exception as e:
        raise SproutreelError(f"Settings: unknown timezone '{settings.timezone}'") from e
    return settings


def load_settings(path: Path) -> Settings:
    try:
        return parse_settings(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise SproutreelError(f"Cannot read the settings file {path}: {e}") from e


def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):  # JSON's escapes are valid in TOML, which also wants DEL escaped
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    return repr(value)


def settings_text(settings: Settings) -> str:
    """The settings as a TOML file. Gaps and overlay elements list only what differs."""
    lines = ["# Sproutreel settings. `sproutreel settings` explains every line."]
    data = asdict(settings)
    lists = {name: data.pop(name) for name in _LISTS}
    lines += [f"{key} = {_toml(v)}" for key, v in data.items() if not isinstance(v, dict)]
    for name, table in data.items():
        if isinstance(table, dict):
            lines += ["", f"[{name}]", *(f"{key} = {_toml(v)}" for key, v in table.items())]
    for name, items in lists.items():
        plain = asdict(_LISTS[name]())
        for item in items:
            lines += ["", f"[[{name}]]"]
            lines += [
                f"{key} = {_toml(v)}"
                for key, v in item.items()
                if key in ("type", "after", "use") or v != plain[key]
            ]
    return "\n".join(lines) + "\n"
