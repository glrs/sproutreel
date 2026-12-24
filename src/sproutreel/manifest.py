"""The list of photos, in the order they were taken, with temperature and humidity.

A manifest is a JSON Lines file next to the photos, one object per photo:
{"file": "a.jpg", "ts": "2025-09-20T23:53:59.817Z", "kind": "timelapse", "temp": 27.2, "rh": 63}
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import Any

from PIL import Image

from .errors import SproutreelError

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_NAME_TIME = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[T_ ](\d{2})[-:](\d{2})[-:](\d{2})(?:[-.](\d{1,6}))?(Z?)"
)
_EXIF_IFD = 0x8769


@dataclass(frozen=True)
class Photo:
    path: Path
    name: str
    time: datetime
    temp: float | None = None
    rh: float | None = None


@dataclass
class PhotoList:
    photos: list[Photo]
    manifests: list[Path] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # in the manifest, not in the folder
    duplicates: list[str] = field(default_factory=list)  # listed more than once
    extras: list[str] = field(default_factory=list)  # in the folder, not in the manifest
    bad_lines: list[str] = field(default_factory=list)  # "file:line"


def _local(t: datetime, zone: tzinfo | None) -> datetime:
    """Make a time absolute. A time without a time zone is taken as local time."""
    if t.tzinfo is None:
        t = t.replace(tzinfo=zone) if zone else t.astimezone()
    return t.astimezone(UTC)


def _parse_time(value: Any, zone: tzinfo | None) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return _local(datetime.fromisoformat(value), zone)
    except ValueError:
        return None


def _time_in_name(name: str, zone: tzinfo | None) -> datetime | None:
    m = _NAME_TIME.search(name)
    if not m:
        return None
    *parts, fraction, z = m.groups()
    try:
        t = datetime(*map(int, parts), int((fraction or "0").ljust(6, "0")))
    except ValueError:
        return None
    return _local(t.replace(tzinfo=UTC) if z else t, zone)


def _exif_time(path: Path, zone: tzinfo | None) -> datetime | None:
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            detail = exif.get_ifd(_EXIF_IFD)
    except Exception:  # unreadable photos are reported when they are measured
        return None
    # (time, UTC offset, fraction) tags for: taken, digitized, changed
    for raw, offset, fraction in (
        (detail.get(0x9003), detail.get(0x9011), detail.get(0x9291)),
        (detail.get(0x9004), detail.get(0x9012), detail.get(0x9292)),
        (exif.get(0x0132), detail.get(0x9010), detail.get(0x9290)),
    ):
        try:
            t = datetime.strptime(str(raw).strip("\0 "), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            continue
        digits = str(fraction or "").strip("\0 ")
        if digits.isdigit():
            t = t.replace(microsecond=int(digits[:6].ljust(6, "0")))
        try:
            t = datetime.fromisoformat(t.isoformat() + str(offset or "").strip("\0 "))
        except ValueError:
            pass
        return _local(t, zone)
    return None


def _photo_time(path: Path, zone: tzinfo | None) -> datetime:
    """Best guess without a manifest. The file date comes last: copying can change it."""
    return (
        _time_in_name(path.name, zone)
        or _exif_time(path, zone)
        or datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _natural(name: str) -> list[tuple[int, int, str]]:
    """Sort key that puts photo2 before photo10."""
    return [
        (0, int(part), "") if part.isdecimal() else (1, 0, part)
        for part in re.split(r"(\d+)", name)
        if part
    ]


def _find_manifests(folder: Path) -> list[Path]:
    """manifest.jsonl if there is one, else every .jsonl file (photos can come in chunks)."""
    default = folder / "manifest.jsonl"
    if default.is_file():
        return [default]
    return sorted(p for p in folder.glob("*.jsonl") if not p.name.startswith("."))


def load_photos(
    folder: Path, manifest: Path | None = None, zone: tzinfo | None = None
) -> PhotoList:
    """List the photos of a folder in the order they were taken."""
    if not folder.is_dir():
        raise SproutreelError(f"Photo folder not found: {folder}")
    in_folder = {
        p.name: p
        for p in sorted(folder.iterdir())
        if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".") and p.is_file()
    }
    result = PhotoList([], [manifest] if manifest else _find_manifests(folder))

    entries: dict[str, dict[str, Any]] = {}
    for source in result.manifests:
        try:
            lines = source.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError) as e:
            raise SproutreelError(f"Cannot read the manifest {source}: {e}") from e
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                name = entry["file"]
            except (ValueError, TypeError, KeyError):
                result.bad_lines.append(f"{source.name}:{number}")
                continue
            if not isinstance(name, str):
                result.bad_lines.append(f"{source.name}:{number}")
            elif name in entries:
                result.duplicates.append(name)
            elif name not in in_folder:
                result.missing.append(name)
            else:
                entries[name] = entry
    if result.manifests:
        result.extras = [name for name in in_folder if name not in entries]

    times = {name: _parse_time(entry.get("ts"), zone) for name, entry in entries.items()}
    if entries and not any(times.values()):
        # A manifest without times still gives an order: its lines. Extras go last.
        order = [*entries, *sorted(result.extras, key=_natural)]
        stamps = {name: _photo_time(in_folder[name], zone) for name in order}
    else:
        stamps = {name: times.get(name) or _photo_time(p, zone) for name, p in in_folder.items()}
        order = sorted(stamps, key=lambda name: (stamps[name], _natural(name)))

    for name in order:
        entry = entries.get(name, {})
        result.photos.append(
            Photo(
                in_folder[name],
                name,
                stamps[name],
                _number(entry.get("temp")),
                _number(entry.get("rh")),
            )
        )
    return result
