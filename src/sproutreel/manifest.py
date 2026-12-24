"""The list of photos, in the order they were taken, with temperature and humidity.

A manifest is a JSON Lines file next to the photos, one object per photo:
{"file": "a.jpg", "ts": "2025-09-20T23:53:59.817Z", "kind": "timelapse", "temp": 27.2, "rh": 63}
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from .chunks import Chunk, Member, is_chunk, open_chunk
from .errors import SproutreelError
from .threads import Progress, ordered_map

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_NAME_TIME = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[T_ ](\d{2})[-:](\d{2})[-:](\d{2})(?:[-.](\d{1,6}))?(Z?)"
)
_EXIF_IFD = 0x8769


@dataclass(frozen=True)
class LooseFile:
    path: Path

    def read(self) -> bytes:
        return self.path.read_bytes()

    def modified(self) -> float:
        return self.path.stat().st_mtime

    def fingerprint(self) -> list:
        info = self.path.stat()
        return [str(self.path), info.st_size, info.st_mtime_ns, info.st_ctime_ns]


@dataclass(frozen=True)
class PackedFile:
    chunk: Chunk
    member: Member

    def read(self) -> bytes:
        return self.chunk.read(self.member)

    def modified(self) -> float:
        return self.member.modified

    def fingerprint(self) -> list:
        return [*LooseFile(self.chunk.path).fingerprint(), self.member.offset, self.member.size]


@dataclass(frozen=True)
class Photo:
    file: LooseFile | PackedFile | None
    name: str
    time: datetime
    temp: float | None = None
    rh: float | None = None
    source: str = ""  # its chunk, or its folder if there are several; else empty

    @property
    def key(self) -> str:
        """Tells photos apart, also when two sources use the same file name."""
        return f"{self.source}/{self.name}" if self.source else self.name


@dataclass
class PhotoList:
    photos: list[Photo]
    missing: list[str] = field(default_factory=list)  # in the manifest, but no such photo
    duplicates: list[str] = field(default_factory=list)  # listed or packed more than once
    extras: list[str] = field(default_factory=list)  # not in the manifest
    bad_lines: list[str] = field(default_factory=list)  # "file:line"
    chunks: list[str] = field(default_factory=list)  # chunks that were used
    damaged_chunks: list[str] = field(default_factory=list)


@dataclass
class _Source:
    """The photos of a folder, or of one chunk, with their manifest entries."""

    label: str
    files: dict[str, LooseFile | PackedFile]
    texts: dict[str, bytes]
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)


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


def _exif_time(data: bytes, zone: tzinfo | None) -> datetime | None:
    try:
        with Image.open(BytesIO(data)) as img:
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


def _photo_time(name: str, file: LooseFile | PackedFile, zone: tzinfo | None) -> datetime:
    """Best guess without a manifest. The file date comes last: copying can change it."""
    return (
        _time_in_name(name, zone)
        or _exif_time(file.read(), zone)
        or datetime.fromtimestamp(file.modified(), tz=UTC)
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


def _folder_manifests(folder: Path) -> list[Path]:
    """manifest.jsonl if there is one, else every .jsonl file."""
    default = folder / "manifest.jsonl"
    if default.is_file():
        return [default]
    return sorted(p for p in folder.glob("*.jsonl") if not p.name.startswith("."))


def _read_manifest(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as e:
        raise SproutreelError(f"Cannot read the manifest {path}: {e}") from e


def _parse_manifest(name: str, text: bytes, source: _Source, result: PhotoList) -> None:
    for number, line in enumerate(text.decode("utf-8-sig", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            photo = entry["file"]
        except (ValueError, TypeError, KeyError):
            photo = None
        if not isinstance(photo, str):
            result.bad_lines.append(f"{name}:{number}")
            continue
        photo = photo.replace("\\", "/").rsplit("/", 1)[-1]  # some packers store the full path
        if photo in source.entries:
            result.duplicates.append(photo)
        else:
            source.entries[photo] = entry


@dataclass(frozen=True)
class Range:
    """Which part of a timelapse to use. Each end is a chunk's file name, a date or a time."""

    start: str | None = None
    end: str | None = None


_CHUNK_SPAN = re.compile(r"from-(\d{4}-\d{2}-\d{2})T.*?to-(\d{4}-\d{2}-\d{2})T")


def _pick_chunks(
    chunks: list[Path], span: Range, zone: tzinfo | None
) -> tuple[list[Path], datetime | None, datetime | None]:
    """Chunks inside the range, plus the first moment and the end of the times to use."""
    names = [p.name for p in chunks]

    def resolve(text: str | None, last: bool) -> int | datetime | None:
        if text is None:
            return None
        if is_chunk(Path(text)):
            if Path(text).name not in names:
                raise SproutreelError(f"There is no chunk named {Path(text).name}")
            return names.index(Path(text).name)
        try:
            if len(text) == 10:  # a whole day
                day = date.fromisoformat(text) + timedelta(days=int(last))
                return _local(datetime.combine(day, time()), zone)
            moment = _local(datetime.fromisoformat(text), zone)
        except ValueError:
            raise SproutreelError(
                f"'{text}' is not a chunk's file name, a date like 2026-02-04 or a time like "
                "2026-02-04T13:15"
            ) from None
        if not last:
            return moment
        # Include the whole minute or second that was named.
        return moment + (timedelta(minutes=1) if text.count(":") < 2 else timedelta(seconds=1))

    start, end = resolve(span.start, False), resolve(span.end, True)
    if isinstance(start, int):
        chunks = chunks[start:]
    if isinstance(end, int):
        chunks = [p for p in chunks if names.index(p.name) <= end]
    after = start if isinstance(start, datetime) else None
    before = end if isinstance(end, datetime) else None

    def may_match(path: Path) -> bool:
        """False if the dates in the name rule the chunk out, which saves reading it."""
        found = _CHUNK_SPAN.search(path.name)
        if not found:
            return True
        try:
            first, last = (date.fromisoformat(d) for d in found.groups())
        except ValueError:
            return True
        # Two days of slack, because the name does not say which time zone it uses.
        slack = timedelta(days=2)
        return not (
            (after and last + slack < after.date()) or (before and first - slack > before.date())
        )

    return [p for p in chunks if may_match(p)], after, before


def load_photos(
    inputs: Path | Sequence[Path],
    manifest: Path | None = None,
    zone: tzinfo | None = None,
    span: Range = Range(),  # noqa: B008 - immutable
    workers: int = 4,
    progress: Progress = lambda step, done, total: None,
) -> PhotoList:
    """List the photos in folders and chunks, in the order they were taken.

    A folder can hold loose photos, chunks, or both.
    """
    folders: list[Path] = []
    chunks: list[Path] = []
    for path in [inputs] if isinstance(inputs, Path) else inputs:
        if path.is_dir():
            folders.append(path)
            chunks += [p for p in path.iterdir() if is_chunk(p) and p.is_file()]
        elif path.is_file() and is_chunk(path):
            chunks.append(path)
        elif path.exists():
            raise SproutreelError(f"{path} is not a folder or a chunk (.tar.gz, .tgz or .tar)")
        else:
            raise SproutreelError(f"Not found: {path}")
    chunks = sorted(dict.fromkeys(p.resolve() for p in chunks), key=lambda p: _natural(p.name))
    chunks, after, before = _pick_chunks(chunks, span, zone)

    result = PhotoList([])
    sources = []
    # When the range names chunks, loose photos are not part of it.
    if not any(end and is_chunk(Path(end)) for end in (span.start, span.end)):
        for folder in folders:
            files = {
                p.name: LooseFile(p.resolve())
                for p in sorted(folder.iterdir())
                if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".") and p.is_file()
            }
            texts = {}
            if not manifest:
                texts = {p.name: _read_manifest(p) for p in _folder_manifests(folder)}
            sources.append(_Source(str(folder) if len(folders) > 1 else "", files, texts))
    names = [p.name for p in chunks]
    opened = ordered_map(lambda p: open_chunk(p, IMAGE_SUFFIXES), chunks, workers)
    for i, chunk in enumerate(opened, 1):
        progress("Reading chunks", i, len(chunks))
        name = chunk.path.name
        label = name if names.count(name) == 1 else str(chunk.path)
        result.chunks.append(label)
        if chunk.damaged:
            result.damaged_chunks.append(label)
        files = {m.name: PackedFile(chunk, m) for m in chunk.members}
        sources.append(_Source(label, files, {} if manifest else chunk.texts))

    if manifest:
        shared = _Source("", {}, {})
        _parse_manifest(manifest.name, _read_manifest(manifest), shared, result)
        for source in sources:
            source.entries = shared.entries
        present = {name for source in sources for name in source.files}
        result.missing = [name for name in shared.entries if name not in present]
    else:
        for source in sources:
            for name, text in source.texts.items():
                _parse_manifest(name, text, source, result)
            # Photos of a damaged chunk are missing for a reason that is reported already.
            if source.label not in result.damaged_chunks:
                result.missing += [name for name in source.entries if name not in source.files]

    has_manifest = any(source.entries for source in sources)
    seen: dict[tuple[str, int], str] = {}
    for source in sources:
        for name, file in source.files.items():
            entry = source.entries.get(name, {})
            moment = _parse_time(entry.get("ts"), zone) or _photo_time(name, file, zone)
            if (after and moment < after) or (before and moment >= before):
                continue
            photo = Photo(
                file, name, moment, _number(entry.get("temp")), _number(entry.get("rh")),
                source.label,
            )  # fmt: skip
            # Chunks can overlap. The same name and size means the same photo.
            if isinstance(file, PackedFile):
                size = file.member.size
            else:
                size = file.path.stat().st_size
            if (name, size) in seen:
                result.duplicates.append(photo.key)
                continue
            seen[name, size] = photo.key
            if has_manifest and not entry:
                result.extras.append(photo.key)
            result.photos.append(photo)

    entries = sources[0].entries if len(sources) == 1 else {}
    if entries and not any(_parse_time(e.get("ts"), zone) for e in entries.values()):
        # A manifest without times still gives an order: its lines. Extras go last.
        lines = {name: i for i, name in enumerate(entries)}
        result.photos.sort(key=lambda p: (lines.get(p.name, len(lines)), _natural(p.name)))
    else:
        result.photos.sort(key=lambda p: (p.time, _natural(p.name)))
    return result
