"""Reads photos out of packed chunks (.tar.gz, .tgz or .tar) without unpacking them to disk.

A gzip file can normally only be read from the start. While a chunk is read for the first
time, the state of the decompressor is kept at regular points. A photo is then read by
continuing from the point just before it, so photos can be read in any order.
"""

from __future__ import annotations

import bisect
import tarfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

SUFFIXES = (".tar.gz", ".tgz", ".tar")

_STEP = 4 << 20  # unpacked bytes between two points; each point takes about 40 kB of memory
_BLOCK = 1 << 18


def is_chunk(path: Path) -> bool:
    return path.name.lower().endswith(SUFFIXES) and not path.name.startswith(".")


@dataclass
class Member:
    """A file inside a chunk. Only the last part of its stored path is used."""

    name: str
    offset: int  # position in the unpacked data
    size: int
    modified: float


@dataclass
class Chunk:
    path: Path
    members: list[Member] = field(default_factory=list)
    texts: dict[str, bytes] = field(default_factory=dict)  # contents of the manifests
    damaged: bool = False  # cut off or corrupt; members before the damage are still listed
    _points: list[tuple[int, int, Any]] = field(default_factory=list)

    def read(self, member: Member) -> bytes:
        with self.path.open("rb") as file:
            if not self._points:  # a plain .tar
                file.seek(member.offset)
                data = file.read(member.size)
            else:
                i = bisect.bisect_right(self._points, member.offset, key=lambda p: p[0]) - 1
                position, source, state = self._points[i]
                file.seek(source)
                stream = _Unpacker(file, position, state.copy())
                stream.skip(member.offset - position)
                data = stream.read(member.size)
        if len(data) != member.size:
            raise OSError(f"{self.path} is cut off")
        return data


class _Unpacker:
    """The unpacked contents of a gzip file, from the start or from a saved point."""

    def __init__(self, file: BinaryIO, position: int = 0, state: Any = None):
        self.file = file
        self.position = position  # in the unpacked data, of the next byte to hand out
        self.state = state or _new_state()
        self.points: list[tuple[int, int, Any]] | None = None
        self.buffer = b""
        self.complete = False  # the gzip data ended properly

    def _more(self) -> bool:
        """Unpack one more block. False at the end."""
        while True:
            if self.points is not None:
                start = self.position + len(self.buffer)
                if not self.points or start - self.points[-1][0] >= _STEP:
                    self.points.append((start, self.file.tell(), self.state.copy()))
            block = self.file.read(_BLOCK)
            if not block:
                self.complete = self.state.eof
                return False
            parts = []
            while block:
                if self.state.eof:  # gzip files can be several streams in a row
                    block = block.lstrip(b"\0")
                    if not block:
                        break
                    self.state = _new_state()
                parts.append(self.state.decompress(block))
                block = self.state.unused_data
            unpacked = b"".join(parts)
            if unpacked:
                self.buffer += unpacked
                return True

    def read(self, size: int) -> bytes:
        parts, need = [], size
        while need and (self.buffer or self._more()):
            part, self.buffer = self.buffer[:need], self.buffer[need:]
            self.position += len(part)
            need -= len(part)
            parts.append(part)
        return b"".join(parts)

    def skip(self, size: int) -> None:
        while size > 0 and (part := self.read(min(size, _BLOCK))):
            size -= len(part)


def _new_state() -> Any:
    return zlib.decompressobj(wbits=31)


def open_chunk(path: Path, wanted: set[str]) -> Chunk:
    """List the files with the wanted suffixes in a chunk, and load its manifests."""
    chunk = Chunk(path)
    packed = not path.name.lower().endswith(".tar")
    with path.open("rb") as file:
        stream = _Unpacker(file) if packed else file
        if packed:
            stream.points = chunk._points
        try:
            # "r|" reads strictly forwards, which is what lets the points be collected.
            with tarfile.open(fileobj=stream, mode="r|") as tar:
                for info in tar:
                    name = PurePosixPath(info.name).name
                    suffix = PurePosixPath(name).suffix.lower()
                    if not info.isreg() or name.startswith("."):
                        continue
                    if suffix == ".jsonl":
                        chunk.texts[name] = tar.extractfile(info).read()
                    elif suffix in wanted:
                        chunk.members.append(Member(name, info.offset_data, info.size, info.mtime))
                    tar.members = []  # tarfile would otherwise keep every entry
            if packed:
                stream.buffer = b""
                while stream._more():  # to the end, to notice damage after the last file
                    stream.buffer = b""
                chunk.damaged = not stream.complete
        except (tarfile.TarError, zlib.error, EOFError, OSError):
            chunk.damaged = True
        if chunk.damaged:
            # The last file may be cut off. Its header says where it should end.
            end = _readable(chunk) if packed else path.stat().st_size
            chunk.members = [m for m in chunk.members if m.offset + m.size <= end]
    # Keep only the points that a photo is read from.
    starts = [p[0] for p in chunk._points]
    used = {bisect.bisect_right(starts, m.offset) - 1 for m in chunk.members}
    chunk._points = [p for i, p in enumerate(chunk._points) if i in used]
    return chunk


def _readable(chunk: Chunk) -> int:
    """How many unpacked bytes can be read before the damage."""
    if not chunk._points:
        return 0
    position, source, state = chunk._points[-1]
    with chunk.path.open("rb") as file:
        file.seek(source)
        stream = _Unpacker(file, position, state.copy())
        try:
            while part := stream.read(_BLOCK):
                position += len(part)
        except zlib.error:
            pass
    return position
