"""Manifest-aware loader for deterministic ordering and metadata.

Reads newline-delimited JSON (JSONL) manifests when present and builds an
ordered frame list with robust fallbacks. Also detects extras and missing files.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ExifTags

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class FrameRecord:
    path: Path
    file: str
    ts: datetime | None
    meta: dict[str, Any]
    notes: list[str]


@dataclass
class LoadResult:
    frames: list[FrameRecord]
    missing: list[str]
    extras: list[Path]
    used_manifest: bool
    had_invalid_lines: int
    had_duplicate_ts: bool
    has_manual_prefix: bool


def _parse_iso8601_z(s: str) -> datetime | None:
    try:
        # Handle trailing Z as UTC
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s)
    except Exception:
        return None


def _get_exif_datetime(path: Path) -> datetime | None:
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None
            # Find tag id for DateTimeOriginal or DateTime
            tag_map = {ExifTags.TAGS.get(k, str(k)): k for k in exif.keys()}
            for key_name in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                if key_name in tag_map:
                    raw = exif.get(tag_map[key_name])
                    if not raw:
                        continue
                    # Format: "YYYY:MM:DD HH:MM:SS"
                    try:
                        dt = datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S")
                        # EXIF datetimes are naive; treat as UTC to avoid local conversions
                        return dt.replace(tzinfo=timezone.utc)
                    except Exception:
                        continue
    except Exception:
        return None
    return None


def _numeric_key(name: str) -> int:
    # Extract largest integer in filename for deterministic numeric sort fallback
    nums = re.findall(r"(\d+)", name)
    return int(nums[-1]) if nums else 0


def _list_images(input_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in input_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    return sorted(files)


def _find_manifest_jsonl(input_dir: Path) -> Path | None:
    # Prefer manifest.jsonl; otherwise any single *.jsonl
    candidate = input_dir / "manifest.jsonl"
    if candidate.exists():
        return candidate
    jsonls = list(input_dir.glob("*.jsonl"))
    if jsonls:
        # deterministic pick by name
        return sorted(jsonls)[0]
    return None


def read_manifest_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    items: list[dict[str, Any]] = []
    invalid = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    items.append(obj)
                else:
                    invalid += 1
            except json.JSONDecodeError:
                invalid += 1
    return items, invalid


def load_and_order(input_dir: Path) -> LoadResult:
    input_dir = Path(input_dir)
    used_manifest = False
    had_invalid_lines = 0
    missing: list[str] = []

    all_files = _list_images(input_dir)
    all_by_name = {p.name: p for p in all_files}

    frames: list[FrameRecord] = []

    manifest_path = _find_manifest_jsonl(input_dir)
    if manifest_path:
        used_manifest = True
        items, invalid = read_manifest_jsonl(manifest_path)
        had_invalid_lines = invalid
        for obj in items:
            file_name = obj.get("file")
            ts_raw = obj.get("ts")
            ts = _parse_iso8601_z(ts_raw) if isinstance(ts_raw, str) else None
            meta = {k: obj.get(k) for k in ("kind", "temp", "rh")}
            notes: list[str] = []
            if file_name in all_by_name:
                frames.append(
                    FrameRecord(
                        path=all_by_name[file_name], file=file_name, ts=ts, meta=meta, notes=notes
                    )
                )
            else:
                missing.append(file_name)
    else:
        used_manifest = False

    # Add extras: files not in manifest
    manifest_names = {fr.file for fr in frames}
    extras: list[Path] = [p for p in all_files if p.name not in manifest_names]

    # Build full ordering key across all included files (manifest + extras)
    def key_fn(p: Path, ts_guess: datetime | None) -> tuple:
        # Fallback order: file mtime (as UTC), then EXIF time, then numeric filename, then name
        try:
            mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        except Exception:
            mtime = datetime.fromtimestamp(0, tz=timezone.utc)
        exif_dt = _get_exif_datetime(p) or datetime.fromtimestamp(0, tz=timezone.utc)
        numeric = _numeric_key(p.name)
        # Primary: provided ts if any (from manifest), otherwise mtime
        primary = ts_guess or mtime
        return (primary, exif_dt, numeric, p.name)

    # For manifest frames, keep even if ts None (will key by mtime)
    existing_names = set(all_by_name.keys())
    # Prepare complete records list, adding extras as FrameRecords with metadata blank
    if extras:
        for p in extras:
            frames.append(FrameRecord(path=p, file=p.name, ts=None, meta={}, notes=["extra-file"]))

    # Sort frames deterministically
    frames.sort(key=lambda fr: key_fn(fr.path, fr.ts))

    # Duplicate ts detection
    had_duplicate_ts = False
    seen_ts: dict[datetime, int] = {}
    for fr in frames:
        if fr.ts is not None:
            if fr.ts in seen_ts:
                had_duplicate_ts = True
            else:
                seen_ts[fr.ts] = 1

    has_manual_prefix = any(fr.file.startswith("manual_") for fr in frames)

    return LoadResult(
        frames=frames,
        missing=missing,
        extras=extras,
        used_manifest=used_manifest,
        had_invalid_lines=had_invalid_lines,
        had_duplicate_ts=had_duplicate_ts,
        has_manual_prefix=has_manual_prefix,
    )
