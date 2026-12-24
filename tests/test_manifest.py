import json
import os
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest
from PIL import Image

from sproutreel.errors import SproutreelError
from sproutreel.manifest import load_photos


def photo(folder, name, mtime=0, exif_time=None):
    image = Image.new("RGB", (8, 8))
    exif = Image.Exif()
    if exif_time:
        exif.get_ifd(0x8769)[0x9003] = exif_time
    image.save(folder / name, exif=exif)
    os.utime(folder / name, (mtime, mtime))


def write(folder, *entries):
    lines = [e if isinstance(e, str) else json.dumps(e) for e in entries]
    (folder / "manifest.jsonl").write_text("\n".join(lines))


def names(result):
    return [p.name for p in result.photos]


def test_reports_problems_and_reads_climate(tmp_path):
    for name in ("a.jpg", "b.jpg", "2025-01-01T00-30-00-000Z.jpg", "._a.jpg"):
        photo(tmp_path, name)
    write(
        tmp_path,
        {"file": "b.jpg", "ts": "2025-01-01T01:00:00Z", "temp": "21.5", "rh": None},
        {"file": "a.jpg", "ts": "2025-01-01T00:00:00Z", "temp": 20, "rh": 60},
        {"file": "a.jpg", "ts": "2025-01-01T05:00:00Z"},
        {"file": "gone.jpg", "ts": "2025-01-01T00:00:00Z"},
        "not json",
    )
    result = load_photos(tmp_path)
    assert names(result) == ["a.jpg", "2025-01-01T00-30-00-000Z.jpg", "b.jpg"]
    assert (result.photos[0].temp, result.photos[0].rh) == (20, 60)
    assert (result.photos[2].temp, result.photos[2].rh) == (21.5, None)
    assert result.duplicates == ["a.jpg"]
    assert result.missing == ["gone.jpg"]
    assert result.extras == ["2025-01-01T00-30-00-000Z.jpg"]
    assert result.bad_lines == ["manifest.jsonl:5"]


def test_camera_time_beats_file_date(tmp_path):
    photo(tmp_path, "x.jpg", mtime=1, exif_time="2025:06:01 12:00:00")
    photo(tmp_path, "y.jpg", mtime=2, exif_time="2025:06:01 11:00:00")
    result = load_photos(tmp_path, zone=ZoneInfo("Europe/Stockholm"))
    assert names(result) == ["y.jpg", "x.jpg"]
    assert result.photos[1].time == datetime(2025, 6, 1, 10, tzinfo=UTC)


def test_equal_times_use_number_order(tmp_path):
    for name in ("p10.jpg", "p9.jpg", "p1.jpg"):
        photo(tmp_path, name, mtime=5)
    assert names(load_photos(tmp_path)) == ["p1.jpg", "p9.jpg", "p10.jpg"]


def test_manifest_without_times_gives_its_own_order(tmp_path):
    for i, name in enumerate(("a.jpg", "b.jpg", "c.jpg")):
        photo(tmp_path, name, mtime=i)
    write(tmp_path, {"file": "c.jpg"}, {"file": "a.jpg"}, {"file": "b.jpg"})
    assert names(load_photos(tmp_path)) == ["c.jpg", "a.jpg", "b.jpg"]


def test_several_manifests_are_combined(tmp_path):
    """Photos can arrive in chunks, each with its own manifest."""
    for name in ("a.jpg", "b.jpg"):
        photo(tmp_path, name)
    one = {"file": "a.jpg", "ts": "2025-01-02T00:00:00Z", "temp": 1}
    two = {"file": "b.jpg", "ts": "2025-01-01T00:00:00Z", "temp": 2}
    (tmp_path / "chunk1.manifest.jsonl").write_text(json.dumps(one))
    (tmp_path / "chunk2.manifest.jsonl").write_text(json.dumps(two))
    result = load_photos(tmp_path)
    assert [(p.name, p.temp) for p in result.photos] == [("b.jpg", 2), ("a.jpg", 1)]


def test_missing_folder(tmp_path):
    with pytest.raises(SproutreelError, match="not found"):
        load_photos(tmp_path / "nope")
