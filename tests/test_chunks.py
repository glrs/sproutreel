import gzip
import io
import json
import tarfile
from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
import pytest
from conftest import Plant, decode, numbered_photo, read_number
from PIL import Image

from sproutreel.chunks import open_chunk
from sproutreel.cli import main
from sproutreel.errors import SproutreelError
from sproutreel.make import make_video
from sproutreel.manifest import IMAGE_SUFFIXES, Range, load_photos
from sproutreel.settings import parse_settings

STORED = "var/lib/timelapse/images/packing/"
START = datetime(2026, 2, 1, tzinfo=UTC)
UTC_ONLY = (
    "timezone='UTC'\nstabilize.enabled=false\nbrightness.enabled=false\nshadows.enabled=false"
)


def add(tar, name, data):
    info = tarfile.TarInfo(STORED + name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def make_chunk(folder, numbers, tmp_path, order=None):
    """A chunk like the ones from the Raspberry Pi. Photo n is taken n * 6 hours after START."""
    first, last = (START + timedelta(hours=6 * n) for n in (numbers[0], numbers[-1]))
    folder.mkdir(exist_ok=True)
    path = folder / (
        f"chunk_{last:%Y-%m-%dT%H-%M-%S}_count-{len(numbers)}"
        f"__from-{first:%Y-%m-%dT%H-%M}__to-{last:%Y-%m-%dT%H-%M}.tar.gz"
    )
    lines = []
    with tarfile.open(path, "w:gz") as tar:
        for n in order or numbers:
            moment = START + timedelta(hours=6 * n)
            name = f"timelapse-{moment:%Y-%m-%dT%H-%M-%S}-000Z.jpg"
            numbered_photo(tmp_path / "one.jpg", n)
            add(tar, name, (tmp_path / "one.jpg").read_bytes())
            lines.append(json.dumps({"file": name, "ts": moment.isoformat(), "temp": n}))
        add(tar, "chunk.manifest.jsonl", "\n".join(lines).encode())
    return path


@pytest.fixture
def chunks(tmp_path):
    folder = tmp_path / "chunks"
    return [
        make_chunk(folder, list(range(8, 16)), tmp_path, order=[15, 8, 9, 14, 10, 13, 11, 12]),
        make_chunk(folder, list(range(8)), tmp_path),
        make_chunk(folder, list(range(16, 24)), tmp_path),
    ]


def numbers(result):
    return [int(p.temp) for p in result.photos]


def test_video_from_chunks_has_every_photo_in_order(chunks, tmp_path):
    before = sorted(p.name for p in chunks[0].parent.iterdir())
    make_video(chunks[0].parent, tmp_path / "v.mp4", parse_settings(UTC_ONLY))
    assert [read_number(f) for f in decode(tmp_path / "v.mp4")] == list(range(24))
    assert sorted(p.name for p in chunks[0].parent.iterdir()) == before  # nothing unpacked


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (None, None, range(24)),
        ("2026-02-03", None, range(8, 24)),
        (None, "2026-02-01", range(0, 4)),
        ("2026-02-02", "2026-02-03", range(4, 12)),
        ("2026-02-01T06:00", "2026-02-01T12:00", range(1, 3)),
        ("2026-02-01T06:00:01", "2026-02-01T12:00:00Z", range(2, 3)),
    ],
)
def test_range_by_time(chunks, start, end, expected):
    result = load_photos(chunks[0].parent, zone=UTC, span=Range(start, end))
    assert numbers(result) == list(expected)


def test_range_by_chunk(chunks):
    folder = chunks[0].parent
    middle, first, last = (c.name for c in chunks)
    assert numbers(load_photos(folder, span=Range(middle, None))) == list(range(8, 24))
    assert numbers(load_photos(folder, span=Range(None, middle))) == list(range(16))
    assert numbers(load_photos(folder, span=Range(middle, middle))) == list(range(8, 16))
    assert numbers(load_photos([chunks[2], chunks[1]])) == [*range(8), *range(16, 24)]
    with pytest.raises(SproutreelError, match="no chunk named"):
        load_photos(folder, span=Range("other.tar.gz", None))
    with pytest.raises(SproutreelError, match="not a chunk's file name"):
        load_photos(folder, span=Range("yesterday", None))


def test_empty_range_is_explained(chunks, tmp_path, capsys):
    args = ["make", str(chunks[0].parent), "-o", str(tmp_path / "v.mp4"), "--from", "2030-01-01"]
    assert main(args) == 1
    assert "No photos found in this range" in capsys.readouterr().err


def test_overlapping_chunks_use_each_photo_once(tmp_path):
    folder = tmp_path / "chunks"
    make_chunk(folder, list(range(6)), tmp_path)
    make_chunk(folder, list(range(4, 10)), tmp_path)
    result = load_photos(folder)
    assert numbers(result) == list(range(10))
    assert len(result.duplicates) == 2


def test_same_name_in_two_folders_stays_two_photos(tmp_path):
    for i in range(2):
        (tmp_path / str(i)).mkdir()
        numbered_photo(tmp_path / str(i) / "a.jpg", 1 + i * 84, mtime=1000 + i)
    make_video([tmp_path / "1", tmp_path / "0"], tmp_path / "v.mp4", parse_settings(UTC_ONLY))
    assert [read_number(f) for f in decode(tmp_path / "v.mp4")] == [1, 85]


def big_chunk(path, sizes):
    rng = np.random.default_rng(0)
    files = {f"{i}.jpg": rng.bytes(size) for i, size in enumerate(sizes)}
    with tarfile.open(path, "w" if path.suffix == ".tar" else "w:gz") as tar:
        for name, data in files.items():
            add(tar, name, data)
    return files


@pytest.mark.parametrize("suffix", [".tar.gz", ".tar", "-joined.tar.gz"])
def test_photos_can_be_read_in_any_order(tmp_path, suffix):
    path = tmp_path / f"c{suffix}"
    files = big_chunk(path, [9_000_000, 10, 5_000_000, 0, 4 << 20, 123_456])
    if suffix.startswith("-joined"):
        raw = gzip.decompress(path.read_bytes())
        path.write_bytes(gzip.compress(raw[:7_000_000]) + gzip.compress(raw[7_000_000:]))
    chunk = open_chunk(path, IMAGE_SUFFIXES)
    assert not chunk.damaged
    assert [m.name for m in chunk.members] == list(files)
    for i in (5, 0, 3, 2, 4, 1, 0):
        assert chunk.read(chunk.members[i]) == files[f"{i}.jpg"]


@pytest.mark.parametrize("suffix", [".tar.gz", ".tar"])
def test_cut_off_chunk_gives_the_photos_before_the_cut(tmp_path, suffix):
    path = tmp_path / f"c{suffix}"
    files = big_chunk(path, [1_000_000] * 8)
    path.write_bytes(path.read_bytes()[:5_500_000])
    chunk = open_chunk(path, IMAGE_SUFFIXES)
    assert chunk.damaged
    assert len(chunk.members) == 5
    assert all(chunk.read(m) == files[m.name] for m in chunk.members)


def test_file_that_is_no_chunk_is_reported(tmp_path):
    (tmp_path / "bad.tar.gz").write_bytes(b"hello")
    result = load_photos(tmp_path)
    assert result.photos == [] and result.damaged_chunks == ["bad.tar.gz"]


def test_chunk_and_folder_give_the_same_measurements(tmp_path):
    """The whole path with alignment, from a chunk and from the same photos loose."""
    from sproutreel.measure import measure

    Plant().shoot(tmp_path / "p", 8)
    with tarfile.open(tmp_path / "c.tar.gz", "w:gz") as tar:
        for path in sorted((tmp_path / "p").iterdir()):
            tar.add(path, STORED + path.name)
    results = [
        measure(load_photos(source).photos, True, 4, lambda *_: None)
        for source in (tmp_path / "p", tmp_path / "c.tar.gz")
    ]
    assert len(results[0].shots) == 8
    assert [s.transform for s in results[0].shots] == [s.transform for s in results[1].shots]
    assert [s.level for s in results[0].shots] == [s.level for s in results[1].shots]


def test_turned_camera_photo_is_upright(tmp_path):
    (tmp_path / "p").mkdir()
    image = np.zeros((400, 300, 3), np.uint8)
    image[:100] = 255  # white on top when upright
    exif = Image.Exif()
    exif[0x0112] = 6  # stored lying on its side
    stored = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    Image.fromarray(stored).save(tmp_path / "p/a.jpg", exif=exif)
    make_video(tmp_path / "p", tmp_path / "v.mp4")
    frame = decode(tmp_path / "v.mp4")[0]
    assert frame.shape[:2] == (400, 300)
    assert frame[40, 150].min() > 240 and frame[300].max() < 10
