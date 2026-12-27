"""What the GUI works on: the photos that are open, their measurements, and one running job."""

from __future__ import annotations

import base64
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import asdict, fields, is_dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any, get_type_hints

import cv2
import numpy as np

from ..chunks import is_chunk
from ..errors import SproutreelError
from ..gaps import find_gaps, find_pace, video_paths
from ..make import (
    Renderer,
    Summary,
    check_output,
    default_workers,
    list_photos,
    measure_photos,
    plan_all,
    render_video,
    without_dark,
)
from ..manifest import IMAGE_SUFFIXES, PhotoList, Range
from ..measure import Measurement
from ..overlay import Overlay, readings
from ..plan import video_size
from ..settings import GapChoice, Settings, Widget, settings_from

CLIP_SECONDS = 5
CLIP_SIDE = 1280


class Stopped(Exception):
    """The person stopped the job."""


class Outdated(SproutreelError):
    """The request is about photos that are no longer open."""


class Job:
    def __init__(self, kind: str):
        self.kind = kind
        self.step, self.done, self.total = "Starting", 0, 0
        self.step_started = time.monotonic()
        self.stopping = threading.Event()
        self.thread: threading.Thread | None = None

    def progress(self, step: str, done: int, total: int) -> None:
        if self.stopping.is_set():
            raise Stopped
        if step != self.step:
            self.step_started = time.monotonic()
        self.step, self.done, self.total = step, done, total

    def describe(self) -> dict[str, Any]:
        left = None
        spent = time.monotonic() - self.step_started
        if self.done and spent > 3:
            left = spent / self.done * (self.total - self.done)
        return {
            "kind": self.kind,
            "step": self.step,
            "done": self.done,
            "total": self.total,
            "secondsLeft": left,
            "stopping": self.stopping.is_set(),
        }


class Session:
    def __init__(self, workers: int | None = None):
        self.workers = workers
        self.inputs: list[Path] = []
        self.listed: PhotoList | None = None
        # By whether stabilizing is on, because it changes what is measured.
        self.measured: dict[bool, Measurement] = {}
        self.version = 0  # goes up whenever the photos or their measurements change
        self.job: Job | None = None
        self.last: dict[str, Any] | None = None  # how the last job ended
        self.jobs_ended = 0
        self.video: Path | None = None
        self._scratch = tempfile.TemporaryDirectory(prefix="sproutreel-")
        self.clip = Path(self._scratch.name) / "clip.mp4"
        self._lock = threading.RLock()
        self._renderers: OrderedDict[tuple, Renderer] = OrderedDict()

    def close(self) -> None:
        job = self.job
        if job:
            job.stopping.set()
            job.thread.join(20)  # lets an unfinished video be removed
        self._scratch.cleanup()

    # --- Jobs ---

    def _start(self, kind: str, work: Callable[[Job], dict[str, Any] | None]) -> None:
        with self._lock:
            old = self.job
            # Opening other photos makes measuring the old ones pointless.
            if old and not (kind == "open" and old.kind in ("open", "measure")):
                raise SproutreelError("Wait until the current step is done, or stop it first.")
            if old:
                old.stopping.set()
            job = self.job = Job(kind)

        def run() -> None:
            if old:
                old.thread.join()
            end: dict[str, Any] = {"kind": kind, "ok": True}
            try:
                if job.stopping.is_set():
                    raise Stopped
                end["result"] = work(job)
            except Stopped:
                end |= {"ok": False, "stopped": True}
            except (SproutreelError, OSError) as e:
                end |= {"ok": False, "error": str(e)}
            except Exception as e:
                end |= {"ok": False, "error": f"Unexpected error: {e!r}"}
                sys.excepthook(*sys.exc_info())
            with self._lock:
                if self.job is job:  # else a newer job has replaced this one
                    self.job = None
                    self.last = end
                    self.jobs_ended += 1

        job.thread = threading.Thread(target=run, daemon=True)
        job.thread.start()

    def stop(self) -> None:
        job = self.job
        if job:
            job.stopping.set()

    def open(self, inputs: Sequence[Path], span: Range, settings: Settings) -> None:
        inputs = list(inputs)
        if not inputs:
            raise SproutreelError("Choose a folder with photos or chunks first.")

        def work(job: Job) -> None:
            listed = list_photos(
                inputs, settings, span=span, workers=self.workers, progress=job.progress
            )
            with self._lock:
                self.inputs, self.listed, self.measured = inputs, listed, {}
                self._changed()
            self._measure(job, settings)

        self._start("open", work)

    def measure(self, settings: Settings) -> None:
        self._photos()
        self._start("measure", lambda job: self._measure(job, settings) and None)

    def _measure(self, job: Job, settings: Settings) -> Measurement:
        stabilize = settings.stabilize.enabled
        if stabilize not in self.measured:
            measured = measure_photos(
                self.inputs, self._photos(), settings, workers=self.workers, progress=job.progress
            )
            with self._lock:
                self.measured[stabilize] = measured
                self._changed()
        return self.measured[stabilize]

    def _changed(self) -> None:
        self.version += 1
        self._renderers.clear()

    def render(self, output: Path, settings: Settings, overwrite: bool) -> None:
        listed = self._photos()
        check_output(output)
        self.check_place(output)
        Overlay(settings, 640, 360, listed.photos[0].time)  # finds mistakes before measuring

        def check_parts() -> None:
            """A gap can divide the video. Those files have names the person did not type."""
            gaps = find_gaps(self._shown(settings)[0], settings)
            paths = video_paths(output, 1 + sum(gap.choice.use == "split" for gap in gaps))
            if not overwrite and (there := [p.name for p in paths if p.exists()]):
                raise FileExistsError(f"{', '.join(there)} already exists.")

        check_parts()

        def work(job: Job) -> dict[str, Any]:
            measured = self._measure(job, settings)
            check_parts()
            summary = render_video(
                listed, measured, output, settings, workers=self.workers, progress=job.progress
            )
            self.video = summary.videos[0]
            return _report(summary)

        self._start("render", work)

    def make_clip(self, first: int, settings: Settings) -> None:
        """A few seconds at a small size, to judge flicker and movement."""
        video = settings.video
        small = replace(
            settings,
            video=replace(video, max_side=min(video.max_side, CLIP_SIDE), preset="ultrafast"),
        )

        def work(job: Job) -> dict[str, Any]:
            measured = self._measure(job, settings)
            photos = self._shown(settings)[0]
            count = len(photos)
            pace = find_pace(count, find_gaps(photos, settings), video)
            # Enough photos that at least one frame is among them, also at a very high speed.
            least = math.ceil(pace.step) + 1 if pace.step > 1 else 1
            length = min(count, max(least, round(CLIP_SECONDS * pace.fps * pace.step)))
            start = max(0, min(first, count - length))
            summary = render_video(
                self._photos(), measured, self.clip, small,
                only=range(start, start + length), workers=self.workers, progress=job.progress,
            )  # fmt: skip
            return {"first": start, "frames": summary.frames}

        self._start("clip", work)

    def check_place(self, path: Path) -> None:
        """Never save onto the separate drive that holds the original photos."""
        with suppress(OSError):
            target = path.parent.stat().st_dev
            if target == Path.home().stat().st_dev:
                return
            # Also the photos of last time: they may not have been opened yet.
            known = [*self.inputs, *map(Path, (recall() or {}).get("inputs") or [])]
            drives = set()
            for photos in known:
                with suppress(OSError):
                    drives.add(photos.stat().st_dev)
            if target in drives:
                raise SproutreelError(
                    "The original photos are on this drive, and Sproutreel saves nothing there. "
                    "Choose a folder on another drive."
                )

    # --- What the page shows ---

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "job": self.job and self.job.describe(),
                "last": self.last,
                "jobsEnded": self.jobs_ended,
                "version": self.version,
                "open": self.listed is not None,
                "measured": [on for on in (True, False) if on in self.measured],
            }

    def _photos(self) -> PhotoList:
        if self.listed is None:
            raise SproutreelError("No photos are open.")
        return self.listed

    def _shown(self, settings: Settings) -> tuple[list, Measurement | None]:
        """The photos in the video. Damaged and dark ones are known after measuring."""
        listed, measured = self._photos(), self.measured.get(settings.stabilize.enabled)
        if measured is None:
            return listed.photos, None
        measured, _ = without_dark(measured, settings)
        by_key = {photo.key: photo for photo in listed.photos}
        return [by_key[shot.key] for shot in measured.shots], measured

    def photos(self, settings: Settings) -> dict[str, Any]:
        with self._lock:
            photos, measured = self._shown(settings)
            listed, version, inputs = self._photos(), self.version, self.inputs
            dark = (
                without_dark(self.measured[settings.stabilize.enabled], settings)[1]
                if measured
                else []
            )
        gaps = find_gaps(photos, settings)
        pace = find_pace(len(photos), gaps, settings.video)
        videos = plan_all(len(photos), gaps, pace, settings)
        frames = [f for video in videos for f in video]
        shown: dict[int, int] = {}
        for i, f in enumerate(frames):
            # Also the photos that are blended or skipped during this frame
            for photo in range(len(shown), max(f.photo, f.until) + 1):
                shown[photo] = i
        return {
            "version": version,
            "measured": measured is not None,
            "inputs": [str(p) for p in inputs],
            "names": [p.name for p in photos],
            "times": [p.time.astimezone(settings.zone).strftime("%Y-%m-%dT%H:%M:%S")
                      for p in photos],
            "temp": [p.temp for p in photos],
            "rh": [p.rh for p in photos],
            "gaps": [
                {"after": g.after, "seconds": g.seconds, "missing": g.missing,
                 "name": g.name, "use": g.choice.use}
                for g in gaps
            ],
            # The frame of the video where each photo is first seen, counted through all videos.
            "starts": [shown[i] for i in range(len(photos))],
            "frames": len(frames),
            "videos": len(videos),
            "fps": pace.fps,
            "photosPerFrame": pace.step,
            "unaligned": [i for i, s in enumerate(measured.shots) if not s.aligned]
            if measured else [],
            "moved": [i for i, (a, b) in enumerate(
                zip(measured.shots, measured.shots[1:], strict=False), 1)
                if a.segment != b.segment] if measured else [],
            "cloth": any(measured.cloths) if measured else None,
            "notes": _notes(listed, measured, dark),
        }  # fmt: skip

    def size(self, settings: Settings) -> tuple[int, int] | None:
        """Width and height of the video, known after measuring."""
        with self._lock:
            measured = self._shown(settings)[1]
        return video_size(measured, settings) if measured else None

    def frame(self, version: int, index: int, settings: Settings, side: int, plain: bool) -> bytes:
        """One frame as a JPEG, without the overlay. `plain` leaves the look of the photo."""
        side = max(16, min(side, settings.video.max_side))
        settings = replace(settings, overlay=(), video=replace(settings.video, max_side=side))
        if plain:
            settings = replace(
                settings,
                brightness=replace(settings.brightness, enabled=False),
                noise=replace(settings.noise, enabled=False),
                shadows=replace(settings.shadows, enabled=False),
            )
        with self._lock:
            if version != self.version:
                raise Outdated("The photos have changed.")
            photos, measured = self._shown(settings)
            if not 0 <= index < len(photos):
                raise SproutreelError("There is no such photo.")
            renderer = self._renderer(settings) if measured else None
        if renderer:
            image = renderer.picture(index, self.workers or default_workers())
        else:
            image = _quick_look(photos[index].file.read(), side)
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()

    def _renderer(self, settings: Settings) -> Renderer:
        basis = (settings.video.max_side, settings.stabilize, settings.brightness)
        key = (*basis, settings.noise, settings.shadows)
        if key not in self._renderers:
            like = next(
                (r for k, r in reversed(self._renderers.items()) if k[: len(basis)] == basis), None
            )
            measured = self.measured[settings.stabilize.enabled]
            self._renderers[key] = Renderer(self._photos(), measured, settings, like)
            while len(self._renderers) > 3:
                self._renderers.popitem(last=False)
        self._renderers.move_to_end(key)
        return self._renderers[key]

    def overlay(
        self, version: int, index: int, settings: Settings, width: int, height: int
    ) -> list[dict[str, Any] | None]:
        """Picture and box of every overlay element, for a frame of the given size."""
        width, height = (max(16, min(side, 16384)) for side in (width, height))
        with self._lock:
            if version != self.version:
                raise Outdated("The photos have changed.")
            photos, _ = self._shown(settings)
        if not 0 <= index < len(photos):
            raise SproutreelError("There is no such photo.")
        overlay = Overlay(settings, width, height, photos[0].time, readings(photos))
        result = []
        for placed in overlay.tiles(photos[index]):
            if placed is None:
                result.append(None)
                continue
            tile, x, y = placed
            png = BytesIO()
            tile.save(png, "PNG", compress_level=1)
            data = base64.b64encode(png.getvalue()).decode()
            result.append(
                {
                    "x": x / width,
                    "y": y / height,
                    "w": tile.width / width,
                    "h": tile.height / height,
                    "png": f"data:image/png;base64,{data}",
                }
            )
        return result


def _quick_look(data: bytes, side: int) -> np.ndarray:
    """The photo as it is, for the time until it has been measured."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if image is None:
        raise SproutreelError("This photo is damaged and will be left out.")
    scale = min(1, side / max(image.shape))
    size = [max(1, round(length * scale)) for length in image.shape[1::-1]]
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _notes(
    listed: PhotoList, measured: Measurement | None, dark: list[str]
) -> list[dict[str, Any]]:
    notes = [
        ("Damaged photos, left out", measured.unreadable if measured else []),
        ("Almost black, left out", dark),
        ("Damaged or incomplete chunks, used as far as readable", listed.damaged_chunks),
        ("In the manifest, but there is no such photo", listed.missing),
        ("Not in the manifest, placed by their own time", listed.extras),
        ("Found more than once, used once", listed.duplicates),
        ("Manifest lines ignored", listed.bad_lines),
    ]
    return [{"title": t, "count": len(n), "names": n[:50]} for t, n in notes if n]


def _report(summary: Summary) -> dict[str, Any]:
    plan = summary.plan
    return {
        "path": "\n".join(map(str, summary.videos)),
        "frames": summary.frames,
        "seconds": summary.frames / summary.pace.fps,
        "width": plan.width,
        "height": plan.height,
        "bytes": sum(p.stat().st_size for p in summary.videos),
        "kept": plan.kept,
        "filledEdges": len(plan.filled_edges),
        "unaligned": len(summary.unaligned),
        "dark": len(summary.dark),
        "rebuilt": summary.rebuilt,
    }


# --- Settings as data for the page ---


def schema() -> dict[str, Any]:
    """Every setting with its type, default and limits. The page builds its controls from it."""

    def describe(cls: type) -> list[dict[str, Any]]:
        hints = get_type_hints(cls)
        default = cls()
        return [
            {
                "name": f.name,
                "type": hints[f.name].__name__,
                "default": getattr(default, f.name),
                **{k: list(v) for k, v in f.metadata.items() if k in ("range", "choice")},
            }
            for f in fields(cls)
        ]

    hints = get_type_hints(Settings)
    sections = [f.name for f in fields(Settings) if is_dataclass(hints[f.name])]
    return {
        "sections": {name: describe(hints[name]) for name in sections},
        "gap": describe(GapChoice),
        "widget": describe(Widget),
    }


# --- Files ---


def browse(path: Path, kind: str) -> dict[str, Any]:
    """Folders, and the files that matter for `kind`: photos, settings or video."""
    path = path.expanduser().absolute()
    if not path.is_dir():
        raise SproutreelError(f"Folder not found: {path}")
    folders, files, photos = [], [], 0
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.name.startswith("."):
                continue
            suffix = Path(entry.name).suffix.lower()
            try:
                if entry.is_dir():
                    folders.append(entry.name)
                elif kind == "photos" and suffix in IMAGE_SUFFIXES:
                    photos += 1
                elif (
                    (kind == "photos" and is_chunk(Path(entry.name)))
                    or (kind == "settings" and suffix == ".toml")
                    or (kind == "video" and suffix == ".mp4")
                ):
                    files.append({"name": entry.name, "bytes": entry.stat().st_size})
            except OSError:
                continue
    parents = [path, *path.parents][::-1]
    return {
        "path": str(path),
        "parents": [{"name": p.name or str(p), "path": str(p)} for p in parents],
        "places": _places(),
        "folders": sorted(folders, key=str.casefold),
        "files": sorted(files, key=lambda f: f["name"].casefold()),
        "photos": photos,
    }


def _places() -> list[dict[str, str]]:
    home = Path.home()
    places = [("Home", home)]
    places += [(n, home / n) for n in ("Desktop", "Documents", "Pictures", "Movies", "Videos")]
    user = os.environ.get("USER", "")
    for mounts in (Path("/Volumes"), Path("/media") / user, Path("/run/media") / user):
        with suppress(OSError):
            places += [(p.name, p) for p in sorted(mounts.iterdir()) if not p.is_symlink()]
    return [{"name": name, "path": str(p)} for name, p in places if p.is_dir()]


# --- What was open last time ---


def _config_file(name: str) -> Path:
    if custom := os.environ.get("SPROUTREEL_CONFIG"):
        folder = Path(custom)
    elif sys.platform == "darwin":
        folder = Path.home() / "Library" / "Application Support" / "sproutreel"
    else:
        folder = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "sproutreel"
    return folder / name


def _save(name: str, data: dict[str, Any]) -> None:
    path = _config_file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.partial")
    partial.write_text(json.dumps(data), encoding="utf-8")
    partial.replace(path)


def remember(data: dict[str, Any]) -> None:
    _save("gui.json", data)


def recall() -> dict[str, Any] | None:
    """The last session, or None if there is none or its settings no longer fit."""
    try:
        data = json.loads(_config_file("gui.json").read_text(encoding="utf-8"))
        # Settings that are new since then get their defaults.
        data["settings"] = asdict(settings_from(data["settings"]))
        return data
    except (OSError, ValueError, KeyError, TypeError, SproutreelError):
        return None


def save_look(theme: str, panel: int) -> None:
    """How the page itself looks. The browser forgets it, as the address changes every time."""
    _save("look.json", {"theme": theme, "panel": panel})


def load_look() -> dict[str, Any]:
    look = {"theme": "dark", "panel": 0}  # 0: the usual width
    with suppress(OSError, ValueError, KeyError, TypeError):
        saved = json.loads(_config_file("look.json").read_text(encoding="utf-8"))
        look = {
            "theme": "light" if saved["theme"] == "light" else "dark",
            "panel": int(saved["panel"]),
        }
    return look
