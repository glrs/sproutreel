"""The sproutreel command."""

from __future__ import annotations

import argparse
import sys
from importlib import metadata, resources
from pathlib import Path

from .errors import SproutreelError
from .make import Summary, make_video
from .manifest import Range
from .settings import Settings, load_settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sproutreel", description="Turns timelapse photos of plants into a video."
    )
    parser.add_argument("--version", action="version", version=_version())
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    make = commands.add_parser("make", help="make a video from photos or chunks of photos")
    make.add_argument(
        "photos",
        type=Path,
        nargs="+",
        help="folder with photos or packed chunks (.tar.gz), or the chunks themselves",
    )
    make.add_argument("-o", "--output", type=Path, required=True, help="the video, ending in .mp4")
    make.add_argument("-s", "--settings", type=Path, help="settings file (TOML)")
    make.add_argument(
        "--from",
        dest="start",
        metavar="START",
        help="start at this chunk (its file name), date (2026-02-02) or time (2026-02-02T13:15)",
    )
    make.add_argument(
        "--to", dest="end", metavar="END", help="end with this chunk, date or time, included"
    )
    make.add_argument(
        "--manifest",
        type=Path,
        help="manifest (JSON Lines); default: those with the photos",
    )
    make.add_argument("--no-cache", action="store_true", help="measure all photos again")
    make.add_argument("--workers", type=int, help="photos to process at once; fewer saves memory")

    gui = commands.add_parser("gui", help="adjust the picture and overlay in your browser")
    gui.add_argument("photos", type=Path, nargs="*", help="photos or chunks to open, as for make")
    gui.add_argument("-s", "--settings", type=Path, help="settings file (TOML) to start with")
    gui.add_argument("--from", dest="start", metavar="START", help="as for make")
    gui.add_argument("--to", dest="end", metavar="END", help="as for make")
    gui.add_argument("--port", type=int, default=0, help="port to use; default: any free one")
    gui.add_argument("--no-browser", action="store_true", help="only print the address")
    gui.add_argument("--workers", type=int, help="photos to process at once; fewer saves memory")

    commands.add_parser("settings", help="print an example settings file with all defaults")
    return parser


def _version() -> str:
    try:
        return metadata.version("sproutreel")
    except metadata.PackageNotFoundError:
        return "unknown"


class _Progress:
    def __init__(self) -> None:
        self.live = sys.stderr.isatty()

    def __call__(self, step: str, done: int, total: int) -> None:
        if self.live:
            end = "\n" if done == total else ""
            print(f"\r{step}: {done}/{total}", end=end, file=sys.stderr, flush=True)
        elif done == total:
            print(f"{step}: {total}", file=sys.stderr)


def _list(title: str, names: list[str]) -> None:
    if names:
        more = f" and {len(names) - 10} more" if len(names) > 10 else ""
        print(f"{title} ({len(names)}): {', '.join(names[:10])}{more}")


def _report(summary: Summary, settings: Settings) -> None:
    plan, listed = summary.plan, summary.listed
    print(
        f"Saved {', '.join(map(str, summary.videos))}: {summary.frames} frames, "
        f"{summary.frames / summary.pace.fps:.1f} s, {plan.width}x{plan.height}"
    )
    if summary.pace.step > 1:
        how = "blended into" if settings.video.extra_photos == "blend" else "for"
        rest = "" if settings.video.extra_photos == "blend" else ", of which one is shown"
        print(f"About {summary.pace.step:.3g} photos {how} each frame{rest}")
    if listed.chunks:
        first, last = listed.chunks[0], listed.chunks[-1]
        span = first if first == last else f"{first} to {last}"
        print(f"Used {len(listed.chunks)} chunk{'s' * (first != last)}: {span}")
    if plan.kept < 0.9995:
        print(f"Cropped to {plan.kept:.1%} of the photo's width to hide the camera shake")
    if settings.shadows.enabled and not any(summary.measured.cloths):
        print("No dark background found, so it was left as it is")
    _list("Manifest lines ignored", listed.bad_lines)
    _list("In the manifest, but there is no such photo", listed.missing)
    _list("Found more than once, used once", listed.duplicates)
    _list("Not in the manifest, placed by their own time", listed.extras)
    _list("Damaged or incomplete chunks, used as far as readable", listed.damaged_chunks)
    _list("Damaged photos, left out", summary.measured.unreadable)
    _list("Almost black, left out", summary.dark)
    _list("Could not be aligned, position estimated", summary.unaligned)
    _list("Moved too far for the crop, edges filled", plan.filled_edges)
    _list("Camera moved before", summary.camera_moves)
    if summary.rebuilt:
        print(f"Pictures rebuilt to fill gaps: {summary.rebuilt}")
    jumps = [g for g in summary.gaps if g.choice.use != "fill"]
    _list(
        "Gaps, longest first, by the photo before them",
        [
            f"{g.name} (about {g.missing} missing, {g.choice.use})"
            for g in sorted(jumps, key=lambda g: -g.missing)
        ],
    )
    _list("In the settings, but there is no gap after", summary.unused_choices)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "settings":
        example = resources.files("sproutreel").joinpath("example.toml")
        print(example.read_text(encoding="utf-8"), end="")
        return 0
    if args.workers is not None and args.workers < 1:
        print("Error: --workers must be at least 1", file=sys.stderr)
        return 2
    if args.command == "gui":
        from .gui.server import run_gui

        try:
            span = Range(args.start, args.end)
            run_gui(
                args.photos, args.settings, span,
                port=args.port, show=not args.no_browser, workers=args.workers,
            )  # fmt: skip
        except (SproutreelError, OSError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        return 0
    try:
        settings = load_settings(args.settings) if args.settings else Settings()
        summary = make_video(
            args.photos,
            args.output,
            settings,
            manifest=args.manifest,
            span=Range(args.start, args.end),
            use_cache=not args.no_cache,
            workers=args.workers,
            progress=_Progress(),
        )
    except (SproutreelError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. No video was saved.", file=sys.stderr)
        return 130
    _report(summary, settings)
    return 0
