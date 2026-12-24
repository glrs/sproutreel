"""The sproutreel command."""

from __future__ import annotations

import argparse
import sys
from importlib import metadata, resources
from pathlib import Path

from .errors import SproutreelError
from .make import Summary, make_video
from .settings import Settings, load_settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sproutreel", description="Turns timelapse photos of plants into a video."
    )
    parser.add_argument("--version", action="version", version=_version())
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    make = commands.add_parser("make", help="make a video from a folder of photos")
    make.add_argument("photos", type=Path, help="folder with the photos")
    make.add_argument("-o", "--output", type=Path, required=True, help="the video, ending in .mp4")
    make.add_argument("-s", "--settings", type=Path, help="settings file (TOML)")
    make.add_argument(
        "--manifest", type=Path, help="manifest file (JSON Lines); default: those in the folder"
    )
    make.add_argument("--no-cache", action="store_true", help="measure all photos again")
    make.add_argument("--workers", type=int, help="photos to process at once; fewer saves memory")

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
        f"Saved {summary.output}: {summary.frames} frames, "
        f"{summary.frames / summary.fps:.1f} s, {plan.width}x{plan.height}"
    )
    if plan.kept < 0.9995:
        print(f"Cropped to {plan.kept:.1%} of the photo's width to hide the camera shake")
    if settings.shadows.enabled and not any(summary.measured.cloths):
        print("No dark cloth found, so the background was left as it is")
    _list("Manifest lines ignored", listed.bad_lines)
    _list("In the manifest but not in the folder", listed.missing)
    _list("More than once in the manifest, used once", listed.duplicates)
    _list("Not in the manifest, placed by their own time", listed.extras)
    _list("Damaged photos, left out", summary.measured.unreadable)
    _list("Could not be aligned, position estimated", summary.unaligned)
    _list("Moved too far for the crop, edges filled", plan.filled_edges)
    _list("Camera moved before", summary.camera_moves)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "settings":
        example = resources.files("sproutreel").joinpath("example.toml")
        print(example.read_text(encoding="utf-8"), end="")
        return 0
    if args.workers is not None and args.workers < 1:
        print("Error: --workers must be at least 1", file=sys.stderr)
        return 2
    try:
        settings = load_settings(args.settings) if args.settings else Settings()
        summary = make_video(
            args.photos,
            args.output,
            settings,
            manifest=args.manifest,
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
