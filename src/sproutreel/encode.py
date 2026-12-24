"""Streams frames to ffmpeg and checks that every one of them arrived in the video."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .errors import SproutreelError
from .settings import Video


def _ffmpeg() -> str:
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError as e:
        raise SproutreelError(f"ffmpeg is not available: {e}") from e


def count_frames(path: Path) -> int:
    """Number of video frames stored in a file."""
    run = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path)]
        + ["-map", "0:v:0", "-c", "copy", "-progress", "pipe:1", "-f", "null", "-"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    counts = re.findall(r"^frame=\s*(\d+)", run.stdout, re.MULTILINE)
    if run.returncode or not counts:
        raise SproutreelError(f"Cannot read back the video {path}:\n{run.stderr[-1000:]}")
    return int(counts[-1])


class VideoWriter:
    """Writes 8-bit BGR frames, in the order given, to an H.264 MP4.

    The video is built under a temporary name. It replaces `path` only when the `with` block
    ends without an error and the finished file holds exactly the frames that were written.
    """

    def __init__(self, path: Path, width: int, height: int, video: Video):
        self.path = path
        self.shape = (height, width, 3)
        self.written = 0
        self._partial = path.with_name(f".{path.stem}.{os.getpid()}.partial.mp4")
        self._command = [
            *(_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"),
            *("-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}"),
            *("-framerate", f"{video.fps:g}", "-i", "pipe:0"),
            *("-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"),
            *("-c:v", "libx264", "-preset", video.preset, "-crf", str(video.crf)),
            # Each frame waiting inside the encoder takes memory. Looking 15 ahead is enough.
            *("-rc-lookahead", "15"),
            *("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"),
            *("-color_range", "tv", "-movflags", "+faststart", str(self._partial)),
        ]

    def __enter__(self) -> VideoWriter:
        # A file, not a pipe: a full pipe that nobody reads would stop ffmpeg.
        self._log = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(
                self._command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log
            )
        except BaseException:
            self._log.close()
            raise
        return self

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"expected a uint8 frame of {self.shape}, got {frame.shape}")
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).data)
        except BrokenPipeError:
            self._process.wait()
            raise self._failure() from None
        self.written += 1

    def _failure(self) -> SproutreelError:
        self._log.seek(0)
        text = self._log.read().decode(errors="replace").strip()
        return SproutreelError(f"ffmpeg stopped with an error:\n{text[-2000:]}")

    def __exit__(self, kind: type | None, *_: object) -> None:
        try:
            if kind is not None:
                self._process.kill()
            try:
                self._process.stdin.close()
            except BrokenPipeError:
                pass
            code = self._process.wait()
            if kind is not None:
                return
            if code:
                raise self._failure()
            stored = count_frames(self._partial)
            if stored != self.written:
                raise SproutreelError(
                    f"The video has {stored} frames instead of {self.written}. It was not saved."
                )
            os.replace(self._partial, self.path)
        finally:
            self._log.close()
            self._partial.unlink(missing_ok=True)
