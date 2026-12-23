"""Video encoding and output generation."""

import functools
import json
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from . import io


@functools.lru_cache(maxsize=1)
def _ffmpeg_encoders() -> str:
    """Return ffmpeg encoders listing or empty string if unavailable (cached)."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout
    except Exception:
        return ""


class VideoEncoder:
    """Handles video encoding using ffmpeg."""

    def __init__(self, config: dict):
        self.config = config
        self.codec = config.get("codec", "h264")
        self.crf = config.get("crf", 23)
        self.preset = config.get("preset", "medium")
        self.fps = config.get("fps", 30.0)
        self.output_path = config.get("output_path")

        # Validate ffmpeg availability
        if not self._check_ffmpeg():
            sys_hint = (
                "brew install ffmpeg"
                if platform.system() == "Darwin"
                else "sudo apt-get install ffmpeg"
            )
            print(
                "Warning: ffmpeg not found. Please install ffmpeg and ensure it's in PATH.\n"
                f"macOS: {sys_hint if platform.system()=='Darwin' else 'brew install ffmpeg'}\n"
                f"Ubuntu: {'sudo apt-get install ffmpeg'}"
            )
            raise RuntimeError("ffmpeg not found. See above for install instructions.")

    def _check_ffmpeg(self) -> bool:
        """Check if ffmpeg is available."""
        try:
            subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def select_encoder(self, prefer: str = "auto") -> list[str]:
        """Select hardware/software encoder flags with fallback."""
        encoders = _ffmpeg_encoders()
        prefer = (prefer or "auto").lower()
        bitrate = str(self.config.get("bitrate", "6M"))
        # macOS - VideoToolbox
        if (
            platform.system() == "Darwin"
            and ("h264_videotoolbox" in encoders)
            and (prefer in {"auto", "videotoolbox"})
        ):
            return ["-c:v", "h264_videotoolbox", "-b:v", bitrate]
        # Linux - v4l2m2m
        if (
            platform.system() == "Linux"
            and ("h264_v4l2m2m" in encoders)
            and (prefer in {"auto", "v4l2m2m"})
        ):
            return ["-c:v", "h264_v4l2m2m", "-b:v", bitrate]
        # Software fallback
        return ["-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf)]

    def _get_ffmpeg_args(self, input_spec: list[str], output_path: Path) -> list[str]:
        """Generate ffmpeg command arguments.

        input_spec is the list like ["-framerate", fps, "-i", pattern] or ["-f", "concat", "-safe", "0", "-i", filelist].
        """
        args = ["ffmpeg", "-y"]
        # Input spec (callers must include -framerate when needed)
        args.extend(input_spec)
        # Encoder selection
        args.extend(self.select_encoder(self.config.get("hardware", "auto")))
        # Optional scale
        scale = self.config.get("scale")
        if isinstance(scale, (list, tuple)) and len(scale) == 2:
            args.extend(["-vf", f"scale={int(scale[0])}:{int(scale[1])}"])
        # Pixel format
        args.extend(["-pix_fmt", "yuv420p"])
        # MP4 faststart
        if output_path.suffix.lower() == ".mp4":
            args.extend(["-movflags", "+faststart"])
            
        # Force MP4 format if output extension implies it (for temp files)
        if str(output_path).endswith((".mp4", ".mov", ".m4v")) or ".mp4" in str(output_path):
             args.extend(["-f", "mp4"])

        # Output path
        args.append(str(output_path))
        return args

    def _pattern_fast_path(self, input_dir: Path) -> Optional[str]:
        """Return %06d pattern path if present, else None."""
        frame_pattern = self.config.get("frame_pattern", "frame_%06d.png")
        # Check if any file matching prefix exists; we trust ffmpeg for gaps
        if "%06d" in frame_pattern:
            # Construct the pattern under input_dir
            pattern_path = input_dir / frame_pattern
            # Quick existence check: does at least one matching file exist?
            prefix = frame_pattern.split("%06d")[0]
            if any((input_dir / f).exists() for f in [f"{prefix}{i:06d}.png" for i in range(1, 3)]):
                return str(pattern_path)
        return None

    def encode_frames(self, frames: list[np.ndarray], output_path: Path) -> bool:
        """Encode frames to video file with atomic write."""
        if not frames:
            print("No frames to encode")
            return False

        tmp_out = output_path.with_suffix(output_path.suffix + ".tmp")
        if tmp_out.exists():
            tmp_out.unlink()

        # Create temporary directory for frames
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)

            # Save frames as temporary images
            for i, frame in enumerate(frames):
                frame_path = temp_dir / f"frame_{i:06d}.png"
                cv2.imwrite(str(frame_path), frame)

            # Fast path with pattern
            input_pattern = str(temp_dir / "frame_%06d.png")
            args = self._get_ffmpeg_args(
                ["-framerate", str(self.fps), "-i", input_pattern], tmp_out
            )

            try:
                print(f"Running ffmpeg: {' '.join(args)}")
                subprocess.run(args, capture_output=True, text=True, check=True)
                tmp_out.replace(output_path)
                print(f"Video encoding completed: {output_path}")
                return True
            except subprocess.CalledProcessError as e:
                print(f"ffmpeg encoding failed: {e}")
                print(f"ffmpeg stderr: {e.stderr}")
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)
                return False

    def encode_frame_sequence(self, input_dir: Path, output_path: Path) -> bool:
        """Encode a sequence of frame files to video with support for arbitrary filenames."""
        # Prefer a manifest.txt list if present (one path per line, relative or absolute)
        manifest_list = input_dir / "manifest.txt"
        frame_files = []
        if manifest_list.exists():
            try:
                with manifest_list.open("r", encoding="utf-8") as f:
                    lines = [ln.strip() for ln in f if ln.strip()]
                for p in lines:
                    pp = Path(p)
                    if not pp.is_absolute():
                        pp = input_dir / pp
                    if pp.exists():
                        frame_files.append(pp)
                    else:
                        print(f"Warning: listed frame does not exist and will be skipped: {pp}")
            except Exception as e:
                print(f"Failed reading manifest.txt, falling back to directory listing: {e}")
                frame_files = io.get_image_files(input_dir)
        else:
            frame_files = io.get_image_files(input_dir)

        if not frame_files:
            print(f"No frame files found in {input_dir}")
            return False

        tmp_out = output_path.with_suffix(output_path.suffix + ".tmp")
        if tmp_out.exists():
            tmp_out.unlink()

        # Try fast path if canonical pattern exists
        pattern = self._pattern_fast_path(input_dir)
        if pattern:
            args = self._get_ffmpeg_args(["-framerate", str(self.fps), "-i", pattern], tmp_out)
            try:
                print(f"Running ffmpeg: {' '.join(args)}")
                subprocess.run(args, capture_output=True, text=True, check=True)
                tmp_out.replace(output_path)
                print(f"Video encoding completed: {output_path}")
                return True
            except subprocess.CalledProcessError as e:
                print(f"ffmpeg encoding failed with pattern input, falling back to concat: {e}")
                print(f"ffmpeg stderr: {e.stderr}")
                # Continue to concat fallback

        # Fallback: concat demuxer with frames.txt
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir_path = Path(tmpdir)
                list_file = tmpdir_path / "frames.txt"
                with list_file.open("w", encoding="utf-8") as f:
                    for p in sorted(frame_files):
                        ap = str(p.resolve())
                        ap_escaped = ap.replace("'", "'\\''")
                        f.write(f"file '{ap_escaped}'\n")
                args = self._get_ffmpeg_args(
                    ["-f", "concat", "-safe", "0", "-i", str(list_file)], tmp_out
                )
                # For concat demuxer, set output frame rate
                try:
                    insert_pos = max(2, len(args) - 1)  # before output path
                    args.insert(insert_pos, str(self.fps))
                    args.insert(insert_pos, "-r")
                except Exception:
                    pass
                print(f"Running ffmpeg: {' '.join(args)}")
                subprocess.run(args, capture_output=True, text=True, check=True)
                tmp_out.replace(output_path)
                print(f"Video encoding completed: {output_path}")
                return True
        except subprocess.CalledProcessError as e:
            print(f"ffmpeg encoding failed: {e}")
            print(f"ffmpeg stderr: {e.stderr}")
        except Exception as e:
            print(f"Encoding failed: {e}")
        finally:
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)
        return False

    def create_preview_video(
        self, frames: list[np.ndarray], output_path: Path, max_frames: int = 100
    ) -> bool:
        """Create a preview video with limited frames."""
        if len(frames) > max_frames:
            step = max(1, len(frames) // max_frames)
            preview_frames = frames[::step][:max_frames]
        else:
            preview_frames = frames
        return self.encode_frames(preview_frames, output_path)


def encode_video_ffmpeg(input_dir: Path, output_path: Path, config: dict) -> bool:
    """Encode video using ffmpeg (simplified interface)."""
    encoder = VideoEncoder(config)
    return encoder.encode_frame_sequence(input_dir, output_path)


def create_video_from_frames(frames: list[np.ndarray], output_path: Path, config: dict) -> bool:
    """Create video from frame list."""
    encoder = VideoEncoder(config)
    return encoder.encode_frames(frames, output_path)


def get_video_info(video_path: Path) -> dict[str, Any]:
    """Get video file information using ffprobe."""
    try:
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, check=True)

        info = json.loads(result.stdout)

        # Extract relevant information
        video_info = {
            "path": str(video_path),
            "exists": video_path.exists(),
            "size_bytes": video_path.stat().st_size if video_path.exists() else 0,
        }

        if "format" in info:
            format_info = info["format"]
            video_info.update(
                {
                    "duration": float(format_info.get("duration", 0)),
                    "bitrate": int(format_info.get("bit_rate", 0)),
                    "format_name": format_info.get("format_name", "unknown"),
                }
            )

        if "streams" in info:
            video_streams = [s for s in info["streams"] if s.get("codec_type") == "video"]
            if video_streams:
                stream = video_streams[0]
                video_info.update(
                    {
                        "width": int(stream.get("width", 0)),
                        "height": int(stream.get("height", 0)),
                        "fps": eval(stream.get("r_frame_rate", "0/1")),
                        "codec": stream.get("codec_name", "unknown"),
                    }
                )

        return video_info

    except (subprocess.CalledProcessError, FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Failed to get video info: {e}")
        return {"path": str(video_path), "exists": video_path.exists(), "error": str(e)}


def process_frame_encode(frame: np.ndarray, config: dict) -> tuple[np.ndarray, dict[str, Any]]:
    """Process a single frame for encoding (no-op, just for consistency)."""
    # Encoding is done at the sequence level, not per frame
    return frame.copy(), {"encoding": "deferred"}


def batch_encode_frames(
    input_dir: Path,
    output_dir: Path,
    config: dict,
    frame_pattern: str = "frame_%06d.png",
) -> bool:
    """Batch encode multiple frame sequences."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all frame directories
    frame_dirs = []
    for item in input_dir.iterdir():
        if item.is_dir() and any(item.glob("*.png")):
            frame_dirs.append(item)

    if not frame_dirs:
        print(f"No frame directories found in {input_dir}")
        return False

    success_count = 0
    for frame_dir in frame_dirs:
        # Generate output filename
        output_filename = f"{frame_dir.name}.mp4"
        output_path = output_dir / output_filename

        print(f"Encoding {frame_dir.name}...")

        # Encode video
        if encode_video_ffmpeg(frame_dir, output_path, config):
            success_count += 1
            print(f"Successfully encoded: {output_filename}")
        else:
            print(f"Failed to encode: {frame_dir.name}")

    print(f"Batch encoding completed: {success_count}/{len(frame_dirs)} successful")
    return success_count > 0


def create_thumbnail_grid(
    frames: list[np.ndarray],
    grid_size: tuple[int, int] = (5, 5),
    thumbnail_size: tuple[int, int] = (200, 150),
) -> np.ndarray:
    """Create a thumbnail grid for preview."""
    rows, cols = grid_size
    max_frames = rows * cols

    if len(frames) > max_frames:
        # Sample frames evenly
        step = len(frames) // max_frames
        frames = frames[::step][:max_frames]

    # Create grid
    grid_height = rows * thumbnail_size[1]
    grid_width = cols * thumbnail_size[0]
    grid = np.zeros((grid_height, grid_width, 3), dtype=np.uint8)

    for i, frame in enumerate(frames):
        if i >= max_frames:
            break

        row = i // cols
        col = i % cols

        # Resize frame to thumbnail size
        thumbnail = cv2.resize(frame, thumbnail_size)

        # Place in grid
        y_start = row * thumbnail_size[1]
        y_end = y_start + thumbnail_size[1]
        x_start = col * thumbnail_size[0]
        x_end = x_start + thumbnail_size[0]

        grid[y_start:y_end, x_start:x_end] = thumbnail

    return grid
