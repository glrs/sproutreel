"""Collects the licences of everything inside the packaged program."""

import shutil
import subprocess
import sys
import sysconfig
from importlib.metadata import distribution
from pathlib import Path

import imageio_ffmpeg

HERE = Path(__file__).parent
MAC = sys.platform == "darwin"
PACKAGES = ["sproutreel", "imageio-ffmpeg", "numpy", "opencv-python-headless", "pillow"]
PACKAGES += ["pyinstaller"] + (["pyobjc-framework-Cocoa"] if MAC else [])
BUILDER = "https://www.osxexperts.net" if MAC else "https://github.com/BtbN/FFmpeg-Builds"

NOTICE = """\
Sproutreel is under the MIT license. The packaged program also contains the parts named by the
folders here, each under its own license.

ffmpeg
------
Sproutreel starts ffmpeg as a separate program. This build of ffmpeg, with x264 and other
libraries inside, is under the GNU General Public License: its license statement is below, and
the text is in GPL-3.txt. You may use, share and change it under those terms.

Built by:          {builder}
Taken from:        https://pypi.org/project/imageio-ffmpeg/{wrapper}/
Source of ffmpeg:  https://ffmpeg.org/download.html, https://git.ffmpeg.org/ffmpeg.git
Source of x264:    https://code.videolan.org/videolan/x264

{version}

{license}
"""


def _ffmpeg(option: str) -> str:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", option]
    run = subprocess.run(command, capture_output=True, text=True, check=True)
    return run.stdout.strip() or run.stderr.strip()


def collect(target: Path) -> None:
    """Fill the folder. A part without any license text is an error."""
    shutil.rmtree(target, ignore_errors=True)
    for name in PACKAGES:
        found = 0
        for file in distribution(name).files or []:
            if file.name.upper().startswith(("LICEN", "COPYING")) and ".dist-info" in str(file):
                inside = file.parts[1:]  # without the .dist-info folder
                copy = target.joinpath(name, *(p for p in inside if p != "licenses"))
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file.locate(), copy)
                found += 1
        if not found:
            raise SystemExit(f"No license text found for {name}")
    (target / "python").mkdir()
    shutil.copyfile(Path(sysconfig.get_path("stdlib"), "LICENSE.txt"), target / "python/LICENSE")
    shutil.copyfile(HERE / "GPL-3.txt", target / "GPL-3.txt")
    if MAC:  # its package leaves the text out
        (target / "pyobjc-core").mkdir()
        shutil.copyfile(HERE / "pyobjc-core-LICENSE.txt", target / "pyobjc-core/LICENSE")
    text = NOTICE.format(
        builder=BUILDER,
        wrapper=distribution("imageio-ffmpeg").version,
        version=_ffmpeg("-version"),
        license=_ffmpeg("-L"),
    )
    (target / "NOTICE.txt").write_text(text, encoding="utf-8")
