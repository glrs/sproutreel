"""Collects the licences of everything inside the packaged program."""

import shutil
import subprocess
import sys
import sysconfig
from importlib.metadata import distribution
from pathlib import Path

HERE = Path(__file__).parent
MAC = sys.platform == "darwin"
PACKAGES = ["sproutreel", "imageio-ffmpeg", "numpy", "opencv-python-headless", "pillow"]
PACKAGES += ["pyinstaller"] + (["pyobjc-framework-Cocoa"] if MAC else [])
FFMPEG = HERE.parent / "build/ffmpeg"

NOTICE = """\
Sproutreel is under the MIT license. The packaged program also contains the parts named by the
folders here, each under its own license.

ffmpeg and x264
---------------
Sproutreel starts ffmpeg as a separate program. This ffmpeg was built by packaging/build_ffmpeg.sh
from unchanged source code, with x264 inside, and is under the GNU General Public License,
version 2 or later. The text is in ffmpeg/COPYING.GPLv2. You may use, share and change it under
those terms.

The exact source and the build script are in ffmpeg-source.tar.gz, next to this program at
https://github.com/glrs/sproutreel/releases/tag/v{version}

{ffmpeg}

OpenCV
------
OpenCV brings its own copy of ffmpeg's libraries, under the GNU Lesser General Public License.
See opencv-python-headless/LICENSE-3RD-PARTY.txt, and https://github.com/opencv/opencv-python for
how they are built.
"""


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
    shutil.copytree(FFMPEG / "licenses", target / "ffmpeg")
    if MAC:  # its package leaves the text out
        (target / "pyobjc-core").mkdir()
        shutil.copyfile(HERE / "pyobjc-core-LICENSE.txt", target / "pyobjc-core/LICENSE")
    ffmpeg = subprocess.run([FFMPEG / "ffmpeg", "-version"], capture_output=True, text=True)
    text = NOTICE.format(version=distribution("sproutreel").version, ffmpeg=ffmpeg.stdout.strip())
    (target / "NOTICE.txt").write_text(text, encoding="utf-8")
