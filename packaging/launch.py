"""Where the packaged program starts. Opened without a command, it shows the GUI."""

import os
import sys
from pathlib import Path


def main() -> int:
    # Our own small ffmpeg, made by build_ffmpeg.sh. imageio-ffmpeg uses what this names.
    os.environ["IMAGEIO_FFMPEG_EXE"] = str(Path(sys._MEIPASS, "ffmpeg"))
    if sys.platform.startswith("linux"):
        # PyInstaller and OpenCV point this at their own libraries. The browser must not load
        # those. OpenCV does it when it is first imported.
        import cv2  # noqa: F401

        original = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
        os.environ.pop("LD_LIBRARY_PATH", None)
        if original:
            os.environ["LD_LIBRARY_PATH"] = original
    if len(sys.argv) == 1 and sys.platform == "darwin":
        from mac_app import run_app

        run_app()
        return 0
    from sproutreel.cli import main as command

    return command(sys.argv[1:] or ["gui"])


sys.exit(main())
