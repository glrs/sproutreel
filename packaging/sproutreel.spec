# Builds Sproutreel.app on a Mac, and the single file `sproutreel` on Linux.
# Run from the main folder: pyinstaller --noconfirm packaging/sproutreel.spec
import sys
from importlib.metadata import distribution, version
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

sys.path.insert(0, SPECPATH)
from licenses import collect  # noqa: E402

MAC = sys.platform == "darwin"
LICENSES = Path(DISTPATH, "licenses")
collect(LICENSES)
FFMPEG = Path(SPECPATH).parent / "build/ffmpeg/ffmpeg"  # made by build_ffmpeg.sh
FOLDER_USE = "Sproutreel reads the photos you choose and saves videos where you tell it to."

parts = Analysis(
    ["launch.py"],
    pathex=[SPECPATH],
    binaries=[(str(FFMPEG), ".")],
    datas=collect_data_files("sproutreel") + copy_metadata("sproutreel")
    + [(str(LICENSES), "licenses")],
    excludes=["tkinter"] + ([] if MAC else ["mac_app"]),
)
# Leave out the large ffmpeg that comes with imageio-ffmpeg.
for kind in (parts.binaries, parts.datas):
    kind[:] = [entry for entry in kind if "imageio_ffmpeg/binaries/ffmpeg" not in entry[0]]
code = PYZ(parts.pure)


def oldest_macos() -> str:
    """The libraries differ in the oldest macOS they run on. The newest of these counts."""
    needed = [(15, 0)]  # what ffmpeg is built for
    for name in ("numpy", "opencv-python-headless", "pillow"):
        for line in distribution(name).read_text("WHEEL").splitlines():
            if line.startswith("Tag:") and "macosx_" in line:
                needed.append(tuple(map(int, line.split("macosx_")[1].split("_")[:2])))
    return "{}.{}".format(*max(needed))


if MAC:
    program = EXE(
        code, parts.scripts, exclude_binaries=True, name="sproutreel", console=False,
        target_arch="arm64",
    )
    BUNDLE(
        COLLECT(program, parts.binaries, parts.datas, name="sproutreel"),
        name="Sproutreel.app",
        icon="icon.png",
        bundle_identifier="io.github.glrs.sproutreel",
        version=version("sproutreel"),
        info_plist={
            "LSMinimumSystemVersion": oldest_macos(),
            "LSApplicationCategoryType": "public.app-category.video",
            # macOS shows this when it asks whether Sproutreel may read these places.
            "NSDesktopFolderUsageDescription": FOLDER_USE,
            "NSDocumentsFolderUsageDescription": FOLDER_USE,
            "NSDownloadsFolderUsageDescription": FOLDER_USE,
            "NSNetworkVolumesUsageDescription": FOLDER_USE,
            "NSRemovableVolumesUsageDescription": FOLDER_USE,
        },
    )
else:
    EXE(code, parts.scripts, parts.binaries, parts.datas, name="sproutreel", console=True)
