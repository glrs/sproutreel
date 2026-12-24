# Builds Sproutreel.app on a Mac, and the single file `sproutreel` on Linux.
# Run from the main folder: pyinstaller --noconfirm packaging/sproutreel.spec
import sys
from importlib.metadata import version

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

MAC = sys.platform == "darwin"
FOLDER_USE = "Sproutreel reads the photos you choose and saves videos where you tell it to."

parts = Analysis(
    ["launch.py"],
    pathex=[SPECPATH],
    datas=collect_data_files("sproutreel") + copy_metadata("sproutreel"),
    excludes=["tkinter"] + ([] if MAC else ["mac_app"]),
)
code = PYZ(parts.pure)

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
            "LSMinimumSystemVersion": "14.0",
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
