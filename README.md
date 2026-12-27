<img src="packaging/icon.png" alt="" width="128">

# Sproutreel

Turns timelapse photos, such as of a growing plant, into a video. It removes camera shake, flicker and grain,
turns a dark background fully black, and can draw the day, time, temperature and
humidity onto the picture.

Runs on Apple silicon Macs and Linux. ffmpeg is included.

## Install

Download the program for your system. It needs nothing else.

- [Sproutreel for Mac](https://github.com/glrs/sproutreel/releases/latest/download/Sproutreel-mac.dmg) (Apple silicon, macOS 15 or newer)
- [Sproutreel for Linux](https://github.com/glrs/sproutreel/releases/latest/download/sproutreel-linux-x86_64.tar.gz) (Intel or AMD, glibc 2.35 or newer, such as Ubuntu 22.04)

**Mac:** open `Sproutreel-mac.dmg` and drag Sproutreel to Applications.
Opening it shows its page in your browser; click its Dock icon to get the page back. The app is
not registered with Apple, so macOS blocks it the first time. Close that message, go to
System Settings > Privacy & Security, scroll down and click **Open Anyway**.

To also use the `sproutreel` command in the terminal:

```bash
sudo mkdir -p /usr/local/bin
sudo ln -s /Applications/Sproutreel.app/Contents/MacOS/sproutreel /usr/local/bin/sproutreel
```

**Linux:** unpack
`sproutreel-linux-x86_64.tar.gz` and run the `sproutreel` file in it. Without a command it opens
the page in your browser. It takes a few seconds to start, because it first unpacks itself.

**With Python** 3.11 or newer: `pip install git+https://github.com/glrs/sproutreel`

## Use

```bash
sproutreel make PHOTOS -o video.mp4
```

`PHOTOS` is a folder with JPEG, PNG, TIFF, BMP or WebP photos. The command ends with a summary
that names every photo that was left out or could not be handled normally.

### Packed chunks

The folder can also hold packed chunks (`.tar.gz`, `.tgz` or `.tar`) with photos and their
manifest. They are read as they are: nothing is unpacked to disk, and it does not matter in
which folders the photos are inside the chunk. All chunks in the folder become one video, so
keep one folder per project. Overlapping chunks are fine; each photo is used once.

To use only a part, name the first and last chunk, date or time. Both are included, and either
can be left out:

```bash
sproutreel make CHUNKS -o video.mp4 --from 2026-02-02 --to 2026-02-04T19:50
sproutreel make CHUNKS -o video.mp4 --from chunk_a.tar.gz --to chunk_f.tar.gz
sproutreel make chunk_a.tar.gz chunk_c.tar.gz -o video.mp4
```

### In the browser

```bash
sproutreel gui            # then choose the photos there
sproutreel gui PHOTOS     # or name them here; --from, --to and --settings work as for make
```

This opens a page in your browser where you see any photo as it will look in the video, adjust the
picture, drag the overlay into place, play a few seconds, and make the video. Everything runs on
your computer, and no other computer can open the page. Settings can be saved to a file for
`sproutreel make`, and loaded from one. The Quit button ends Sproutreel, and so does Ctrl-C in the
terminal.

The original photos are only read. If they are on a separate drive, such as a USB stick, the page
refuses to save anything on that drive.

### Settings

To change anything, write the example settings to a file, edit it, and use it:

```bash
sproutreel settings > settings.toml
sproutreel make PHOTOS -o video.mp4 --settings settings.toml
```

The file explains every setting and has examples for the overlay.

### Speed

At speed 1, 30 photos go by in a second and each is one frame of the video. `speed = 2` is twice as
fast. Or give the seconds that the whole video should take, and the speed follows from it:

```toml
[video]
speed = 2
# length = 40           # instead of speed; includes the pauses of fades at gaps
fps = 30                # the most frames per second
extra_photos = "blend"  # or "skip"
```

`fps` does not change the speed. It decides how smooth a fast video is: at speed 2, 60 frames per
second still show every photo, while 30 have room for only half of them. Then neighbouring photos
are blended, which looks smooth but makes fast movement softer, or some are skipped, which stays
sharp but is choppier. With fewer than `fps` photos per second, the video gets one frame per photo.

A settings file with `fps` but neither `speed` nor `length` works as it did before there was a
speed: every photo is one frame, so `fps` decides the speed.

### Resolution

`max_side` is the longest side of the video in pixels: 3840 for 4K, 2560 for 1440p, 1920 for 1080p
and 1280 for 720p. The other side follows from the shape of the photos, so photos with the shape
3:2 give 1920 × 1280 rather than 1920 × 1080. Photos are never enlarged.

### Missing photos

The summary lists the gaps in the timelapse. By default the video goes on with the next photo.
The settings, or the Video tab of the GUI, offer more:

- **Rebuild missing pictures** (`fill_up_to`). Each one is made from the photos on both sides, by
  following how everything moved between them. This runs on your computer and uses no AI model.
  It suits single missing photos and works up to about 5 in a row; from about 10, leaves can look
  doubled. Rebuilt pictures show the last known temperature and humidity.
- **Hide a long gap** with a cut to a close-up, a fade through black, or a dissolve.
- **End the video at the gap and start another.** The files are named `video-1.mp4`,
  `video-2.mp4` and so on.

`[gaps]` sets what happens in general, and `[[gap]]` decides for one gap:

```toml
[gaps]
fill_up_to = 5
long = "fade"

[[gap]]
after = "photo.jpg"    # the last photo before the gap
use = "closeup"
x = 0.35
y = 0.6
```

## Photo order, temperature and humidity

Put a manifest next to the photos: `manifest.jsonl`, or any other `.jsonl` files, which are
combined. Each line describes one photo:

```json
{"file": "a.jpg", "ts": "2025-09-20T23:53:59.817Z", "temp": 27.2, "rh": 63}
```

Photos are ordered by `ts`. A photo without it is placed by the time in its file name, then by
the time the camera stored, then by its file date.

## Backgrounds

Only a dark background, such as black cloth, is changed: it becomes fully black. It may have a
dark color, such as navy. White, bright and strongly lit backgrounds are recognized as not dark
and stay as they are. Everything else works the same with any background.

## How it works

1. **Measure.** Every photo is read as a small copy. Shake is measured against one reference
   photo, ignoring the area where the subject moves. Brightness is measured on what stays still.
   The timelapse as a whole shows where the bare background is. Results are cached and reused only
   while the photos stay the same.
2. **Render.** Crop, brightness and background are decided for the whole video. Each photo is
   then processed once at full quality, averaged with its neighbours where nothing moves to
   reduce grain, and streamed to ffmpeg. The video is always rendered again, so changed
   settings always count.

A finished video replaces an existing one only if it holds exactly the frames that were
planned: one per photo, unless the speed needs fewer, plus those for gaps. Photos that are damaged or almost black are left out
and named in the summary.

If memory is short, use `--workers 2` or a smaller `max_side` in the settings.

## Development

```bash
uv venv && uv pip install -e . --group dev
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

To build the ready program for the system you are on, into `dist/`:

```bash
uv pip install . --group package
packaging/build_ffmpeg.sh
.venv/bin/pyinstaller --noconfirm packaging/sproutreel.spec
.venv/bin/python packaging/smoke_test.py dist/sproutreel   # or the program inside the app
```

GitHub builds and tests both programs when a pull request changes the packaging. When a release
is published on GitHub, it builds them again and adds them to the release a few minutes later.

The code before the rewrite is under the tag `legacy-tlpx`.

## License

MIT. The bundled font, DejaVu Sans, has [its own license](src/sproutreel/fonts/LICENSE_DEJAVU).
The ready programs contain ffmpeg with x264, which is under the GPL, and other libraries. Their licenses are
in a `licenses` folder: next to the Linux program, and inside the Mac app under
`Contents/Resources`. ffmpeg's source is attached to each release. With Python, the `imageio-ffmpeg` package supplies another ffmpeg build under the GPL.
