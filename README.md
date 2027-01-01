<img src="packaging/icon.png" alt="" width="128">

# Sproutreel

Turns timelapse photos, such as of a growing plant, into a video. It removes camera shake, flicker
and grain, turns a dark background fully black, and can draw the day, time, temperature and
humidity onto the picture.

![Sproutreel with a timelapse of seedlings open: the picture on the left, the settings on the right](docs/app.jpg)

## Install

- **[Download for Mac](https://github.com/glrs/sproutreel/releases/latest/download/Sproutreel-mac.dmg)**
  (Apple silicon, macOS 15 or newer). Open the file and drag Sproutreel to Applications. The app is
  not registered with Apple, so macOS blocks it the first time. Close that message, go to
  System Settings > Privacy & Security, scroll down and click **Open Anyway**.
- **[Download for Linux](https://github.com/glrs/sproutreel/releases/latest/download/sproutreel-linux-x86_64.tar.gz)**
  (Intel or AMD, glibc 2.35 or newer, such as Ubuntu 22.04). Unpack the file and run `sproutreel`.
  It takes a few seconds to start.

Nothing else is needed; ffmpeg is included.

## Make a video

1. **Open Sproutreel.** It appears in your browser, but everything runs on your computer and no
   other computer can open it.
2. **Click "Open photos…"** and choose a folder with JPEG, PNG, TIFF, BMP or WebP photos. They can
   also be packed in a series of `.tar.gz` files.
3. **Adjust what you like.** The preview shows your changes right away, and can play a few seconds.
   - *Picture*: camera shake, flicker, grain and the dark background.
   - *Overlay*: text and gauges, which you drag into place.
   - *Video*: speed or length, resolution, and what to show where photos are missing.
4. **Click "Make video…"**

Your photos are only read, never changed. If they are on a separate drive, such as a USB stick,
Sproutreel does not save anything on that drive, so choose another place for the video.

## Good to know

- **Missing photos:** by default the video goes on with the next photo. Sproutreel can also rebuild
  missing pictures from the photos on both sides, without an AI model. That suits up to about 5 in
  a row; from about 10, the subject can look doubled. Long gaps can be hidden with a close-up, a fade or
  a dissolve, or split the video in two.
- **Backgrounds:** only a dark one, such as black or navy cloth, is changed. White, bright and
  strongly lit backgrounds stay as they are.
- **Order, temperature and humidity** come from a manifest next to the photos: `manifest.jsonl`, or
  any other `.jsonl` files, with one line for each photo. Without a `ts`, a photo is placed by the
  time in its file name, then by the time the camera stored, then by its file date.

  ```json
  {"file": "a.jpg", "ts": "2025-09-20T23:53:59.817Z", "temp": 27.2, "rh": 63}
  ```
- **Packed photos** (`.tar.gz`, `.tgz` or `.tar`, with or without a manifest) are read without
  unpacking them to disk. All files in a folder become one video, so keep one folder per project.
  If the same photo is in two files, it is used once.

## From the command line

Everything also works without the visual interface:

```bash
sproutreel make PHOTOS -o video.mp4
sproutreel make PHOTOS -o video.mp4 --from 2026-02-02 --to 2026-02-04T19:50   # or names of packed files
sproutreel settings > settings.toml      # an example file that explains every setting
sproutreel make PHOTOS -o video.mp4 --settings settings.toml
sproutreel gui PHOTOS                    # open the visual interface with these photos
```

The visual interface can save and load the same settings files. `make` ends with a summary that names the gaps
and every photo that was left out. If memory is short, use `--workers 2` or a smaller `max_side`
in the settings. In a file with `fps` but neither `speed` nor `length`, `fps` decides the speed.

On a Mac, the command is inside the app. This makes it available in the terminal:

```bash
sudo mkdir -p /usr/local/bin
sudo ln -s /Applications/Sproutreel.app/Contents/MacOS/sproutreel /usr/local/bin/sproutreel
```

With Python 3.11 or newer, you can instead use `pip install git+https://github.com/glrs/sproutreel`.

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
planned: one per photo, unless the speed needs fewer, plus those for gaps. Photos that are damaged
or almost black are left out and named in the summary.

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
