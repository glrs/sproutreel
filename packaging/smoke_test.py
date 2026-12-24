"""Checks a packaged program from the outside: python packaging/smoke_test.py PROGRAM"""

import http.client
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

COUNT = 12


def make_photos(folder: Path) -> None:
    folder.mkdir()
    texture = np.random.default_rng(1).integers(60, 200, (60, 80, 3), np.uint8)
    for i in range(COUNT):
        photo = cv2.resize(texture, (960, 720), interpolation=cv2.INTER_CUBIC)
        cv2.circle(photo, (480, 360), 40 + 10 * i, (40, 160, 60), -1)
        path = folder / f"{i:02}.jpg"
        assert cv2.imwrite(str(path), photo)
        os.utime(path, (1e9 + 60 * i,) * 2)


def frames(video: Path) -> int:
    return imageio_ffmpeg.count_frames_and_secs(str(video))[0]


class Page:
    """Talks to the GUI's server as the page does."""

    def __init__(self, url: str):
        self.address, path = re.fullmatch(r"http://([\d.:]+)(/.*)", url).groups()
        answer, _ = self.ask("GET", path)
        assert answer.status == 303, answer.status
        self.cookie = answer.headers["Set-Cookie"].split(";")[0]

    def ask(self, method: str, path: str, body: str | None = None, cookie: str = ""):
        link = http.client.HTTPConnection(self.address, timeout=60)
        link.request(method, path, body, {"Cookie": cookie, "Content-Type": "application/json"})
        answer = link.getresponse()
        data = answer.read()
        link.close()
        return answer, data

    def get(self, path: str) -> bytes:
        answer, data = self.ask("GET", path, cookie=self.cookie)
        assert answer.status == 200, (path, answer.status)
        return data

    def post(self, action: str, **data):
        answer, body = self.ask("POST", f"/api/{action}", json.dumps(data), self.cookie)
        assert answer.status == 200, (action, body)
        return json.loads(body)

    def wait(self) -> dict:
        for _ in range(1200):
            state = self.post("state")
            if not state["job"]:
                assert state["last"]["ok"], state["last"]
                return state["last"]
            time.sleep(0.1)
        raise AssertionError("the job did not end")


def use_page(url: str, photos: Path, video: Path) -> None:
    page = Page(url)
    assert b"<title>Sproutreel" in page.get("/")
    page.get("/app.js"), page.get("/style.css")
    start = page.post("start")
    assert len(start["zones"]) > 100, "no time zones"
    # The overlay needs the bundled font.
    settings = start["defaults"] | {"overlay": [{"type": "text", "text": "{day}"}]}
    page.post("open", inputs=[str(photos)], settings=settings)
    page.wait()
    page.post("render", output=str(video), settings=settings)
    page.wait()
    assert frames(video) == COUNT
    page.post("quit")


def main() -> None:
    program = str(Path(sys.argv[1]).absolute())
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch).resolve()
        env = os.environ | {
            "SPROUTREEL_CONFIG": str(work / "config"),
            "SPROUTREEL_CACHE": str(work / "cache"),
        }

        def run(*args: object) -> str:
            command = [program, *map(str, args)]
            done = subprocess.run(command, env=env, cwd=work, capture_output=True, text=True)
            assert done.returncode == 0, done.stdout + done.stderr
            return done.stdout

        began = time.monotonic()
        assert run("--version").strip() == version("sproutreel")
        print(f"starts in {time.monotonic() - began:.1f} s")
        make_photos(work / "photos")
        (work / "settings.toml").write_text(run("settings"), encoding="utf-8")
        run("make", work / "photos", "-o", work / "a.mp4", "-s", work / "settings.toml")
        assert frames(work / "a.mp4") == COUNT
        with tarfile.open(work / "chunk.tar.gz", "w:gz") as chunk:
            chunk.add(work / "photos", "var/photos")
        run("make", work / "chunk.tar.gz", "-o", work / "b.mp4")
        assert frames(work / "b.mp4") == COUNT
        print("make: ok")

        command = [program, "gui", "--no-browser"]
        if sys.platform.startswith("linux"):
            # Without a command it must open the browser, with the system's own libraries.
            fake = work / "bin" / "xdg-open"
            fake.parent.mkdir()
            fake.write_text(f'#!/bin/sh\necho "$LD_LIBRARY_PATH|$1" > {work}/opened\n')
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            path = f"{fake.parent}:{env['PATH']}"
            env |= {"PATH": path, "DISPLAY": ":0", "BROWSER": "xdg-open", "LD_LIBRARY_PATH": "/x"}
            command = [program]
        gui = subprocess.Popen(command, env=env, cwd=work, stdout=subprocess.PIPE, text=True)
        try:
            assert "open in your browser" in gui.stdout.readline()
            url = gui.stdout.readline().strip()
            use_page(url, work / "photos", work / "c.mp4")
            assert gui.wait(30) == 0
        finally:
            gui.kill()
        if len(command) == 1:
            assert (work / "opened").read_text().strip() == f"/x|{url}"
        print("gui: ok")


main()
