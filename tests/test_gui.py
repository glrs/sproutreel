import http.client
import json
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import Plant, decode, numbered_photo, read_number
from test_chunks import make_chunk

from sproutreel.errors import SproutreelError
from sproutreel.gaps import Frame
from sproutreel.gui import session as session_module
from sproutreel.gui.server import GuiServer
from sproutreel.gui.session import Session, recall, schema
from sproutreel.make import Renderer, list_photos, measure_photos
from sproutreel.settings import (
    GapChoice,
    Settings,
    Widget,
    parse_settings,
    settings_from,
    settings_text,
)

PLAIN = parse_settings(
    "stabilize.enabled=false\nbrightness.enabled=false\nshadows.enabled=false\n"
    "noise.enabled=false\n"
    "video.preset='ultrafast'"
)


@pytest.fixture(autouse=True)
def own_config(tmp_path, monkeypatch):
    monkeypatch.setenv("SPROUTREEL_CONFIG", str(tmp_path / "config"))


class Client:
    def __init__(self, server):
        self.server = server
        self.headers = {
            "Host": f"127.0.0.1:{server.server_port}",
            "Cookie": f"{server.cookie}={server.token}",
            "Content-Type": "application/json",
        }

    def ask(self, method, path, body=None, **headers):
        link = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        send = {k: v for k, v in (self.headers | headers).items() if v is not None}
        link.request(method, path, body, send)
        answer = link.getresponse()
        data = answer.read()
        link.close()
        return answer, data

    def post(self, action, status=200, **data):
        answer, body = self.ask("POST", f"/api/{action}", json.dumps(data))
        assert answer.status == status, body
        return body if answer.headers["Content-Type"] == "image/jpeg" else json.loads(body)

    def wait(self, ended):
        for _ in range(600):
            state = self.post("state")
            if state["jobsEnded"] >= ended and not state["job"]:
                return state
            time.sleep(0.05)
        raise AssertionError("the job did not end")


@pytest.fixture
def client():
    session = Session(2)
    server = GuiServer(session, {})
    thread = threading.Thread(target=server.serve_forever, args=(0.05,))
    thread.start()
    yield Client(server)
    server.shutdown()
    thread.join()
    server.server_close()
    session.close()


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    for i in range(12):
        numbered_photo(folder / f"{i}.png", i, mtime=1000 + i * 60 + (3600 if i > 7 else 0))
    return folder


def opened(client, folder, settings=PLAIN):
    client.post("open", inputs=[str(folder)], settings=asdict(settings))
    state = client.wait(1)
    assert state["last"]["ok"], state["last"]
    return client.post("photos", settings=asdict(settings))


def test_only_the_opened_page_gets_in(client):
    port = client.server.server_port
    assert client.ask("GET", "/")[0].status == 200
    assert client.ask("GET", "/", Cookie=None)[0].status == 403
    assert client.ask("GET", "/api/video", Cookie=None)[0].status == 403
    assert client.ask("GET", "/", Host=f"evil.example:{port}")[0].status == 403
    assert client.ask("POST", "/api/state", "{}", Cookie=None)[0].status == 403
    # A form on another website can only send other content types.
    assert client.ask("POST", "/api/state", "{}", **{"Content-Type": "text/plain"})[0].status == 403
    assert client.ask("GET", "/?token=wrong", Cookie=None)[0].status == 403
    answer, _ = client.ask("GET", f"/?token={client.server.token}", Cookie=None)
    assert answer.status == 303
    assert "HttpOnly; SameSite=Strict" in answer.headers["Set-Cookie"]


def test_the_page_finds_its_icon(client):
    answer, icon = client.ask("GET", "/icon.svg")
    assert answer.status == 200
    assert answer.headers["Content-Type"] == "image/svg+xml"
    assert b"<svg" in icon


def test_photos_gaps_and_frames(client, photos):
    listed = opened(client, photos)
    assert listed["measured"]
    assert listed["names"] == [f"{i}.png" for i in range(12)]
    assert [(g["after"], g["missing"]) for g in listed["gaps"]] == [(7, 60)]
    assert listed["starts"] == list(range(12)) and listed["videos"] == 1
    ask = {"version": listed["version"], "settings": asdict(PLAIN), "side": 320}
    for i in (0, 5, 11):
        image = cv2.imdecode(np.frombuffer(client.post("frame", index=i, **ask), np.uint8), 1)
        assert read_number(image) == i
    assert client.post("frame", 400, index=12, **ask)["error"] == "There is no such photo."
    ask["version"] -= 1
    assert client.post("frame", 409, index=0, **ask)["outdated"]


def test_preview_is_what_the_video_shows(client, tmp_path):
    Plant().shoot(tmp_path / "plant", 12, gain=lambda i: 1 + 0.2 * (i % 2))
    settings = settings_from({"overlay": [{"type": "day", "x": 0.5, "y": 0.5, "opacity": 0.8}]})
    version = opened(client, tmp_path / "plant", settings)["version"]
    ask = {"version": version, "index": 7, "settings": asdict(settings)}
    preview = cv2.imdecode(np.frombuffer(client.post("frame", side=4000, **ask), np.uint8), 1)
    height, width = preview.shape[:2]
    inputs = [tmp_path / "plant"]
    listed = list_photos(inputs, settings)
    renderer = Renderer(listed, measure_photos(inputs, listed, settings), settings)
    assert (width, height) == (renderer.plan.width, renderer.plan.height)
    picture = renderer.picture(7)
    assert np.abs(preview.astype(int) - picture).mean() < 1.5

    (box,) = client.post("overlay", width=width, height=height, **ask)
    changed = np.any(next(renderer.frames([Frame(7)], 1)) != picture, axis=2)
    rows, columns = np.nonzero(changed)
    assert box["x"] * width <= columns.min() and box["y"] * height <= rows.min()
    assert (box["x"] + box["w"]) * width >= columns.max() + 1
    assert (box["y"] + box["h"]) * height >= rows.max() + 1
    assert box["w"] < 0.2


def test_video_and_clip(client, photos, tmp_path):
    opened(client, photos)
    settings = replace(PLAIN, video=replace(PLAIN.video, speed=1 / 30))
    client.post("clip", index=4, settings=asdict(settings))
    state = client.wait(2)
    assert state["last"]["result"] == {"first": 4, "frames": 5}
    clip = client.server.session.clip
    assert [read_number(f) for f in decode(clip)] == [4, 5, 6, 7, 8]

    target = tmp_path / "v.mp4"
    target.write_bytes(b"old")
    ask = {"output": str(target), "settings": asdict(PLAIN)}
    assert client.post("render", 409, **ask)["exists"]
    assert target.read_bytes() == b"old"
    client.post("render", overwrite=True, **ask)
    assert client.wait(3)["last"]["result"]["frames"] == 12
    assert [read_number(f) for f in decode(target)] == list(range(12))

    data = target.read_bytes()
    answer, body = client.ask("GET", "/api/video?which=final", Range="bytes=10-19")
    assert (answer.status, body) == (206, data[10:20])
    assert answer.headers["Content-Range"] == f"bytes 10-19/{len(data)}"
    answer, body = client.ask("GET", "/api/video?which=final", Range="bytes=-5")
    assert (answer.status, body) == (206, data[-5:])
    assert client.ask("GET", "/api/video?which=final")[1] == data
    assert client.ask("GET", "/api/video?which=final", Range="bytes=99999999-")[0].status == 416


@pytest.mark.parametrize("extra", ["blend", "skip"])
def test_the_page_knows_when_photos_are_seen(client, photos, extra):
    video = replace(PLAIN.video, speed=3.0, extra_photos=extra)
    settings = replace(PLAIN, video=video)
    listed = opened(client, photos, settings)
    assert (listed["fps"], listed["photosPerFrame"], listed["frames"]) == (30, 3, 4)
    assert listed["starts"] == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    # A clip has a frame even if far more photos go by than there are.
    for n, speed in enumerate((3.0, 1000.0), 2):
        fast = replace(settings, video=replace(video, speed=speed))
        client.post("clip", index=11, settings=asdict(fast))
        assert client.wait(n)["last"]["result"]["frames"] >= 1
    impossible = replace(settings, gaps=replace(settings.gaps, long="fade"))
    impossible = replace(impossible, video=replace(video, length=1.0))
    error = client.post("photos", 400, settings=asdict(impossible))["error"]
    assert "pauses at the gaps alone take 1.2 seconds" in error


def test_clip_is_the_same_part_of_the_video(tmp_path):
    """Grain is averaged over neighbours, also those just outside the clip."""
    Plant().shoot(tmp_path / "p", 10)
    inputs, settings = [tmp_path / "p"], Settings()
    listed = list_photos(inputs, settings)
    renderer = Renderer(listed, measure_photos(inputs, listed, settings), settings)
    whole = list(renderer.frames([Frame(i) for i in range(10)], 2))
    part = list(renderer.frames([Frame(i) for i in range(3, 7)], 2))
    assert len(whole) == 10
    assert all((a == b).all() for a, b in zip(part, whole[3:7], strict=True))
    for i in (0, 6, 5):  # there is no overlay here
        assert (renderer.picture(i, 2) == whole[i]).all()


def test_size_is_what_the_video_gets(client, tmp_path):
    Plant().shoot(tmp_path / "plant", 6)
    settings = Settings()
    assert client.post("size", 400, settings=asdict(settings))["error"]  # nothing is open
    version = opened(client, tmp_path / "plant", settings)["version"]
    sizes = set()
    for side in (3840, 641, 640):
        small = replace(settings, video=replace(settings.video, max_side=side))
        width, height = client.post("size", settings=asdict(small))
        data = client.post("frame", version=version, index=0, side=side, settings=asdict(small))
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
        assert (height, width) == frame.shape[:2]
        sizes.add(width)
    assert len(sizes) == 2 and max(sizes) <= 1200 and min(sizes) == 640


def test_dark_photo_is_not_in_the_preview(client, tmp_path):
    Plant().shoot(tmp_path / "p", 12, gain=lambda i: 0.003 if i == 6 else 1.0)
    settings = Settings()
    listed = opened(client, tmp_path / "p", settings)
    assert "p006.jpg" not in listed["names"] and len(listed["names"]) == 11
    assert listed["notes"] == [
        {"title": "Almost black, left out", "count": 1, "names": ["p006.jpg"]}
    ]
    ask = {"version": listed["version"], "side": 300}
    client.post("frame", index=10, settings=asdict(settings), **ask)
    client.post("frame", 400, index=11, settings=asdict(settings), **ask)
    keep = replace(settings, brightness=replace(settings.brightness, skip_dark=False))
    assert len(client.post("photos", settings=asdict(keep))["names"]) == 12
    client.post("frame", index=11, settings=asdict(keep), **ask)


def test_stopping_keeps_the_old_video(client, photos, tmp_path, monkeypatch):
    opened(client, photos)
    rendering = threading.Event()
    straighten = Renderer._straighten

    def slow(self, i):
        rendering.set()
        time.sleep(0.1)
        return straighten(self, i)

    monkeypatch.setattr(Renderer, "_straighten", slow)
    target = tmp_path / "v.mp4"
    target.write_bytes(b"old")
    client.post("render", output=str(target), settings=asdict(PLAIN), overwrite=True)
    assert rendering.wait(10)
    assert "stop it first" in client.post("clip", 400, index=0, settings=asdict(PLAIN))["error"]
    client.post("stop")
    assert client.wait(2)["last"]["stopped"]
    assert target.read_bytes() == b"old"
    assert not list(tmp_path.glob(".*partial*"))


def test_failed_open_is_explained_and_keeps_the_photos(client, photos, tmp_path):
    opened(client, photos)
    (tmp_path / "empty").mkdir()
    client.post("open", inputs=[str(tmp_path / "empty")], settings=asdict(PLAIN))
    assert "No photos found" in client.wait(2)["last"]["error"]
    assert len(client.post("photos", settings=asdict(PLAIN))["names"]) == 12


def test_nothing_is_saved_on_the_drive_with_the_photos(monkeypatch, tmp_path):
    """The home folder is on one drive, and the photos are on another."""
    session = Session()
    session.inputs = [Path("/usb/photos")]
    drives = {"/usb": 2, "/other": 3}

    def stat(path, **_):
        return SimpleNamespace(st_dev=drives.get("/".join(str(path).split("/")[:2]), 1))

    last = {"inputs": ["/usb/photos"]}
    with monkeypatch.context() as patch:
        patch.setattr(session_module, "recall", lambda: last)
        patch.setattr(session_module.Path, "stat", stat)
        patch.setattr(session_module.Path, "home", lambda: Path("/home/me"))
        with pytest.raises(SproutreelError, match="saves nothing there"):
            session.check_place(Path("/usb/videos/v.mp4"))
        session.check_place(Path("/other/v.mp4"))
        session.check_place(Path("/home/me/v.mp4"))
        session.inputs = [Path("/home/me/photos")]
        session.check_place(Path("/home/me/photos/v.mp4"))
        # Not opened yet, but the photos of last time are there.
        session.inputs = []
        with pytest.raises(SproutreelError, match="saves nothing there"):
            session.check_place(Path("/usb/s.toml"))
        last.clear()
        session.check_place(Path("/usb/s.toml"))
    session.close()


def test_saving_settings(client, tmp_path):
    settings = settings_from({"shadows": {"strength": 0.5}, "overlay": [{"text": "Hej"}]})
    path = tmp_path / "s.toml"
    client.post("settings/write", path=str(path), settings=asdict(settings))
    assert parse_settings(path.read_text(encoding="utf-8")) == settings
    assert client.post("settings/read", path=str(path)) == json.loads(json.dumps(asdict(settings)))
    ask = {"path": str(path), "settings": asdict(Settings())}
    assert client.post("settings/write", 409, **ask)["exists"]
    client.post("settings/write", overwrite=True, **ask)
    assert parse_settings(path.read_text(encoding="utf-8")) == Settings()
    assert (
        "must end in .toml" in client.post("settings/write", 400, **ask | {"path": "/x"})["error"]
    )
    assert [p.name for p in tmp_path.glob("*s.toml*")] == ["s.toml"]


def test_settings_survive_being_written():
    settings = settings_from(
        {
            "timezone": "Europe/Stockholm",
            "video": {
                "fps": 12.5,
                "speed": 3.0,
                "length": 40.5,
                "extra_photos": "skip",
                "crf": 20,
                "preset": "slow",
            },
            "stabilize": {"enabled": False},
            "gaps": {"fill_up_to": 5, "long": "fade"},
            "gap": [{"after": "a b.jpg", "use": "closeup", "zoom": 1.5}],
            "overlay": [
                {"type": "text", "text": 'Quote " slash \\ line\nbreak \x7f °C {temp:.1f}'},
                {"type": "gauge", "value": "rh", "style": "circular", "opacity": 0.25, "min": -5},
            ],
        }
    )
    assert parse_settings(settings_text(settings)) == settings
    assert parse_settings(settings_text(Settings())) == Settings()


def test_schema_lists_every_setting():
    data = schema()
    assert json.loads(json.dumps(data)) == data
    defaults = asdict(Settings())
    for name, fields in data["sections"].items():
        assert {f["name"]: f["default"] for f in fields} == defaults.pop(name)
    assert set(defaults) == {"timezone", "gap", "overlay"}  # these have their own controls
    assert {f["name"]: f["default"] for f in data["widget"]} == asdict(Widget())
    assert {f["name"]: f["default"] for f in data["gap"]} == asdict(GapChoice())


def test_browse_and_remember(client, photos):
    (photos / "a.tar.gz").write_bytes(b"")
    (photos / "inside").mkdir()
    (photos / ".hidden").mkdir()
    found = client.post("browse", path=str(photos), kind="photos")
    assert (found["photos"], found["folders"]) == (12, ["inside"])
    assert [f["name"] for f in found["files"]] == ["a.tar.gz"]
    assert client.post("browse", 400, path=str(photos / "no"), kind="photos")["error"]
    assert recall() is None
    client.post("remember", inputs=[str(photos)], settings=asdict(PLAIN), output="")
    assert recall()["inputs"] == [str(photos)]


def test_only_the_chosen_chunks_are_opened(client, tmp_path):
    folder = tmp_path / "chunks"
    chunks = [make_chunk(folder, list(range(n, n + 3)), tmp_path) for n in (0, 3, 6)]
    settings = replace(PLAIN, timezone="UTC")
    assert opened(client, chunks[1], settings)["temp"] == [3, 4, 5]
    client.post("open", inputs=[str(chunks[2]), str(chunks[0])], settings=asdict(settings))
    client.wait(2)
    listed = client.post("photos", settings=asdict(settings))
    assert listed["temp"] == [0, 1, 2, 6, 7, 8]


def test_look_is_kept(client):
    assert client.post("start")["look"] == {"theme": "dark", "panel": 0}
    client.post("look", theme="light", panel=412)
    assert client.post("start")["look"] == {"theme": "light", "panel": 412}


def test_quit(client):
    thread = next(t for t in threading.enumerate() if t.name.endswith("(serve_forever)"))
    client.post("quit")
    thread.join(10)
    assert not thread.is_alive()
