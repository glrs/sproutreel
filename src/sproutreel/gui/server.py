"""A small web server for the GUI. It answers only this computer, and only the opened page."""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import threading
import traceback
import webbrowser
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from socketserver import TCPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit
from zoneinfo import available_timezones

from ..errors import SproutreelError
from ..manifest import Range
from ..settings import Settings, load_settings, settings_from, settings_text
from .session import Outdated, Session, browse, load_look, recall, remember, save_look, schema

HOST = "127.0.0.1"
MAX_BODY = 1 << 20
PAGE = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}
POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self' blob: data:; media-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)


def _path(value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise SproutreelError("Choose a file or folder first.")
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        raise SproutreelError(f"Give the full path, not '{value}'")
    return path


class GuiServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, session: Session, start: dict[str, Any], port: int = 0):
        super().__init__((HOST, port), Handler)
        self.session = session
        self.start = start  # photos and settings named on the command line
        self.token = secrets.token_urlsafe(24)
        self.cookie = f"sproutreel_{self.server_port}"
        self.url = f"http://{HOST}:{self.server_port}/?token={self.token}"
        # What the page's Quit button does. shutdown() waits for the server loop to end.
        self.quit: Callable[[], None] = threading.Thread(target=self.shutdown, daemon=True).start

    def server_bind(self) -> None:
        # HTTPServer also looks up the computer's name here, which can take half a minute on a Mac.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = HOST, self.server_address[1]

    def handle_error(self, request: Any, client_address: Any) -> None:
        # The browser drops requests all the time, for example when a video is scrubbed.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GuiServer

    def log_message(self, format: str, *args: Any) -> None:
        pass

    # --- Access ---

    def _allowed(self) -> bool:
        """Other websites must not reach this server, so check the address and the cookie."""
        if self.headers.get("Host") != f"{HOST}:{self.server.server_port}":
            return False
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", "")).get(self.server.cookie)
        except CookieError:
            return False
        return cookie is not None and secrets.compare_digest(
            cookie.value.encode(), self.server.token.encode()
        )

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        token = parse_qs(url.query).get("token", [""])[0]
        if (
            url.path == "/"
            and self.headers.get("Host") == f"{HOST}:{self.server.server_port}"
            and secrets.compare_digest(token.encode(), self.server.token.encode())
        ):
            # Move the token from the address into a cookie, out of the browser's history.
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", "/")
            self.send_header(
                "Set-Cookie", f"{self.server.cookie}={token}; HttpOnly; SameSite=Strict; Path=/"
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not self._allowed():
            text = "Open Sproutreel with the address that the sproutreel command shows."
            self._send(text.encode(), "text/plain; charset=utf-8", HTTPStatus.FORBIDDEN)
        elif url.path in PAGE:
            name, kind = PAGE[url.path]
            self._send(resources.files(__package__).joinpath("page", name).read_bytes(), kind)
        elif url.path == "/api/video":
            self._video(parse_qs(url.query).get("which", [""])[0])
        else:
            self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MAX_BODY:
            self.close_connection = True
            self._json({"error": "Request too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        body = self.rfile.read(int(length))
        if not self._allowed() or self.headers.get_content_type() != "application/json":
            self._json({"error": "Not allowed"}, HTTPStatus.FORBIDDEN)
            return
        action = ACTIONS.get(self.path)
        if action is None:
            self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            data = json.loads(body)
            result = action(self.server, data)
        except Outdated as e:
            self._json({"error": str(e), "outdated": True}, HTTPStatus.CONFLICT)
        except FileExistsError as e:
            self._json({"error": str(e), "exists": True}, HTTPStatus.CONFLICT)
        except (SproutreelError, OSError) as e:
            self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except (ValueError, KeyError, TypeError) as e:
            self._json({"error": f"Bad request: {e!r}"}, HTTPStatus.BAD_REQUEST)
        except Exception as e:
            traceback.print_exc()
            self._json({"error": f"Unexpected error: {e!r}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            if isinstance(result, bytes):
                self._send(result, "image/jpeg")
            else:
                self._json(result)

    # --- Answers ---

    def _json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(json.dumps(data).encode(), "application/json", status)

    def _send(self, body: bytes, kind: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _video(self, which: str) -> None:
        """A finished video. Browsers ask for it in parts, and Safari insists on that."""
        session = self.server.session
        path = session.clip if which == "clip" else session.video
        try:
            file = path.open("rb") if path else None
        except OSError:
            file = None
        if file is None:
            self._json({"error": "There is no video yet"}, HTTPStatus.NOT_FOUND)
            return
        with file:
            size = os.fstat(file.fileno()).st_size
            first, last = 0, size - 1
            asked = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if asked and any(asked.groups()):
                if asked[1]:
                    first = int(asked[1])
                    last = min(int(asked[2] or last), last)
                else:  # the last so many bytes
                    first = max(0, size - int(asked[2]))
                if first > last:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            else:
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            file.seek(first)
            left = last - first + 1
            while left and (part := file.read(min(left, 1 << 18))):
                self.wfile.write(part)
                left -= len(part)
            if left:
                self.close_connection = True


# --- What the page can ask for ---


def _start(server: GuiServer, data: dict) -> dict:
    return {
        "schema": schema(),
        "defaults": asdict(Settings()),
        "zones": sorted(available_timezones()),
        "given": server.start,
        "last": recall(),
        "look": load_look(),
        "home": str(Path.home()),
        "mac": sys.platform == "darwin",
    }


def _open(server: GuiServer, data: dict) -> None:
    span = Range(data.get("from") or None, data.get("to") or None)
    inputs = [_path(p) for p in data["inputs"]]
    server.session.open(inputs, span, settings_from(data["settings"]))


def _frame(server: GuiServer, data: dict) -> bytes:
    return server.session.frame(
        int(data["version"]),
        int(data["index"]),
        settings_from(data["settings"]),
        int(data["side"]),
        bool(data.get("plain")),
    )


def _overlay(server: GuiServer, data: dict) -> list:
    return server.session.overlay(
        int(data["version"]),
        int(data["index"]),
        settings_from(data["settings"]),
        int(data["width"]),
        int(data["height"]),
    )


def _render(server: GuiServer, data: dict) -> None:
    server.session.render(
        _path(data["output"]), settings_from(data["settings"]), bool(data.get("overwrite"))
    )


def _read_settings(server: GuiServer, data: dict) -> dict:
    return asdict(load_settings(_path(data["path"])))


def _write_settings(server: GuiServer, data: dict) -> None:
    path = _path(data["path"])
    if path.suffix.lower() != ".toml":
        raise SproutreelError("The name of a settings file must end in .toml")
    text = settings_text(settings_from(data["settings"]))
    server.session.check_place(path)
    if data.get("overwrite"):
        partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
        try:
            partial.write_text(text, encoding="utf-8")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        return
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(text)
    except FileExistsError:
        raise FileExistsError(f"{path.name} already exists.") from None


def _remember(server: GuiServer, data: dict) -> None:
    settings_from(data["settings"])
    remember({key: data.get(key) for key in ("inputs", "from", "to", "output", "settings")})


def _reveal(server: GuiServer, data: dict) -> None:
    """Show the finished video in the Finder or file manager."""
    video = server.session.video
    if video is None or not video.exists():
        raise SproutreelError("The video is no longer there.")
    command = ["open", "-R", video] if sys.platform == "darwin" else ["xdg-open", video.parent]
    subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


ACTIONS: dict[str, Callable[[GuiServer, dict], Any]] = {
    "/api/start": _start,
    "/api/state": lambda server, data: server.session.state(),
    "/api/open": _open,
    "/api/measure": lambda s, data: s.session.measure(settings_from(data["settings"])),
    "/api/photos": lambda s, data: s.session.photos(settings_from(data["settings"])),
    "/api/size": lambda s, data: s.session.size(settings_from(data["settings"])),
    "/api/frame": _frame,
    "/api/overlay": _overlay,
    "/api/clip": lambda s, d: s.session.make_clip(int(d["index"]), settings_from(d["settings"])),
    "/api/render": _render,
    "/api/stop": lambda server, data: server.session.stop(),
    "/api/browse": lambda server, data: browse(_path(data["path"]), data["kind"]),
    "/api/settings/read": _read_settings,
    "/api/settings/write": _write_settings,
    "/api/remember": _remember,
    "/api/look": lambda server, data: save_look(str(data["theme"]), int(data["panel"])),
    "/api/reveal": _reveal,
    "/api/quit": lambda server, data: server.quit(),
}


@contextmanager
def gui_server(
    photos: list[Path],
    settings: Path | None = None,
    span: Range = Range(),  # noqa: B008 - immutable
    *,
    port: int = 0,
    workers: int | None = None,
) -> Iterator[GuiServer]:
    """A server that is ready to run. Afterwards, an unfinished job is stopped and cleaned up."""
    start = {
        "inputs": [str(p.expanduser().absolute()) for p in photos],
        "from": span.start,
        "to": span.end,
        "settings": asdict(load_settings(settings)) if settings else None,
    }
    session = Session(workers)
    try:
        try:
            server = GuiServer(session, start, port)
        except (OSError, OverflowError) as e:
            raise SproutreelError(f"Cannot use port {port}: {e}") from e
        with server:
            yield server
    finally:
        session.close()


def run_gui(
    photos: list[Path],
    settings: Path | None = None,
    span: Range = Range(),  # noqa: B008 - immutable
    *,
    port: int = 0,
    show: bool = True,
    workers: int | None = None,
) -> None:
    """Serve the GUI until the person quits it or presses Ctrl-C."""
    with gui_server(photos, settings, span, port=port, workers=workers) as server:
        print(f"Sproutreel is open in your browser. If not, go to:\n{server.url}")
        print("Press Ctrl-C here to quit.", flush=True)
        if show:
            webbrowser.open(server.url)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
