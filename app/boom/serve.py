"""Local web server for the explosion game.

    python -m app.boom.serve            # http://127.0.0.1:7880

Routes:
    /                          the game page (app/boom/web/index.html)
    /web/<file>                app/boom/web/
    /vendor/<file>             data/_vendor/ (three.js, Rapier; downloaded once, SHA-256 checked)
    /assets.json               downloaded assets
    /levels.json               challenge levels (app/boom/levels.yaml)
    /asset/<name>/<file>       physics.json / pieces.glb of a downloaded asset, built on first request
    /catalog.json?q=&limit=&offset=   rows of data/catalog.db with a downloaded flag ({synced: false} if never synced)
    /thumb/<name>              the official thumbnail of a downloaded asset
    /jobs/<id>                 state of a background job (queued/downloading|syncing/preparing/done/error)
    POST /download             {"name": ...} download an asset from the catalog, then build its game data -> {job}
    POST /catalog/sync         refresh data/catalog.db (1-2 min) -> {job}
POST needs Content-Type: application/json, a small body and (if sent) an Origin equal to the Host: web pages of
other sites cannot trigger downloads. The server binds 127.0.0.1 by default.
"""
import json
import logging
import mimetypes
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import click
import yaml

from app.asset import list_assets
from app.boom import library
from app.boom.prepare import out_dir, prepare
from src.simready import CACHE_DIR, find_thumbnail
from src.vendor import VENDOR_DIR, ensure_game_files

HERE = Path(__file__).parent
WEB_DIR = HERE / "web"
LEVELS = HERE / "levels.yaml"
ASSET_FILES = {"physics.json", "pieces.glb"}
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".glb": "model/gltf-binary", ".json": "application/json",
         ".css": "text/css", ".html": "text/html; charset=utf-8"}
log = logging.getLogger(__name__)
_build_lock = threading.Lock()  # one build at a time; a second request for the same asset waits and reuses it
MAX_BODY = 4096
# prepare is looked up at call time so tests can replace serve.prepare; builds share _build_lock with /asset/ requests
jobs = library.Library(prepare=lambda name: prepare(name), build_lock=_build_lock,
                       **({"sync": library.load_test_sync(os.environ["BOOM_TEST_SYNC"])} if os.environ.get("BOOM_TEST_SYNC") else {}))


def to_int(qs: dict, key: str, default: int) -> int:
    try:
        return int(qs[key][0])
    except (KeyError, ValueError):
        return default


def inside(root: Path, rel: str) -> Path | None:
    """root/rel if it stays inside root and is a file, else None (no '..' escapes)."""
    p = (root / rel).resolve()
    return p if p.is_file() and p.is_relative_to(root.resolve()) else None


class Handler(BaseHTTPRequestHandler):  # not SimpleHTTPRequestHandler: it would serve HEAD from the cwd
    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        try:
            if path in ("/", "/index.html"):
                return self.send_file(WEB_DIR / "index.html")
            if path == "/assets.json":
                return self.send_json([{"name": a} for a in list_assets()])
            if path == "/levels.json":
                return self.send_json(yaml.safe_load(LEVELS.read_text(encoding="utf-8")))
            if path == "/catalog.json":
                qs = parse_qs(urlsplit(self.path).query)
                return self.send_json(library.catalog_page(qs.get("q", [""])[0], to_int(qs, "limit", 50), to_int(qs, "offset", 0)))
            if path.startswith("/jobs/"):
                job = jobs.get(path[6:])
                return self.send_json(job) if job else self.send_error(HTTPStatus.NOT_FOUND)
            if path.startswith("/thumb/"):
                name = path[7:]
                return self.send_file(find_thumbnail(CACHE_DIR / name) if name in list_assets() else None)
            if path.startswith("/web/"):
                return self.send_file(inside(WEB_DIR, path[5:]))
            if path.startswith("/vendor/"):
                return self.send_file(inside(VENDOR_DIR, path[8:]))
            if path.startswith("/asset/"):
                name, _, file = path[7:].partition("/")
                if name not in list_assets() or file not in ASSET_FILES:  # names from the URL never become paths
                    return self.send_error(HTTPStatus.NOT_FOUND)
                with _build_lock:
                    prepare(name)
                return self.send_file(out_dir(name) / file)
        except Exception as e:  # the page shows the message instead of hanging on a dropped connection
            log.exception("GET %s failed", path)
            # the status line must stay one Latin-1 line; the (escaped, UTF-8) body carries the details
            return self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, explain=str(e)[:500])
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = unquote(urlsplit(self.path).path)
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = -1
        if not 0 <= size <= MAX_BODY:
            self.close_connection = True
            return self.send_error(HTTPStatus.LENGTH_REQUIRED if size < 0 else HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        raw = self.rfile.read(size)  # read before any rejection: unread bytes would reset the connection under the reply
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        hostname = urlsplit(f"//{host}").hostname  # strips the port and the [] of IPv6
        if hostname not in ("127.0.0.1", "localhost", "::1", self.server.server_address[0]):  # DNS rebinding
            return self.send_error(HTTPStatus.FORBIDDEN, explain="unexpected Host header")
        if origin is not None and origin != f"http://{host}":  # another web page is posting to localhost
            return self.send_error(HTTPStatus.FORBIDDEN, explain="cross-origin request")
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            return self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, explain="Content-Type must be application/json")
        try:
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise TypeError("expected a JSON object")
        except (ValueError, TypeError) as e:
            return self.send_error(HTTPStatus.BAD_REQUEST, explain=str(e)[:200])
        try:
            if path == "/catalog/sync":
                return self.send_json({"job": jobs.submit("sync")})
            if path == "/download":
                name = body.get("name")
                if not isinstance(name, str) or not library.in_catalog(name):  # only catalog names become paths
                    return self.send_error(HTTPStatus.NOT_FOUND, explain="not in the catalog")
                return self.send_json({"job": jobs.submit("download", name)})
        except Exception as e:
            log.exception("POST %s failed", path)
            return self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, explain=str(e)[:500])
        self.send_error(HTTPStatus.NOT_FOUND)

    def send_file(self, p: Path | None):
        if p is None or not p.is_file():
            return self.send_error(HTTPStatus.NOT_FOUND)
        data = p.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", TYPES.get(p.suffix, mimetypes.guess_type(p.name)[0] or "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        log.debug(fmt, *args)


@click.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=7880, show_default=True)
def main(host: str, port: int):
    """Serve the explosion game."""
    logging.basicConfig(level=logging.INFO)
    if not list_assets():
        raise click.ClickException("no asset downloaded under data/; download one with: python -m src.simready show <name>")
    ensure_game_files()
    server = ThreadingHTTPServer((host, port), Handler)
    click.echo(f"Again: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
