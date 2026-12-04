"""Local web server for the explosion game.

    python -m app.boom.serve            # http://127.0.0.1:7880

Routes (GET only):
    /                          the game page (app/boom/web/index.html)
    /web/<file>                app/boom/web/
    /vendor/<file>             data/_vendor/ (three.js, Rapier; downloaded once, SHA-256 checked)
    /assets.json               downloaded assets
    /levels.json               challenge levels (app/boom/levels.yaml)
    /asset/<name>/<file>       physics.json / pieces.glb of a downloaded asset, built on first request
"""
import json
import logging
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import click
import yaml

from app.asset import list_assets
from app.boom.prepare import out_dir, prepare
from src.vendor import VENDOR_DIR, ensure_game_files

HERE = Path(__file__).parent
WEB_DIR = HERE / "web"
LEVELS = HERE / "levels.yaml"
ASSET_FILES = {"physics.json", "pieces.glb"}
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".glb": "model/gltf-binary", ".json": "application/json",
         ".css": "text/css", ".html": "text/html; charset=utf-8"}
log = logging.getLogger(__name__)
_build_lock = threading.Lock()  # one build at a time; a second request for the same asset waits and reuses it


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
