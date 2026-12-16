"""Checks for the game's asset library (job manager + HTTP routes); no network: download/prepare are fakes.
Needs data/monitor_c01 downloaded and data/catalog.db synced. Run: python -m tests.test_boom_library (also pytest-compatible)."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from app.boom import library, serve


class Fakes:
    """Replaces the download and the 'is it on disk' check with an in-memory set."""

    def __init__(self, fail_download=False, fail_prepare=False, delay=0.0):
        self.disk: set[str] = set()
        self.calls: list[tuple[str, str]] = []
        self.fail_download, self.fail_prepare, self.delay = fail_download, fail_prepare, delay

    def download(self, name):
        self.calls.append(("download", name))
        time.sleep(self.delay)
        if self.fail_download:
            raise ConnectionError("offline")
        self.disk.add(name)

    def prepare(self, name):
        self.calls.append(("prepare", name))
        if self.fail_prepare:
            raise ValueError("only Z-up stages are supported")


def with_fakes(fakes: Fakes):
    lib = library.Library(download=fakes.download, prepare=fakes.prepare)
    library.asset_available = lambda n: n in fakes.disk
    return lib


def test_job_flow():
    original = library.asset_available
    try:
        # done: download, then prepare
        f = Fakes()
        lib = with_fakes(f)
        job = lib.submit("download", "A_a01")
        assert job["state"] in ("queued", "downloading") and job["name"] == "A_a01"
        done = lib.wait(job["id"])
        assert done["state"] == "done" and done["started"] and done["finished"] >= done["started"], done
        assert f.calls == [("download", "A_a01"), ("prepare", "A_a01")]
        # already present: the download still runs (repairs partial downloads), then prepare
        f.calls.clear()
        assert lib.wait(lib.submit("download", "A_a01")["id"])["state"] == "done"
        assert f.calls == [("download", "A_a01"), ("prepare", "A_a01")]

        # prepare fails: error with a clear message, files stay
        f = Fakes(fail_prepare=True)
        lib = with_fakes(f)
        j = lib.wait(lib.submit("download", "B_a01")["id"])
        assert j["state"] == "error" and j["message"].startswith("downloaded, but not playable:"), j
        assert "Z-up" in j["message"] and "B_a01" in f.disk

        # download raises
        f = Fakes(fail_download=True)
        lib = with_fakes(f)
        j = lib.wait(lib.submit("download", "C_a01")["id"])
        assert j["state"] == "error" and "offline" in j["message"] and ("prepare", "C_a01") not in f.calls, j

        # sync job
        lib = library.Library(sync=lambda: 7)
        j = lib.wait(lib.submit("sync")["id"])
        assert j["state"] == "done" and "7" in j["message"]

        # two jobs queue: the second waits for the first; a duplicate of a pending job is not queued twice
        f = Fakes(delay=0.3)
        lib = with_fakes(f)
        a, b = lib.submit("download", "A_a01"), lib.submit("download", "B_a01")
        assert lib.submit("download", "B_a01")["id"] == b["id"]
        time.sleep(0.1)
        assert lib.get(a["id"])["state"] == "downloading" and lib.get(b["id"])["state"] == "queued"
        ja, jb = lib.wait(a["id"]), lib.wait(b["id"])
        assert ja["state"] == jb["state"] == "done" and ja["finished"] <= jb["started"]
        assert f.calls == [("download", "A_a01"), ("prepare", "A_a01"), ("download", "B_a01"), ("prepare", "B_a01")]
        assert lib.get("nope") is None
    finally:
        library.asset_available = original


def test_prepare_is_serialised_with_the_build_lock():
    lock = threading.Lock()
    seen = []
    lib = library.Library(download=lambda n: None, prepare=lambda n: seen.append(lock.locked()), build_lock=lock)
    original, library.asset_available = library.asset_available, lambda n: True
    try:
        assert lib.wait(lib.submit("download", "X")["id"])["state"] == "done" and seen == [True]
    finally:
        library.asset_available = original


# ---------------------------------------------------------------- catalog not synced (temp DB, never data/catalog.db)
def with_temp_db(tmp_dir, fn):
    original = library.catalog.DB_PATH
    library.catalog.DB_PATH = tmp_dir / "catalog.db"
    try:
        return fn(library.catalog.DB_PATH)
    finally:
        library.catalog.DB_PATH = original


def test_catalog_not_synced():
    import sqlite3
    import tempfile
    from pathlib import Path
    unsynced = {"synced": False, "total": 0, "rows": []}

    def run(db):
        assert library.catalog_page("tv") == unsynced and not db.exists()  # looking must not create the file
        assert library.in_catalog("monitor_c01") is False and not db.exists()
        sqlite3.connect(db).close()  # empty file, no table
        assert library.catalog_page() == unsynced and library.in_catalog("x") is False
        library.catalog.connect().close()  # table exists, no rows
        assert library.catalog_page("tv") == unsynced
        # sync_catalog with a fake repo listing fills it
        class E:
            def __init__(self, path, size): self.path, self.size = path, size
        original = library.repo_files
        library.repo_files = lambda: [E("A_a01/x.usd", 10), E("A_a01/A_a01_thumbnail.png", 5), E("top.txt", 1)]
        try:
            assert library.sync_catalog() == 1
        finally:
            library.repo_files = original
        page = library.catalog_page("a_")
        assert page["synced"] and page["total"] == 1 and page["rows"][0]["name"] == "A_a01", page
        assert page["rows"][0]["has_thumbnail"] is True and library.in_catalog("A_a01")
        assert library.catalog_page("zzz")["synced"] is True  # synced, just no match

    with tempfile.TemporaryDirectory() as d:
        with_temp_db(Path(d), run)


def test_catalog_env_override():
    import os
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", "from src import catalog; print(catalog.DB_PATH)"], text=True,
                         capture_output=True, env={**os.environ, "BOOM_CATALOG_DB": "x/y.db"}, check=True).stdout.strip()
    assert out.replace("\\", "/") == "x/y.db", out
    out = subprocess.run([sys.executable, "-c", "from src import catalog; print(catalog.DB_PATH)"], text=True,
                         capture_output=True, env={k: v for k, v in os.environ.items() if k != "BOOM_CATALOG_DB"},
                         check=True).stdout.strip()
    assert out.replace("\\", "/") == "data/catalog.db", out


def test_sync_jobs_dedupe_error_and_queue():
    gate = threading.Event()
    calls = []

    def slow_sync():
        calls.append("sync")
        gate.wait(5)
        return 2
    original = library.asset_available
    library.asset_available = lambda n: True
    try:
        lib = library.Library(sync=slow_sync, download=lambda n: calls.append("dl"), prepare=lambda n: calls.append("prep"))
        a = lib.submit("sync")
        time.sleep(0.1)
        assert lib.get(a["id"])["state"] == "syncing"
        assert lib.submit("sync")["id"] == a["id"]  # a second Sync click while syncing is the same job
        d = lib.submit("download", "X_a01")  # a download queues behind the sync
        time.sleep(0.1)
        assert lib.get(d["id"])["state"] == "queued" and calls == ["sync"]
        gate.set()
        assert lib.wait(a["id"])["state"] == "done" and lib.wait(d["id"])["state"] == "done"
        assert calls == ["sync", "dl", "prep"]
        # a failed sync ends as error with a message, and a new Sync click starts a fresh job
        def boom():
            raise ConnectionError("no network")
        lib = library.Library(sync=boom)
        e = lib.wait(lib.submit("sync")["id"])
        assert e["state"] == "error" and "ConnectionError: no network" in e["message"], e
        assert lib.submit("sync")["id"] != e["id"]
    finally:
        library.asset_available = original


# ---------------------------------------------------------------- HTTP
def request(base, path, body=None, headers=None, method=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    hdrs = dict(headers or {})
    if data is not None and "Content-Type" not in hdrs:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_routes():
    fakes = Fakes()
    fakes.disk.add("monitor_c01")  # pretend monitor_c01 is on disk for the job; the routes below use the real data/
    original_asset, original_jobs = library.asset_available, serve.jobs
    serve.jobs = library.Library(download=fakes.download, prepare=fakes.prepare, build_lock=serve._build_lock)
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        code, body = request(base, "/catalog.json?q=monitor_c&limit=5")
        cat = json.loads(body)
        assert code == 200 and cat["synced"] and cat["total"] >= 1, cat
        tv = next(r for r in cat["rows"] if r["name"] == "monitor_c01")
        assert tv["downloaded"] and tv["download_bytes"] > 0 and tv["has_thumbnail"]
        assert len(json.loads(request(base, "/catalog.json?limit=99999")[1])["rows"]) == library.MAX_LIMIT
        assert json.loads(request(base, "/catalog.json?limit=2&offset=2")[1])["rows"][0]["name"] != \
            json.loads(request(base, "/catalog.json?limit=1")[1])["rows"][0]["name"]
        assert request(base, "/catalog.json?limit=abc&offset=-3")[0] == 200

        # thumbnails: downloaded -> PNG, not downloaded / traversal -> 404
        code, png = request(base, "/thumb/monitor_c01")
        assert code == 200 and png[:4] == b"\x89PNG"
        absent = next(r["name"] for r in json.loads(request(base, "/catalog.json?limit=200")[1])["rows"] if not r["downloaded"])
        assert request(base, f"/thumb/{absent}")[0] == 404  # in the catalog but not downloaded
        assert request(base, "/thumb/..%2f..%2fpyproject.toml")[0] == 404
        assert request(base, "/thumb/not_an_asset_x01")[0] == 404

        # POST /download rejections
        assert request(base, "/download", {"name": "not_in_catalog_z99"})[0] == 404
        assert request(base, "/download", {"name": "../../etc/passwd"})[0] == 404
        assert request(base, "/download", {"name": 5})[0] == 404
        assert request(base, "/download", {})[0] == 404
        assert request(base, "/download", raw=b"not json")[0] == 400
        assert request(base, "/download", raw=b"[1]")[0] == 400
        assert request(base, "/download", raw=b'{"name":"monitor_c01"}', headers={"Content-Type": "text/plain"})[0] == 415
        assert request(base, "/download", raw=b'{"name":"monitor_c01"}', headers={"Content-Type": "application/x-www-form-urlencoded"})[0] == 415
        assert request(base, "/download", {"name": "monitor_c01"}, headers={"Origin": "http://evil.example"})[0] == 403
        assert request(base, "/download", {"name": "monitor_c01"}, headers={"Origin": "null"})[0] == 403
        assert request(base, "/catalog/sync", {}, headers={"Origin": "http://evil.example"})[0] == 403
        # DNS rebinding: Origin equals Host, but the Host is not a loopback name
        assert request(base, "/download", {"name": "monitor_c01"},
                       headers={"Host": "evil.example", "Origin": "http://evil.example"})[0] == 403
        assert request(base, "/download", {"name": "monitor_c01"}, headers={"Host": "evil.example"})[0] == 403
        try:  # the server answers without reading the body, so the client may see a reset instead of the 413
            assert request(base, "/download", raw=b"x" * 10000)[0] == 413
        except ConnectionError:
            pass
        assert request(base, "/nothing", {})[0] == 404
        assert fakes.calls == [], "a rejected request must not start work"

        # accepted: same-origin Origin, JSON content type with charset
        library.asset_available = lambda n: n in fakes.disk
        code, body = request(base, "/download", raw=b'{"name":"monitor_c01"}', headers={
            "Origin": f"http://127.0.0.1:{server.server_port}", "Content-Type": "application/json; charset=utf-8"})
        job = json.loads(body)["job"]
        assert code == 200 and job["name"] == "monitor_c01"
        serve.jobs.wait(job["id"])
        state = json.loads(request(base, f"/jobs/{job['id']}")[1])
        assert state["state"] == "done" and fakes.calls == [("download", "monitor_c01"), ("prepare", "monitor_c01")], (state, fakes.calls)
        assert request(base, "/jobs/9999")[0] == 404

        # sync job through the route (fake sync, so data/catalog.db is untouched)
        serve.jobs = library.Library(sync=lambda: 3)
        job = json.loads(request(base, "/catalog/sync", {})[1])["job"]
        assert serve.jobs.wait(job["id"])["state"] == "done"

        # existing routes unaffected; still GET-only for files
        assert request(base, "/")[0] == 200 and request(base, "/assets.json")[0] == 200
        assert request(base, "/levels.json")[0] == 200 and request(base, "/web/game.js")[0] == 200
        assert request(base, "/web/..%2fserve.py")[0] == 404
        assert request(base, "/asset/not_there/physics.json")[0] == 404
        assert request(base, "/", method="HEAD")[0] == 501 and request(base, "/x", raw=b"", method="PUT")[0] == 501
    finally:
        library.asset_available, serve.jobs = original_asset, original_jobs
        server.shutdown()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
