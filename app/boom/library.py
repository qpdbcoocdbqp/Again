"""Asset library for the explosion game: browse data/catalog.db, download assets, refresh the catalog.

Long operations run as jobs on one worker thread (one at a time, the rest queue):
    queued -> downloading | syncing -> preparing -> done | error
A download is only "done" after app.boom.prepare built the game data, which proves the asset is playable.
The download/prepare/sync functions are injectable so tests can use fakes (no network).
"""
import importlib
import itertools
import queue
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing, nullcontext
from datetime import UTC, datetime

from huggingface_hub.utils import filter_repo_objects

from app.asset import asset_available, list_assets
from app.boom.prepare import prepare as build
from src import catalog
from src.simready import download_asset, download_patterns, repo_files

MAX_LIMIT = 200
KEEP_JOBS = 50  # finished jobs stay pollable until this many newer ones exist


def catalog_page(q: str = "", limit: int = 50, offset: int = 0) -> dict:
    """{synced, total, rows} of the local catalog; rows match `q` (substring of the name, case-insensitive)."""
    limit, offset = max(1, min(limit, MAX_LIMIT)), max(0, offset)
    if not catalog.DB_PATH.exists():  # do not create an empty database just by looking
        return {"synced": False, "total": 0, "rows": []}
    have = set(list_assets())
    with closing(sqlite3.connect(catalog.DB_PATH)) as con:
        try:
            if not con.execute("SELECT 1 FROM assets LIMIT 1").fetchone():
                return {"synced": False, "total": 0, "rows": []}
            where = "instr(lower(name), lower(?)) > 0"
            total = con.execute(f"SELECT count(*) FROM assets WHERE {where}", (q,)).fetchone()[0]
            cur = con.execute(f"SELECT name, download_bytes, has_thumbnail FROM assets WHERE {where} "
                              "ORDER BY lower(name) LIMIT ? OFFSET ?", (q, limit, offset))
        except sqlite3.OperationalError:  # no assets table yet
            return {"synced": False, "total": 0, "rows": []}
        rows = [{"name": n, "download_bytes": b, "downloaded": n in have, "has_thumbnail": bool(t)} for n, b, t in cur]
    return {"synced": True, "total": total, "rows": rows}


def in_catalog(name: str) -> bool:
    if not catalog.DB_PATH.exists():
        return False
    with closing(sqlite3.connect(catalog.DB_PATH)) as con:
        try:
            return con.execute("SELECT 1 FROM assets WHERE name = ?", (name,)).fetchone() is not None
        except sqlite3.OperationalError:
            return False


def sync_catalog() -> int:
    """Rebuild data/catalog.db from the Hugging Face repo (what `python -m src.catalog sync` does, no progress bar)."""
    files: dict[str, list[tuple[str, int]]] = {}
    for e in repo_files():
        if "/" in e.path:
            files.setdefault(e.path.split("/", 1)[0], []).append((e.path, e.size))
    now = datetime.now(UTC).isoformat(timespec="seconds")
    rows = []
    for name, items in files.items():
        allow, ignore = download_patterns(name)
        picked = filter_repo_objects(items, allow_patterns=allow, ignore_patterns=ignore, key=lambda x: x[0])
        m = catalog.VARIANT.match(name)
        rows.append((name, m[1] if m else name, m[2] if m else None, len(items), sum(s for _, s in items),
                     sum(s for _, s in picked), any("/Textures/" in p for p, _ in items),
                     any(p.endswith("_thumbnail.png") for p, _ in items), now))
    with closing(catalog.connect()) as con, con:
        con.execute("DELETE FROM assets")
        con.executemany("INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def load_test_sync(spec: str) -> Callable[[], int]:
    """TEST ONLY: serve.py calls this when BOOM_TEST_SYNC="module:function" is set, so browser tests can swap the
    1-2 minute network sync for a fake. Never set in normal use."""
    module, _, func = spec.partition(":")
    return getattr(importlib.import_module(module), func)


class Library:
    def __init__(self, download: Callable[[str], object] = download_asset, prepare: Callable[[str], object] | None = None,
                 sync: Callable[[], int] = sync_catalog, build_lock=None):
        self._download, self._sync = download, sync
        self._prepare = prepare or build
        self._build_lock = build_lock or nullcontext()  # serve.py passes its lock: one build at a time
        self._jobs: dict[str, dict] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    def submit(self, kind: str, name: str | None = None) -> dict:
        """Queue a "download" (of `name`, which the caller has checked against the catalog) or a "sync" job.
        An identical job that is still waiting or running is returned instead of queueing a duplicate."""
        assert kind in ("download", "sync")
        with self._lock:
            for j in self._jobs.values():
                if j["kind"] == kind and j["name"] == name and j["state"] not in ("done", "error"):
                    return dict(j)
            job = {"id": str(next(self._ids)), "kind": kind, "name": name, "state": "queued", "message": "",
                   "started": None, "finished": None, "created": time.time()}
            self._jobs[job["id"]] = job
            for old in [i for i, j in self._jobs.items() if j["finished"]][:-KEEP_JOBS]:
                del self._jobs[old]
            self._queue.put(job["id"])
            if self._worker is None:
                self._worker = threading.Thread(target=self._run_forever, daemon=True, name="boom-library")
                self._worker.start()
            return dict(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def wait(self, job_id: str, timeout: float = 30) -> dict:
        """Block until the job ended (for tests)."""
        end = time.time() + timeout
        while time.time() < end:
            j = self.get(job_id)
            if j and j["state"] in ("done", "error"):
                return j
            time.sleep(0.01)
        raise TimeoutError(job_id)

    def _set(self, job: dict, **kw):
        with self._lock:
            job.update(kw)

    def _run_forever(self):
        while True:
            job = self._jobs.get(self._queue.get())
            if job:
                self._run(job)

    def _run(self, job: dict):
        name = job["name"]
        self._set(job, started=time.time(), state="syncing" if job["kind"] == "sync" else "downloading")
        try:
            if job["kind"] == "sync":
                n = self._sync()
                self._set(job, state="done", message=f"{n} assets in the catalog", finished=time.time())
                return
            # always download: huggingface_hub skips complete files, so this is cheap and repairs a partial download
            self._download(name)
            if not asset_available(name):
                raise RuntimeError("the download finished but no asset files appeared under data/")
        except Exception as e:  # noqa: BLE001 - whatever fails becomes the job's error message
            return self._set(job, state="error", message=f"{type(e).__name__}: {e}"[:500], finished=time.time())
        self._set(job, state="preparing")
        try:
            with self._build_lock:
                self._prepare(name)
        except Exception as e:  # noqa: BLE001 - files stay on disk; the user sees why the game cannot use them
            return self._set(job, state="error", message=f"downloaded, but not playable: {e}"[:500], finished=time.time())
        self._set(job, state="done", message="ready to play", finished=time.time())
