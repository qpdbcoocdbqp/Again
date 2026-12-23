"""Asset library of the Blender game: browse the local catalog (data/catalog.db), see what is downloaded, delete assets,
and run downloads and catalog syncs as background jobs. A port of native/boom-core/src/library.rs (same queries, file
checks, safety rules and job semantics), so the three versions of the game agree on what the library holds.

Downloading an asset and building its game data needs huggingface_hub and USD (pxr), which Blender's bundled Python
does not have and which cannot share a process with bpy. So, like the native game, a job runs
`python -X utf8 -m app.boom.library_cli download NAME | sync` with the project's own Python (see `python()`) in the
repository root and follows its stdout: `state <word>` lines, then `done <message>` or `error <message>`. One job runs at
a time on a worker thread, the rest wait; an identical job that is still waiting or running is not queued twice.

    catalog_path(root) -> Path                   $BOOM_CATALOG_DB, else <root>/data/catalog.db
    query(root, q, limit, offset) -> (total, rows) | None    rows {name, download_bytes, local}; None: never synced
    in_catalog(root, name) -> bool               name is a row of the catalog (what a download job must be)
    local_state(root, name) -> "absent" | "partial" | "ready"
    local_assets(root) -> [(name, state)]        downloaded assets, by lower-case name
    disk_bytes(dir) -> int                       size of a folder on disk
    delete_asset(root, name)                     remove a downloaded asset; LibraryError if it is not one
    python() -> str                              the Python that runs the CLI
    Jobs(root, argv=None)                        submit(kind, name) -> id, jobs(), get(id), latest(kind, name), busy()

stdlib only: this module also runs in Blender's bundled Python, and imports nothing from app.* / src.*.
"""

import os
import queue
import re
import shutil
import sqlite3
import subprocess
import threading
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

PAGE = 8
KEEP = 30  # finished jobs kept for polling
ABSENT, PARTIAL, READY = "absent", "partial", "ready"
CLI = ["-X", "utf8", "-m", "app.boom.library_cli"]
ENDED = ("done", "error")
_WORD = re.compile(r"[a-z_]+")


class LibraryError(RuntimeError):
    pass


def data_dir(root: str | os.PathLike) -> Path:
    return Path(root) / "data"


def catalog_path(root: str | os.PathLike) -> Path:
    env = os.environ.get("BOOM_CATALOG_DB")
    return Path(env) if env else data_dir(root) / "catalog.db"


def _connect_ro(db: Path) -> sqlite3.Connection:
    # read-only: looking must never create or change the catalog
    return sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)


def query(
    root, q: str = "", limit: int = PAGE, offset: int = 0
) -> tuple[int, list[dict]] | None:
    """Rows of the catalog whose name contains `q` (case-insensitive), ordered by lower-case name, `limit` of them from
    `offset`, and the total number of matches. None: no catalog yet (no file, no table, or an empty table)."""
    db = catalog_path(root)
    if not db.exists():
        return None  # do not create an empty database just by looking
    limit, offset = max(0, int(limit)), max(0, int(offset))
    where = "instr(lower(name), lower(?)) > 0"
    with closing(_connect_ro(db)) as con:
        try:
            total = con.execute(
                f"SELECT count(*) FROM assets WHERE {where}", (q,)
            ).fetchone()[0]
        except sqlite3.Error:
            return None  # no assets table yet (or not a database)
        if total == 0 and not q:
            return None
        cur = con.execute(
            f"SELECT name, download_bytes FROM assets WHERE {where} ORDER BY lower(name) LIMIT ? OFFSET ?",
            (q, limit, offset),
        )
        rows = [{"name": n, "download_bytes": max(0, int(b or 0))} for n, b in cur]
    for r in rows:
        r["local"] = local_state(root, r["name"])
    return total, rows


def in_catalog(root, name: str) -> bool:
    if not isinstance(name, str) or not name:
        return False
    db = catalog_path(root)
    if not db.exists():
        return False
    with closing(_connect_ro(db)) as con:
        try:
            return (
                con.execute("SELECT 1 FROM assets WHERE name = ?", (name,)).fetchone()
                is not None
            )
        except sqlite3.Error:
            return False


def safe_name(name) -> bool:
    """A plain folder name: ASCII letters, digits, `_` and `-` only (no separators, no `..`)."""
    return (
        isinstance(name, str)
        and bool(name)
        and all(c.isascii() and (c.isalnum() or c in "_-") for c in name)
    )


def local_state(root, name: str) -> str:
    """What data/<name> holds: absent, partial (files but no game data: not playable, downloading again repairs it)
    or ready."""
    if not safe_name(name):
        return ABSENT
    d = data_dir(root) / name
    if not (d / ".metadata" / "com.nvidia.simready.root_usds.json").exists():
        return ABSENT
    return (
        READY
        if (d / "boom" / "physics.json").exists()
        and (d / "boom" / "pieces.glb").exists()
        else PARTIAL
    )


def local_assets(root) -> list[tuple[str, str]]:
    """Downloaded assets (folders with the SimReady root-USD metadata), by name, and what each is."""
    try:
        entries = list(os.scandir(data_dir(root)))
    except OSError:
        return []
    out = []
    for e in entries:
        try:
            is_dir = e.is_dir()
        except OSError:
            continue
        if is_dir and (s := local_state(root, e.name)) != ABSENT:
            out.append((e.name, s))
    return sorted(out, key=lambda t: t[0].lower())


def disk_bytes(d) -> int:
    """Size on disk of a folder, in bytes (links are not followed)."""
    total = 0
    try:
        entries = list(os.scandir(d))
    except OSError:
        return 0
    for e in entries:
        try:
            if e.is_dir(follow_symlinks=False):
                total += disk_bytes(e.path)
            else:
                total += e.stat(follow_symlinks=False).st_size
        except OSError:
            pass
    return total


def _is_link(p: Path) -> bool:
    isjunction = getattr(os.path, "isjunction", None)  # Python 3.12+
    return p.is_symlink() or bool(isjunction and isjunction(p))


def delete_asset(root, name: str) -> None:
    """Delete a downloaded asset. Only a folder that `local_assets` lists can go (so never `_vendor` or the catalog),
    and only a real folder directly inside data/ (a link is refused, not followed)."""
    if local_state(root, name) == ABSENT:
        raise LibraryError(f"{name} is not a downloaded asset")
    data = data_dir(root)
    d = data / name
    if _is_link(d) or d.resolve().parent != data.resolve():
        raise LibraryError(f"{name} is not a folder inside {data}")
    try:
        shutil.rmtree(d)
    except OSError as e:
        raise LibraryError(f"{name}: {e}") from e


def human(n: int) -> str:
    """`1.2 MB` style size."""
    b = float(n)
    if b >= 1e9:
        return f"{b / 1e9:.1f} GB"
    if b >= 1e6:
        return f"{b / 1e6:.1f} MB"
    return f"{b / 1e3:.0f} KB"


def python() -> str:
    """The Python that runs the library CLI: $BOOM_PYTHON, else ~/.venv, else whatever `python` is on the PATH."""
    env = os.environ.get("BOOM_PYTHON")
    if env:
        return env
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME")
    if home:
        p = (
            Path(home)
            / ".venv"
            / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        if p.exists():
            return str(p)
    return "python"


# ---------------------------------------------------------------- jobs
def parse_line(line: str) -> tuple[str, str] | None:
    """One stdout line of the CLI: ("state", word) / ("done", message) / ("error", message), else None."""
    word, _, rest = line.strip().partition(" ")
    if word == "state" and _WORD.fullmatch(rest) and rest not in ("queued", *ENDED):
        return "state", rest
    if word in ENDED:
        return word, rest
    return None


def parse_percent(chunk: str) -> int | None:
    """Percentage in a progress-bar chunk such as `Fetching 20 files:  35%|###5   | 7/20`."""
    m = re.search(r"(\d*)%", chunk)
    if not m or not m[1]:
        return None
    p = int(m[1])
    return p if p <= 100 else None


class Jobs:
    """Background jobs that run the library CLI in `root` (the repository root: the CLI's data folder is data/ there).

    `argv` is the command prefix, by default [python(), "-X", "utf8", "-m", "app.boom.library_cli"]; a list, or a
    callable returning one. The job's own arguments (`download NAME` or `sync`) are appended. A job is a dict
    {id, kind, name, state, message, percent}; state is "queued", then what the `state <word>` lines say, then "done"
    or "error". `jobs()` / `get()` return copies and can be called from any thread (a Blender timer)."""

    def __init__(self, root, argv: list[str] | Callable[[], list[str]] | None = None):
        self.root = Path(root)
        self._argv = argv
        self._list: list[dict] = []
        self._lock = threading.Lock()
        self._queue: queue.Queue[int] = queue.Queue()
        self._worker: threading.Thread | None = None

    def command(self, kind: str, name: str | None = None) -> list[str]:
        a = self._argv() if callable(self._argv) else self._argv
        prefix = list(a) if a is not None else [python(), *CLI]
        return [*prefix, "download", name] if kind == "download" else [*prefix, "sync"]

    def submit(self, kind: str, name: str | None = None) -> int:
        """Queue a "download" of `name` (which must be in the catalog: LibraryError otherwise) or a "sync". An
        identical job still waiting or running is returned instead. Returns the job's id."""
        if kind == "sync":
            name = None
        elif kind == "download":
            if not in_catalog(self.root, name):
                raise LibraryError(f"{name} is not in the catalog (sync it first?)")
        else:
            raise ValueError(f"unknown job kind {kind!r}")
        with self._lock:
            for j in self._list:
                if j["kind"] == kind and j["name"] == name and j["state"] not in ENDED:
                    return j["id"]
            jid = max((j["id"] for j in self._list), default=0) + 1
            self._list.append(
                {
                    "id": jid,
                    "kind": kind,
                    "name": name,
                    "state": "queued",
                    "message": "",
                    "percent": None,
                }
            )
            finished = [j["id"] for j in self._list if j["state"] in ENDED]
            drop = set(finished[:-KEEP]) if len(finished) > KEEP else set()
            self._list = [j for j in self._list if j["id"] not in drop]
            self._queue.put(jid)
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._run_forever, daemon=True, name="boom-library"
                )
                self._worker.start()
            return jid

    def jobs(self) -> list[dict]:
        with self._lock:
            return [dict(j) for j in self._list]

    def get(self, jid: int) -> dict | None:
        with self._lock:
            j = next((j for j in self._list if j["id"] == jid), None)
            return dict(j) if j else None

    def latest(self, kind: str, name: str | None = None) -> dict | None:
        """The newest job of this kind (and name, for a download), if any."""
        with self._lock:
            j = next(
                (
                    j
                    for j in reversed(self._list)
                    if j["kind"] == kind and j["name"] == name
                ),
                None,
            )
            return dict(j) if j else None

    def busy(self) -> bool:
        with self._lock:
            return any(j["state"] not in ENDED for j in self._list)

    def _set(self, jid: int, **kw) -> None:
        with self._lock:
            for j in self._list:
                if j["id"] == jid:
                    j.update(kw)

    def _run_forever(self) -> None:
        while True:
            jid = self._queue.get()
            j = self.get(jid)
            if j is None:
                continue
            try:
                self._run(jid, self.command(j["kind"], j["name"]), j["kind"])
            except Exception as e:  # noqa: BLE001 - the worker must survive; the job shows why it failed
                self._set(jid, state="error", message=f"{type(e).__name__}: {e}"[:500])

    def _run(self, jid: int, cmd: list[str], kind: str) -> None:
        try:
            child = subprocess.Popen(
                cmd,
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as e:
            return self._set(
                jid, state="error", message=f"cannot start Python ({cmd}): {e}"
            )
        self._set(jid, state="syncing" if kind == "sync" else "downloading")
        tail: list[str] = []

        def read_stderr():
            # the progress bar redraws one line with \r: read raw chunks and look for a percentage in each
            buf = ""
            while chunk := child.stderr.read1(512):
                s = chunk.decode("utf-8", "replace")
                p = parse_percent(s)
                if p is not None:
                    with self._lock:
                        for j in self._list:
                            if j["id"] == jid and j["state"] == "downloading":
                                j["percent"] = p
                buf = (buf + s)[-4000:]
            tail.append(buf)

        err = threading.Thread(target=read_stderr, daemon=True)
        err.start()
        # done / error is shown once the process has exited (so its files are closed); the last such line wins
        end: tuple[str, str] | None = None
        for raw in child.stdout:
            u = parse_line(raw.decode("utf-8", "replace"))
            if u is None:
                continue
            what, text = u
            if what == "state":
                self._set(jid, state=text)
            else:
                end = (what, text)
        code = child.wait()
        err.join()
        if end:
            self._set(jid, state=end[0], message=end[1][:500])
        else:
            last = next(
                (
                    s.strip()
                    for s in reversed(re.split(r"[\r\n]", "".join(tail)))
                    if s.strip()
                ),
                "",
            )
            self._set(
                jid,
                state="error",
                message=f"the Python side stopped (exit code {code}): {last}"[:500],
            )
