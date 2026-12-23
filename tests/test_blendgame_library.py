"""Checks for app/boom/blendgame/library.py (the Blender game's asset library) on temp folders and a temp catalog with the
real schema; jobs run a fake library CLI written into a temp folder (no network, data/ is never touched).
Run: python -m tests.test_blendgame_library  (also pytest-compatible)."""

import os
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from contextlib import closing, contextmanager
from pathlib import Path

from app.boom.blendgame import library as lib

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    name           TEXT PRIMARY KEY,
    family         TEXT,
    variant        TEXT,
    files          INTEGER NOT NULL,
    total_bytes    INTEGER NOT NULL,
    download_bytes INTEGER NOT NULL,
    has_textures   INTEGER NOT NULL,
    has_thumbnail  INTEGER NOT NULL,
    synced_at      TEXT NOT NULL
);
"""  # src/catalog.py

NAMES = [
    "tv_b02",
    "Monitor_TV_a01",
    "chair_a01",
    "TV_stand_a01",
    "lamp_a01",
    "zz_tv_c03",
    "Box_a01",
]

# A stand-in for app.boom.library_cli: `download NAME` / `sync`. It logs start/end lines to log.txt next to it, and
# waits at gates the test opens by creating "<NAME>.<gate>" files there (consumed), at most 30 s each.
FAKE_CLI = """
import os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
args = sys.argv[1:]
name = args[1] if args[:1] == ["download"] else "sync"


def log(s):
    with open(HERE / "log.txt", "a") as f:
        f.write(s + "\\n")


def gate(g):
    p = HERE / f"{name}.{g}"
    for _ in range(3000):
        if p.exists():
            p.unlink()
            return
        time.sleep(0.01)


def say(*w):
    print(*w, flush=True)


log("start " + name)
if name == "sync":
    say("state syncing")
    say("done", "cwd=" + os.getcwd())
elif name == "fail_a01":
    say("state downloading")
    say("error ConnectionError: no network")
    log("end " + name)
    sys.exit(1)
elif name == "silent_a01":
    sys.stderr.write("Traceback (most recent call last):\\nValueError: broken\\n")
    sys.stderr.flush()
    log("end " + name)
    sys.exit(3)
else:
    say("state downloading")
    if name == "slow_a01":
        sys.stderr.write("Fetching 2 files:  50%|#####     | 1/2\\r")
        sys.stderr.flush()
        gate("go1")
        say("noise that is not a progress line")
        say("state preparing")
        gate("go2")
    say("done ready to play")
log("end " + name)
"""


@contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def temp_root(names=NAMES):
    """A repository-like folder with data/catalog.db holding `names` (None: no catalog), $BOOM_CATALOG_DB unset."""
    with tempfile.TemporaryDirectory() as d, env(BOOM_CATALOG_DB=None):
        root = Path(d)
        (root / "data").mkdir()
        if names is not None:
            with closing(sqlite3.connect(root / "data" / "catalog.db")) as con, con:
                con.executescript(SCHEMA)
                con.executemany(
                    "INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            n,
                            n,
                            "a01",
                            1,
                            100 * (i + 1),
                            10 * (i + 1),
                            0,
                            0,
                            "2026-01-01T00:00:00+00:00",
                        )
                        for i, n in enumerate(names)
                    ],
                )
        yield root


def make_asset(root, name, ready=False, inside="data"):
    d = root / inside / name
    (d / ".metadata").mkdir(parents=True)
    (d / ".metadata" / "com.nvidia.simready.root_usds.json").write_text("[]")
    (d / "x.usd").write_bytes(b"x" * 100)
    if ready:
        (d / "boom").mkdir()
        (d / "boom" / "physics.json").write_text("{}")
        (d / "boom" / "pieces.glb").write_bytes(b"g" * 50)
    return d


# ---------------------------------------------------------------- catalog
def test_catalog_path():
    with env(BOOM_CATALOG_DB="x/y.db"):
        assert lib.catalog_path("r") == Path("x/y.db")
    with env(BOOM_CATALOG_DB=None):
        assert lib.catalog_path("r") == Path("r/data/catalog.db")


def test_query_search_paging_order():
    with temp_root() as root:
        total, rows = lib.query(root, "", 3, 0)
        assert total == len(NAMES) and [r["name"] for r in rows] == [
            "Box_a01",
            "chair_a01",
            "lamp_a01",
        ]
        assert rows[0] == {"name": "Box_a01", "download_bytes": 70, "local": "absent"}
        names = [r["name"] for r in lib.query(root, "", 100, 0)[1]]
        assert names == sorted(NAMES, key=str.lower)
        total, rows = lib.query(
            root, "Tv", 2, 1
        )  # case-insensitive substring, page 2 of size 2
        assert total == 4 and [r["name"] for r in rows] == ["tv_b02", "TV_stand_a01"], (
            rows
        )
        assert lib.query(root, "tv", 2, 4) == (4, [])  # past the end
        assert lib.query(root, "nothing", 5, 0) == (0, [])  # synced, just no match
        assert lib.query(root, "%", 5, 0) == (0, [])  # not a LIKE pattern
        make_asset(root, "lamp_a01", ready=True)
        make_asset(root, "chair_a01")
        assert [r["local"] for r in lib.query(root, "a01", 3, 0)[1]] == [
            "absent",
            "partial",
            "ready",
        ]


def test_never_synced_is_none():
    with temp_root(names=None) as root:
        db = root / "data" / "catalog.db"
        assert (
            lib.query(root, "tv", 5, 0) is None and not db.exists()
        )  # looking must not create the file
        assert lib.in_catalog(root, "tv_b02") is False and not db.exists()
        sqlite3.connect(db).close()  # empty file, no table
        assert lib.query(root, "", 5, 0) is None and lib.in_catalog(root, "x") is False
        with closing(sqlite3.connect(db)) as con:
            con.executescript(SCHEMA)  # table, no rows
        assert lib.query(root, "", 5, 0) is None
        assert lib.query(root, "tv", 5, 0) == (
            0,
            [],
        )  # like library.rs: only the empty search means "never synced"
    with temp_root() as root, env(BOOM_CATALOG_DB=str(root / "elsewhere.db")):
        assert lib.query(root, "", 5, 0) is None and not lib.in_catalog(root, "tv_b02")


def test_in_catalog():
    with temp_root() as root:
        assert lib.in_catalog(root, "tv_b02") and lib.in_catalog(root, "Box_a01")
        assert not lib.in_catalog(root, "box_a01")  # exact name
        assert not lib.in_catalog(root, "tv") and not lib.in_catalog(root, "")
        assert not lib.in_catalog(root, None) and not lib.in_catalog(root, "../tv_b02")


# ---------------------------------------------------------------- local files
def test_local_state_and_assets():
    with temp_root() as root:
        assert lib.local_state(root, "a_a01") == "absent"
        (root / "data" / "a_a01").mkdir()
        assert lib.local_state(root, "a_a01") == "absent"  # no SimReady metadata
        make_asset(root, "B_a01")
        assert lib.local_state(root, "B_a01") == "partial"
        c = make_asset(root, "c_a01", ready=True)
        assert lib.local_state(root, "c_a01") == "ready"
        (c / "boom" / "pieces.glb").unlink()
        assert lib.local_state(root, "c_a01") == "partial"
        make_asset(root, "d_a01", ready=True)
        (root / "data" / "_vendor").mkdir()
        (root / "data" / "loose.txt").write_text("x")
        assert lib.local_assets(root) == [
            ("B_a01", "partial"),
            ("c_a01", "partial"),
            ("d_a01", "ready"),
        ]
        make_asset(root, "out_a01", ready=True, inside="other")
        for bad in [
            "../other/out_a01",
            "..",
            ".",
            "",
            "B_a01/",
            "B_a01/../B_a01",
            "c:x",
            "é_a01",
            None,
        ]:
            assert lib.local_state(root, bad) == "absent", bad
        assert lib.disk_bytes(root / "data" / "d_a01") == 2 + 100 + 2 + 50
        assert lib.disk_bytes(root / "nope") == 0
    with tempfile.TemporaryDirectory() as d:
        assert lib.local_assets(Path(d)) == []  # no data/ at all


def _link(link: Path, target: Path) -> bool:
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except OSError:
        pass
    try:
        import _winapi  # a junction needs no privilege on Windows

        _winapi.CreateJunction(str(target), str(link))
        return True
    except (ImportError, OSError):
        return False


def test_delete_asset_only_removes_downloaded_assets_in_data():
    with temp_root() as root:
        a = make_asset(root, "x_a01")
        (root / "data" / "other").mkdir()
        (root / "data" / "_vendor").mkdir()
        outside = make_asset(root, "out_a01", ready=True, inside="elsewhere")
        refused = [
            "other",
            "_vendor",
            "catalog.db",
            "missing_a01",
            "",
            None,
            "..",
            "../elsewhere/out_a01",
            str(outside),
            "x_a01/..",
            "x_a01/.metadata",
        ]
        for bad in refused:
            try:
                lib.delete_asset(root, bad)
            except lib.LibraryError:
                pass
            else:
                raise AssertionError(f"{bad!r} was deleted")
        assert (
            outside.exists()
            and (root / "data" / "other").exists()
            and (root / "data" / "catalog.db").exists()
        )
        assert a.exists()
        if _link(
            root / "data" / "lnk_a01", outside
        ):  # a link named like an asset to a folder outside data/
            assert lib.local_state(root, "lnk_a01") == "ready"
            try:
                lib.delete_asset(root, "lnk_a01")
            except lib.LibraryError as e:
                assert "inside" in str(e), e
            else:
                raise AssertionError("a link was followed")
            assert (outside / "boom" / "pieces.glb").exists()
        lib.delete_asset(root, "x_a01")
        assert not a.exists() and lib.local_state(root, "x_a01") == "absent"
        assert [n for n, _ in lib.local_assets(root)] in ([], ["lnk_a01"])


def test_python_and_human():
    with env(BOOM_PYTHON="C:/py/python.exe"):
        assert lib.python() == "C:/py/python.exe"
    with (
        tempfile.TemporaryDirectory() as d,
        env(BOOM_PYTHON=None, USERPROFILE=d, HOME=d),
    ):
        assert lib.python() == "python"
        venv = (
            Path(d)
            / ".venv"
            / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        venv.parent.mkdir(parents=True)
        venv.write_text("")
        assert lib.python() == str(venv)
    assert (
        lib.human(1_500_000) == "1.5 MB"
        and lib.human(2_340_000_000) == "2.3 GB"
        and lib.human(12_000) == "12 KB"
    )


def test_lines_are_parsed():
    assert lib.parse_line("state downloading") == ("state", "downloading")
    assert lib.parse_line("done ready to play\r\n") == ("done", "ready to play")
    assert lib.parse_line("error boom: bad") == ("error", "boom: bad")
    assert (
        lib.parse_line("state done") is None
        and lib.parse_line("state two words") is None
    )
    assert lib.parse_line("Fetching 20 files") is None and lib.parse_line("") is None
    assert lib.parse_percent("Fetching 20 files:  35%|###5   | 7/20") == 35
    assert (
        lib.parse_percent("100%|####|") == 100
        and lib.parse_percent("no number") is None
    )
    assert lib.parse_percent("%| 5%") is None and lib.parse_percent("300%") is None


# ---------------------------------------------------------------- jobs
def wait(jobs, jid, until=lambda j: j["state"] in lib.ENDED, timeout=30.0):
    end = time.monotonic() + timeout
    while True:
        j = jobs.get(jid)
        if until(j):
            return j
        if time.monotonic() > end:
            raise TimeoutError(j)
        time.sleep(0.01)


def fake_jobs(root):
    cli = root / "fake_cli"
    cli.mkdir()
    (cli / "fake_library_cli.py").write_text(textwrap.dedent(FAKE_CLI))
    jobs = lib.Jobs(root, argv=[sys.executable, "-I", str(cli / "fake_library_cli.py")])
    return jobs, cli


def test_command_line():
    with env(BOOM_PYTHON="py3"):
        jobs = lib.Jobs("r")
        assert jobs.command("download", "tv_b02") == [
            "py3",
            "-X",
            "utf8",
            "-m",
            "app.boom.library_cli",
            "download",
            "tv_b02",
        ]
        assert jobs.command("sync") == [
            "py3",
            "-X",
            "utf8",
            "-m",
            "app.boom.library_cli",
            "sync",
        ]
    assert lib.Jobs("r", argv=lambda: ["fake"]).command("sync") == ["fake", "sync"]


def test_a_job_follows_the_output_and_jobs_run_one_after_another():
    with temp_root(NAMES + ["slow_a01", "fail_a01", "silent_a01"]) as root:
        jobs, cli = fake_jobs(root)
        seen = []
        real_popen = lib.subprocess.Popen

        def popen(*a, **kw):
            seen.append((kw.get("cwd"), kw.get("creationflags")))
            return real_popen(*a, **kw)

        lib.subprocess.Popen = popen
        try:
            a = jobs.submit("download", "slow_a01")
            b = jobs.submit("download", "tv_b02")
            assert (
                a != b and jobs.submit("download", "slow_a01") == a
            )  # a duplicate of a waiting/running job
            assert jobs.get(b)["state"] == "queued"
            j = wait(
                jobs, a, lambda j: j["state"] == "downloading" and j["percent"] == 50
            )
            assert jobs.get(b)["state"] == "queued" and jobs.busy()
            (cli / "slow_a01.go1").touch()
            j = wait(jobs, a, lambda j: j["state"] == "preparing")
            assert (
                jobs.get(b)["state"] == "queued"
                and jobs.submit("download", "slow_a01") == a
            )
            (cli / "slow_a01.go2").touch()
            assert wait(jobs, a) == {
                "id": a,
                "kind": "download",
                "name": "slow_a01",
                "state": "done",
                "message": "ready to play",
                "percent": 50,
            }
            j = wait(jobs, b)
            assert (
                j["state"] == "done"
                and j["message"] == "ready to play"
                and j["percent"] is None
            ), j
            log = (cli / "log.txt").read_text().split("\n")
            assert log[:4] == [
                "start slow_a01",
                "end slow_a01",
                "start tv_b02",
                "end tv_b02",
            ], log
            assert (
                jobs.submit("download", "slow_a01") != a
            )  # a finished job does not block a new one
            assert (
                jobs.latest("download", "tv_b02")["id"] == b
                and jobs.latest("download", "lamp_a01") is None
            )
            (cli / "slow_a01.go1").touch()
            (cli / "slow_a01.go2").touch()
            wait(jobs, jobs.latest("download", "slow_a01")["id"])
            assert not jobs.busy()
            # sync: runs in the root, its done message is kept
            s = jobs.submit("sync", "ignored")
            assert jobs.submit("sync") == s
            j = wait(jobs, s)
            assert (
                j["state"] == "done"
                and j["name"] is None
                and Path(j["message"][4:]) == root
            ), j
            # failures
            j = wait(jobs, jobs.submit("download", "fail_a01"))
            assert (
                j["state"] == "error" and j["message"] == "ConnectionError: no network"
            ), j
            j = wait(jobs, jobs.submit("download", "silent_a01"))
            assert j["state"] == "error" and "stopped (exit code 3)" in j["message"], j
            assert j["message"].endswith("ValueError: broken"), j
        finally:
            lib.subprocess.Popen = real_popen
        assert seen and all(c == root for c, _ in seen)
        assert all(f == getattr(subprocess, "CREATE_NO_WINDOW", 0) for _, f in seen)
        assert [j["id"] for j in jobs.jobs()] == sorted(j["id"] for j in jobs.jobs())


def test_refused_jobs():
    with temp_root() as root:
        jobs, cli = fake_jobs(root)
        for kind, name in [
            ("download", "not_in_catalog_z99"),
            ("download", "../../etc/passwd"),
            ("download", None),
            ("download", "TV_B02"),
        ]:
            try:
                jobs.submit(kind, name)
            except lib.LibraryError:
                pass
            else:
                raise AssertionError(name)
        try:
            jobs.submit("delete", "tv_b02")
        except ValueError:
            pass
        else:
            raise AssertionError("unknown kind accepted")
        assert jobs.jobs() == [] and not (cli / "log.txt").exists()
    with temp_root(names=None) as root:
        jobs, _ = fake_jobs(root)
        try:
            jobs.submit(
                "download", "tv_b02"
            )  # never synced: nothing can be downloaded, but a sync can run
        except lib.LibraryError:
            pass
        else:
            raise AssertionError("download without a catalog")
        assert wait(jobs, jobs.submit("sync"))["state"] == "done"


def test_a_program_that_cannot_start_is_an_error():
    with temp_root() as root:
        jobs = lib.Jobs(root, argv=[str(root / "definitely-not-a-program.exe")])
        j = wait(jobs, jobs.submit("sync"))
        assert j["state"] == "error" and j["message"].startswith(
            "cannot start Python"
        ), j
        # the worker survives: the next job runs too
        j = wait(jobs, jobs.submit("download", "tv_b02"))
        assert j["state"] == "error" and "cannot start" in j["message"]


def test_finished_jobs_are_pruned():
    with temp_root() as root:
        jobs = lib.Jobs(root, argv=[str(root / "nope.exe")])
        ids = [wait(jobs, jobs.submit("sync"))["id"] for _ in range(lib.KEEP + 3)]
        kept = [j["id"] for j in jobs.jobs()]
        assert len(kept) == lib.KEEP + 1 and kept == ids[-lib.KEEP - 1 :], (
            kept
        )  # pruned when the newest was queued
        assert jobs.get(ids[0]) is None


def test_stdlib_only():
    """The module loads in an isolated Python from its own path, without the repository on sys.path."""
    path = Path(lib.__file__).resolve()
    code = (
        "import importlib.util, sys; s = importlib.util.spec_from_file_location('library', sys.argv[1]); "
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
        "bad = sorted(k for k in sys.modules if k.split('.')[0] in ('app', 'src', 'numpy', 'bpy', 'pxr', "
        "'huggingface_hub')); print(bad)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code, str(path)],
        capture_output=True,
        text=True,
        check=True,
        cwd=tempfile.gettempdir(),
    )
    assert out.stdout.strip() == "[]", out


if __name__ == "__main__":
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} passed")
