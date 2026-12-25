"""Checks for the game's asset catalog (data/catalog.db search and sync); no network: the repo listing is a fake.
Run: python -m tests.test_boom_library (also pytest-compatible)."""
from app.boom import library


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
