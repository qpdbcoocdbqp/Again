"""Asset catalog for the explosion game: search data/catalog.db and refresh it from Hugging Face.

The native game (native/boom-core/src/library.rs) reads catalog.db itself and runs app.boom.library_cli to download an
asset and build its game data, or to refresh the catalog with `sync_catalog`.
"""
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

from huggingface_hub.utils import filter_repo_objects

from app.asset import list_assets
from src import catalog
from src.simready import download_patterns, repo_files

MAX_LIMIT = 200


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
