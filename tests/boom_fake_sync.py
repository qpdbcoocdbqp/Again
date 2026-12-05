"""TEST ONLY fake catalog sync, selected by BOOM_TEST_SYNC=tests.boom_fake_sync:fake_sync.
Behaviour comes from the file "<BOOM_CATALOG_DB>.mode": "fail" raises, anything else writes 3 rows. The job keeps running
until the test creates "<BOOM_CATALOG_DB>.go" (consumed here; at most 60 s), so the test decides when it ends instead of
racing a fixed sleep on a busy machine."""
import time
from contextlib import closing
from pathlib import Path

from src import catalog


def fake_sync() -> int:
    mode = Path(str(catalog.DB_PATH) + ".mode")
    kind = mode.read_text().strip() if mode.exists() else ""
    go = Path(str(catalog.DB_PATH) + ".go")
    for _ in range(600):
        if go.exists():
            go.unlink()
            break
        time.sleep(0.1)
    if kind == "fail":
        raise ConnectionError("simulated: cannot reach huggingface.co")
    rows = [(f"FAKE_{c}_a01", f"FAKE_{c}", "a01", 3, 3000, 2000, 0, 0, "2026-01-01T00:00:00+00:00") for c in "ABC"]
    with closing(catalog.connect()) as con, con:
        con.execute("DELETE FROM assets")
        con.executemany("INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)
