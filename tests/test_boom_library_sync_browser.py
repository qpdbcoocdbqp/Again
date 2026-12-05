"""The Library dialog when the catalog is not synced, in a real browser. Uses a temp catalog DB (BOOM_CATALOG_DB) and a
fake sync that ends when the test says so (BOOM_TEST_SYNC, tests/boom_fake_sync.py), so data/catalog.db and the network are untouched.
Run: python -m tests.test_boom_library_sync_browser (port 7888). BOOM_SHOTS=<folder> saves sync-*.png screenshots."""
import os
import tempfile
from pathlib import Path

from tests.test_boom_browser import with_page

PORT = 7888
DLG = "#library-dialog"


def checks(page, url, db: Path, shots):
    mode, go = Path(str(db) + ".mode"), Path(str(db) + ".go")
    jobs_polled = []
    page.on("request", lambda r: jobs_polled.append(r.url) if "/jobs/" in r.url else None)
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    assert not db.exists()

    # 1. not synced: no list, a Sync button with the time warning, search harmless
    page.click("#library-open")
    page.wait_for_selector(f"{DLG} li.lib-empty button.primary")
    assert page.locator(f"{DLG} li.lib-empty button.primary").inner_text() == "Sync catalog"
    assert "1–2 minutes" in page.locator(f"{DLG} li.lib-empty p").inner_text()
    assert "not been synced" in page.inner_text(f"{DLG} .lib-status")
    assert page.locator(f"{DLG} li").count() == 1 and page.inner_text(f"{DLG} .lib-count") == ""
    assert not page.is_visible(f"{DLG} .lib-more")
    page.fill(f"{DLG} input[type=search]", "TV")
    page.wait_for_timeout(600)
    assert page.locator(f"{DLG} li.lib-empty button.primary").is_enabled() and page.locator(f"{DLG} li").count() == 1
    assert not db.exists(), "browsing the unsynced catalog must not create the database"
    page.fill(f"{DLG} input[type=search]", "")
    page.wait_for_timeout(400)
    if shots:
        page.screenshot(path=str(Path(shots) / "sync-1-not-synced.png"))

    # 2. failing sync: progress shows, the second click is the same job, the error is shown, the button works again
    mode.write_text("fail")
    page.click(f"{DLG} li.lib-empty button.primary")
    page.wait_for_function(rf"/catalog: syncing… \d+ s/.test(document.querySelector('{DLG} .lib-status').textContent)")
    assert page.locator(f"{DLG} li.lib-empty button.primary").is_disabled()  # no second click from the UI
    ids = page.evaluate("""async () => { const post = () => fetch('/catalog/sync', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'}).then(r => r.json());
        return [(await post()).job.id, (await post()).job.id, boom.library.job.id]; }""")
    assert len(set(ids)) == 1, ids
    page.wait_for_function(rf"/catalog: syncing… [1-9]\d* s/.test(document.querySelector('{DLG} .lib-status').textContent)")
    if shots:
        page.screenshot(path=str(Path(shots) / "sync-2-syncing.png"))
    go.touch()  # let the failing sync finish
    # close and reopen mid-sync: the progress is still there and polling is not doubled
    page.click(f"{DLG} .lib-close")
    assert not page.is_visible(DLG)
    page.click("#library-open")
    assert "syncing" in page.inner_text(f"{DLG} .lib-status") or "ConnectionError" in page.inner_text(f"{DLG} .lib-status")
    page.wait_for_function(f"document.querySelector('{DLG} .lib-status').classList.contains('error')", timeout=10000)
    text = page.inner_text(f"{DLG} .lib-status")
    assert "ConnectionError" in text and "cannot reach huggingface.co" in text, text
    btn = page.locator(f"{DLG} li.lib-empty button.primary")
    assert btn.is_enabled() and not db.exists()
    if shots:
        page.screenshot(path=str(Path(shots) / "sync-3-error.png"))

    # 3. working sync: list appears; a reload mid-sync is resumed by clicking Sync (same job)
    mode.write_text("ok")
    jobs_polled.clear()
    btn.click()
    page.wait_for_function(f"/syncing/.test(document.querySelector('{DLG} .lib-status').textContent)")
    page.reload()
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    page.click("#library-open")
    page.wait_for_selector(f"{DLG} li.lib-empty button.primary")
    page.click(f"{DLG} li.lib-empty button.primary")  # the server returns the running job
    page.wait_for_function(f"/syncing/.test(document.querySelector('{DLG} .lib-status').textContent)")
    jobs_polled.clear()  # one poll per second even after close/reopen/click: timers are not duplicated
    page.click(f"{DLG} .lib-close")
    page.click("#library-open")
    page.wait_for_timeout(3000)
    assert len(jobs_polled) <= 4, jobs_polled
    go.touch()  # let the sync finish
    page.wait_for_function(f"document.querySelectorAll('{DLG} li .lib-name').length === 3", timeout=25000)
    assert page.inner_text(f"{DLG} .lib-count") == "3 of 3"
    names = page.locator(f"{DLG} li .lib-name").all_inner_texts()
    assert names == ["FAKE_A_a01", "FAKE_B_a01", "FAKE_C_a01"], names
    assert "3 assets in the catalog" in page.inner_text(f"{DLG} .lib-status")
    assert page.locator(f"{DLG} li button:not(.lib-redo)").first.inner_text() == "Download"
    assert db.exists()
    if shots:
        page.screenshot(path=str(Path(shots) / "sync-4-synced.png"))
    # polling stops after the job ends and after closing (no timers left running)
    page.click(f"{DLG} .lib-close")
    jobs_polled.clear()
    page.wait_for_timeout(2500)
    assert jobs_polled == [], jobs_polled


def test_library_sync_browser():
    shots = os.environ.get("BOOM_SHOTS")
    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "catalog.db"
        os.environ["BOOM_CATALOG_DB"] = str(db)
        os.environ["BOOM_TEST_SYNC"] = "tests.boom_fake_sync:fake_sync"
        try:
            with_page(lambda page, url: checks(page, url, db, shots), PORT)
        finally:
            del os.environ["BOOM_CATALOG_DB"], os.environ["BOOM_TEST_SYNC"]


if __name__ == "__main__":
    test_library_sync_browser()
    print("ok test_library_sync_browser")
