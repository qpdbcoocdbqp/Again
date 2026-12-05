"""The Library dialog in a real browser (see tests/test_boom_browser.py for the setup). Needs data/TV_a01 and
data/IV_pole_b01 downloaded and data/catalog.db synced. Run: python -m tests.test_boom_library_browser (port 7884).
Set BOOM_SHOTS to a folder to save screenshots of the dialog."""
import os
from pathlib import Path

from tests.test_boom_browser import with_page

PORT = 7884


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    shots = os.environ.get("BOOM_SHOTS")

    page.click("#library-open")
    assert page.is_visible("#library-dialog")
    page.wait_for_function("document.querySelectorAll('#library-dialog li').length > 5")  # unfiltered catalog page
    page.fill("#library-dialog input[type=search]", "TV")
    page.wait_for_function("document.querySelector('#library-dialog li .lib-name')?.textContent.includes('TV')")
    page.wait_for_function("[...document.querySelectorAll('#library-dialog li')].every(li => li.querySelector('.lib-name').textContent.toLowerCase().includes('tv'))")
    row = page.locator("#library-dialog li", has_text="TV_a01").first
    assert "have" in row.get_attribute("class") and row.locator(".lib-have").inner_text() == "✓"
    assert row.locator("button.primary").inner_text() == "Load"
    assert "Re-download" in row.locator("button.lib-redo").get_attribute("title")  # repairs a broken download
    page.wait_for_function("(() => { const i = document.querySelector('#library-dialog li.have img'); return i && i.complete && i.naturalWidth > 0; })()")
    # a catalog entry that is not downloaded offers Download
    page.fill("#library-dialog input[type=search]", "hardware_bracket_largeCorner_a01")
    page.wait_for_function("document.querySelectorAll('#library-dialog li').length === 1")
    assert page.locator("#library-dialog li button:not(.lib-redo)").inner_text() in ("Download", "Load")
    box = page.locator("#library-dialog").bounding_box()
    assert 0 <= box["x"] and box["x"] + box["width"] <= 1000 and 0 <= box["y"] and box["y"] + box["height"] <= 700, box
    if shots:
        page.fill("#library-dialog input[type=search]", "TV")
        page.wait_for_function("document.querySelectorAll('#library-dialog li').length > 0 && !document.querySelector('#library-dialog li .lib-name').textContent.includes('hardware')")
        page.wait_for_timeout(500)
        page.screenshot(path=str(Path(shots) / "wp-c-dialog.png"))

    # Load: the dialog closes and the game opens that object
    page.fill("#library-dialog input[type=search]", "IV_pole_b01")
    page.wait_for_function("document.querySelectorAll('#library-dialog li').length === 1")
    page.locator("#library-dialog li", has_text="IV_pole_b01").locator("button.primary").click()
    assert not page.is_visible("#library-dialog")
    page.wait_for_function("boom.mode === 'aim' && boom.scene.objects.some(o => o.asset === 'IV_pole_b01')", timeout=120000)
    assert page.evaluate("document.getElementById('asset').value") == "IV_pole_b01"
    assert page.evaluate("boom.bodies()") == 22

    # Space on a focused button activates that button only: no Detonate (mode stays aim, the dialog opens)
    page.focus("#library-open")
    page.keyboard.press("Space")
    assert page.is_visible("#library-dialog") and page.evaluate("boom.mode") == "aim"
    page.click("#library-dialog .lib-close")
    # Load of a name the server does not list: error in the dialog, dialog stays open, menu intact
    page.click("#library-open")
    page.fill("#library-dialog input[type=search]", "IV_pole_b01")
    page.wait_for_function("document.querySelectorAll('#library-dialog li.have').length === 1")
    page.route("**/assets.json", lambda r: r.fulfill(json=[{"name": "TV_a01"}]))
    page.locator("#library-dialog li.have button.primary").click()
    page.wait_for_function("document.querySelector('#library-dialog .lib-status.error')")
    assert page.is_visible("#library-dialog") and page.evaluate("boom.mode") == "aim"
    page.unroute("**/assets.json")


def test_library_browser():
    with_page(checks, PORT)


if __name__ == "__main__":
    test_library_browser()
    print("ok test_library_browser")
