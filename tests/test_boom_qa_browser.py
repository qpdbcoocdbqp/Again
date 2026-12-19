"""Regressions found by playtesting the game (see .claude/skills/qa-game). Needs data/monitor_c01 and `playwright`.
Run: python -m tests.test_boom_qa_browser  (also pytest-compatible). Own server on port 7891."""
import json

from tests.test_boom_browser import CHARGE, with_page

PORT = 7891


def mode(page):
    return page.evaluate("boom.mode")


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)

    # the monitor is a monitor in the level texts
    for lv in json.loads(page.evaluate("fetch('/levels.json').then(r => r.text())")):
        assert " TV" not in lv["text"] and "TV's" not in lv["text"], (lv["id"], lv["text"])

    # Backspace resets during the explosion too, as the F1 help says (the Reset button already did)
    assert page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])
    page.keyboard.press("Space")
    page.wait_for_function("boom.mode === 'live'")
    page.keyboard.press("Backspace")
    page.wait_for_function("boom.mode === 'aim'", timeout=30000)
    assert page.evaluate("boom.scene.charges.length") == 1  # Reset keeps the charges (Clear charges removes them)

    # the status line and the hint follow the active tool
    hint = lambda: page.inner_text("#hint")
    hud = lambda: page.inner_text("#hud")
    assert "place a charge" in hint() and "place charges" in hud()
    page.keyboard.press("m")
    assert "Move tool" in hint() and "moving" in hud() and "place charges" not in hud(), (hint(), hud())
    page.keyboard.press("c")
    assert "place a charge" in hint() and "place charges" in hud(), (hint(), hud())

    # the seed does not leak from a level into the sandbox
    sandbox_seed = page.input_value("#seed")
    page.evaluate("boom.openLevel('glass_only')")
    page.wait_for_function("boom.mode === 'aim' && document.getElementById('seed').value === '7'")
    page.select_option("#level", "")
    page.wait_for_function("boom.mode === 'aim' && !document.getElementById('level').value")
    assert page.input_value("#seed") == sandbox_seed, (page.input_value("#seed"), sandbox_seed)

    # Escape closes the Library dialog also while the search box has the focus
    page.click("#library-open")
    page.fill("#library-dialog input[type=search]", "chair")
    page.keyboard.press("Escape")
    page.wait_for_function("!document.getElementById('library-dialog').open", timeout=5000)

    # the help names the same button the UI shows
    page.keyboard.press("F1")
    assert "Del clear charges" in page.inner_text("#hud")
    page.keyboard.press("F1")

    # an error message goes away by itself (it used to stay through Move, Flip, Turn ...)
    page.evaluate("boom.openLevel('glass_only')")
    page.wait_for_function("boom.mode === 'aim' && document.getElementById('seed').value === '7'")
    assert page.evaluate(CHARGE, ["tv1", "c0", "blast", 0.2])
    assert page.evaluate(CHARGE, ["tv1", "c1", "blast", 0.2]) is False
    assert "At most" in page.inner_text("#msg")
    page.wait_for_function("!document.getElementById('msg').textContent.includes('At most')", timeout=10000)
    page.select_option("#level", "")
    page.wait_for_function("boom.mode === 'aim' && !document.getElementById('level').value")

    # Play shows a pause symbol while the replay runs
    assert page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])
    page.evaluate("document.activeElement.blur()")  # keys typed into the level <select> do not reach the game
    page.keyboard.press("Space")
    page.wait_for_function("boom.mode === 'done'", timeout=60000)
    assert page.inner_text("#play") == "\u25b6"
    page.click("#play")
    assert page.inner_text("#play") != "\u25b6" or page.evaluate("boom.mode") == "done"
    page.wait_for_function("document.getElementById('play').textContent !== '\u25b6'", timeout=3000)
    page.click("#play")
    page.wait_for_function("document.getElementById('play').textContent === '\u25b6'", timeout=3000)
    page.keyboard.press("Backspace")
    page.wait_for_function("boom.mode === 'aim'")

    # the object and level dropdowns show their whole names (no 90 px stub)
    for sel in ("#asset", "#level"):
        box = page.locator(sel).bounding_box()
        assert box["width"] >= 130, (sel, box)


def small_window(page, url):
    """At 800x600 the main buttons are still on screen (a wider left column once pushed Detonate below the fold)."""
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    page.set_viewport_size({"width": 800, "height": 600})
    page.wait_for_timeout(400)
    for sel in ("#detonate", "#reset", "#library-open"):
        box = page.locator(sel).bounding_box()
        assert box and box["y"] + box["height"] <= 600, (sel, box)


def test_small_window():
    with_page(small_window, PORT + 1)


def test_qa_browser():
    with_page(checks, PORT)


if __name__ == "__main__":
    test_qa_browser()
    print("ok test_qa_browser")
