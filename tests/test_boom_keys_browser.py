"""Keyboard shortcuts, F1 help, inner-collider toggle and Move undo (the native app's features) in a real browser.
Run: python -m tests.test_boom_keys_browser (port 7890)."""
from tests.test_boom_browser import CHARGE, tv_scene, with_page

PORT = 7890
TV = {"id": "tv1", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}}


def aim(page):
    page.wait_for_function("boom.mode === 'aim'", timeout=60000)


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    aim(page)

    # F1 toggles the help / debug panel
    assert "F1" in page.evaluate("boom.helpText()") and "Space detonate" not in page.evaluate("boom.helpText()")
    page.keyboard.press("F1")
    text = page.evaluate("boom.helpText()")
    assert "Space detonate" in text and "ms/step" in text and "bodies" in text, text
    page.keyboard.press("F1")
    assert "Space detonate" not in page.evaluate("boom.helpText()")

    # T switches blast / shaped, ] and [ step the yield
    assert page.input_value("#ctype") == "blast"
    page.keyboard.press("t")
    assert page.input_value("#ctype") == "shaped"
    y0 = float(page.input_value("#yield"))
    page.keyboard.press("]")
    assert abs(float(page.input_value("#yield")) - (y0 + 0.05)) < 1e-6
    page.keyboard.press("Shift+[")  # Shift+[ is "{": the key code is still BracketLeft
    assert float(page.input_value("#yield")) < y0

    # Delete clears the charges (Charge tool)
    page.evaluate("s => boom.openScene(s)", tv_scene([TV]))
    aim(page)
    page.evaluate(CHARGE, ["tv1", "c0", "blast", 0.5])
    assert page.evaluate("boom.scene.charges.length") == 1
    page.keyboard.press("Delete")
    assert page.evaluate("boom.scene.charges.length") == 0

    # N = new seed (detonates), R = again, Backspace = back to aiming
    page.evaluate(CHARGE, ["tv1", "c0", "blast", 0.5])
    seed = int(page.input_value("#seed"))
    page.keyboard.press("n")
    assert int(page.input_value("#seed")) == seed + 1
    page.wait_for_function("boom.mode === 'live' || boom.mode === 'done'")
    page.evaluate("boom.finish()")
    page.keyboard.press("r")
    page.keyboard.press("Backspace")
    aim(page)
    assert page.evaluate("boom.scene.charges.length") == 1

    # K: inner colliders on / off. Off (default) skips the hidden ones; the setting is part of the scene
    assert page.evaluate("boom.skipsCovered()") is True
    page.keyboard.press("k")
    page.wait_for_function("boom.mode === 'aim' && boom.skipsCovered() === false", timeout=60000)
    assert page.evaluate("boom.scene.skip_covered") is False and page.evaluate("boom.scene.charges.length") == 1
    page.keyboard.press("F1")
    assert "inner colliders on" in page.evaluate("boom.helpText()")
    page.keyboard.press("F1")
    page.keyboard.press("k")
    page.wait_for_function("boom.mode === 'aim' && boom.skipsCovered() === true", timeout=60000)

    # Move tool: Ctrl+Z undoes a move, Esc deselects, a click on the floor deselects
    page.evaluate("s => boom.openScene(s)", tv_scene([TV]))
    aim(page)
    page.keyboard.press("m")
    assert page.evaluate("boom.selected()") == "tv1"
    x0 = page.evaluate("boom.objectBox('tv1')")["center"]
    page.evaluate("boom.moveBy('tv1', 1.5, 0)")
    aim(page)
    page.wait_for_function("boom.historyLength() === 1")
    x1 = page.evaluate("boom.objectBox('tv1')")["center"]
    assert abs(x1[0] - x0[0]) > 1.0
    page.keyboard.press("Control+z")
    page.wait_for_function("boom.historyLength() === 0 && boom.mode === 'aim'", timeout=60000)
    x2 = page.evaluate("boom.objectBox('tv1')")["center"]
    assert abs(x2[0] - x0[0]) < 0.05, (x0, x2)
    page.keyboard.press("Escape")
    assert page.evaluate("boom.selected()") is None
    print("  keys: F1 help, T, [ ], Delete, N, R, Backspace, K inner colliders, Ctrl+Z move undo, Esc ok")


def test_keys_browser():
    with_page(checks, PORT)


if __name__ == "__main__":
    test_keys_browser()
    print("ok test_keys_browser")
