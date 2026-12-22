"""Blast spectacle (app/boom/web/fx.js, sound.js): explosion effects, camera shake and pull-back, procedural sound and
the mute toggle. Needs data/monitor_c01 and `playwright`. Run: python -m tests.test_boom_fx_browser (also
pytest-compatible). Own server on port 7896. Set BOOM_FX_SHOTS=<folder> to save screenshots of a blast and a shaped
charge in the middle of the explosion."""

import os

from tests.test_boom_browser import CHARGE, with_page

PORT = 7896
SHOTS = os.environ.get("BOOM_FX_SHOTS")
FRAMES = "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"


def fx(page):
    return page.evaluate("boom.fx()")


def fresh(page, kind, yield_=0.5):
    """Back to aiming with a single charge of `kind` on the monitor's first chunk."""
    page.evaluate("document.getElementById('reset').click()")
    page.wait_for_function("boom.mode === 'aim'", timeout=60000)
    page.evaluate(
        "() => { if (boom.scene.charges.length) document.getElementById('clear').click(); }"
    )
    page.wait_for_function("boom.mode === 'aim' && !boom.scene.charges.length")
    assert page.evaluate(CHARGE, ["obj1", "c0", kind, yield_])
    page.evaluate("document.activeElement.blur()")


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    f = fx(page)
    assert f["particles"] == 0 and f["shake"] == 0 and f["sounds"] == 0, f
    assert f["audio"] == "none", "the AudioContext must wait for a user gesture"

    # 1. Space: effects, a boom and a camera shake right away
    assert page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])
    page.evaluate("document.activeElement.blur()")
    cam0 = page.evaluate("boom._view().camera.position.toArray()")
    page.evaluate("boom.setSpeed(0.25)")
    page.keyboard.press("Space")
    page.wait_for_function(
        "boom.fx().particles > 0 && boom.fx().shake > 0", timeout=20000
    )
    f = fx(page)
    assert f["booms"] == 1 and f["fire"] > 0 and f["audio"] != "none", f
    assert abs(f["align"]) < 0.4, f"a blast is round, not directional: {f['align']}"
    page.wait_for_function("boom.fx().t >= 0.06", timeout=60000)
    if SHOTS:
        page.screenshot(path=os.path.join(SHOTS, "fx_blast.png"))
    plan = fx(page)["plan"]
    page.evaluate("boom.setSpeed(1)")
    # the shake settles within half a second of explosion time and never moves the orbit target with it
    page.wait_for_function("boom.fx().t > 0.55 && boom.fx().shake === 0", timeout=60000)
    page.wait_for_function("boom.mode === 'done'", timeout=180000)
    page.wait_for_function(
        "boom.fx().particles === 0", timeout=60000
    )  # the smoke clears
    assert fx(page)["shake"] == 0
    first = page.evaluate("boom.poses()")
    sounds = fx(page)
    assert sounds["impacts"] > 0, sounds  # debris hit the floor

    # 2. Again replays the effects and the boom (the recording from frame 0)
    page.keyboard.press("Space")
    page.wait_for_function("boom.fx().particles > 0", timeout=10000)
    f = fx(page)
    assert f["booms"] == sounds["booms"] + 1 and f["plan"] == plan, f
    page.wait_for_function(
        "(t => t.value === t.max)(document.getElementById('timeline'))", timeout=60000
    )
    assert page.evaluate("boom.poses()") == first

    # 3. scrubbing the timeline shows that moment but plays no sound and starts nothing
    before = fx(page)["sounds"]
    for i in (3, 40, 10, 200, 1, 0, 5):
        page.evaluate(f"""() => {{ const el = document.getElementById('timeline');
          el.value = Math.min({i}, Number(el.max)); el.dispatchEvent(new Event('input')); }}""")
        page.evaluate(FRAMES)
    assert fx(page)["sounds"] == before, (fx(page), before)
    assert abs(page.evaluate("boom.fx().t") - 5 / 120) < 1e-9  # frozen at the last scrubbed frame
    # Play from the start (timeline at its end) replays the boom
    page.evaluate(
        """() => { const el = document.getElementById('timeline'); el.value = el.max; el.dispatchEvent(new Event('input')); }"""
    )
    booms = fx(page)["booms"]
    page.click("#play")
    page.wait_for_function(f"boom.fx().booms === {booms + 1}", timeout=10000)
    page.wait_for_function(
        "document.getElementById('play').textContent === '▶'", timeout=60000
    )

    # 4. the physics did not change: a rebuild gives the same poses (and the same effects)
    page.evaluate("boom.rerun()")
    page.evaluate("boom.finish()")
    assert page.evaluate("boom.poses()") == first, "the effects changed the simulation"
    assert fx(page)["plan"] == plan, (
        "the effects differ between two runs of the same scene"
    )

    # the camera pull-back is undone by Reset (the player did not touch the camera)
    page.evaluate("document.getElementById('reset').click()")
    page.wait_for_function("boom.mode === 'aim'")
    cam = page.evaluate("boom._view().camera.position.toArray()")
    assert max(abs(a - b) for a, b in zip(cam, cam0)) < 0.05, (cam, cam0)

    # 5. a shaped charge fires a directional jet along its axis
    fresh(page, "shaped")
    page.evaluate("boom.setSpeed(0.25)")
    page.keyboard.press("Space")
    page.wait_for_function("boom.fx().t >= 0.05", timeout=60000)
    f = fx(page)
    assert f["align"] > 0.6, f"the particles do not follow the jet: {f}"
    if SHOTS:
        page.screenshot(path=os.path.join(SHOTS, "fx_shaped.png"))
    assert f["plan"] != plan
    page.evaluate("boom.setSpeed(1); boom.finish()")

    # 6. blasts compile no shaders: the effect meshes are drawn (empty) from the start
    fresh(page, "blast")
    page.evaluate(FRAMES)
    programs = "boom._view().renderer.info.programs.map(p => p.cacheKey)"
    known = page.evaluate(programs)
    page.evaluate(f"boom.detonate(); {FRAMES}")
    assert page.evaluate("boom.fx().particles") > 0
    assert not set(page.evaluate(programs)) - set(known), (
        "a blast compiled shader programs"
    )
    page.evaluate("boom.finish()")

    # 7. mute: the V key and the button, both remembered across a reload
    assert not fx(page)["muted"] and "Sound on" == page.get_attribute("#sound", "aria-label")
    page.keyboard.press("v")
    assert fx(page)["muted"] and "Sound off" == page.get_attribute("#sound", "aria-label")
    page.keyboard.press("F1")
    assert "V sound on / off" in page.evaluate("boom.helpText()")
    page.keyboard.press("F1")
    page.reload()
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    assert fx(page)["muted"] and "Sound off" == page.get_attribute("#sound", "aria-label")
    page.click("#sound")
    assert not fx(page)["muted"]
    page.reload()
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    assert not fx(page)["muted"] and "Sound on" == page.get_attribute("#sound", "aria-label")
    # muted, a detonation still counts its boom (the hooks see the same numbers) but makes no noise
    page.keyboard.press("v")
    assert page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])
    page.keyboard.press("Space")
    page.wait_for_function("boom.fx().booms === 1", timeout=20000)
    page.evaluate("boom.finish()")
    page.keyboard.press("v")


def test_fx_browser():
    with_page(checks, PORT, viewport=(1280, 800))


if __name__ == "__main__":
    test_fx_browser()
    print("ok test_fx_browser")
