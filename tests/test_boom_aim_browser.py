"""Aim feedback and the goal in the scene (app/boom/web/aim.js, goalviz.js) with real mouse moves and clicks.
Needs data/monitor_c01, data/misc_pole_bamboo_a01 and `playwright`. Run: python -m tests.test_boom_aim_browser (port 7898).
Screenshots go to $BOOM_SHOTS when it is set."""

import math
import os

from tests.test_boom_browser import CHARGE, with_page

PORT = 7898
SHOTS = os.environ.get("BOOM_SHOTS", "")
NO_CHARGE_TIP = "Place a charge on the object first"

# the camera has stopped (OrbitControls damping): screen points sampled now stay valid for the clicks that follow
STILL = """() => { const k = boom._view().camera.matrixWorld.elements.map(v => Math.round(v * 1e5)).join(), same = window.__cam === k;
  window.__cam = k; window.__still = same ? (window.__still || 0) + 1 : 0; return window.__still >= 10; }"""


def shot(page, name):
    if SHOTS:
        os.makedirs(SHOTS, exist_ok=True)
        page.screenshot(path=os.path.join(SHOTS, f"aim-{name}.png"))


def still(page):
    page.evaluate("() => { window.__still = 0; }")
    page.wait_for_function(STILL, polling=100, timeout=30000)


def aim(page):
    return page.evaluate("boom.aim()")


def n_charges(page):
    return page.evaluate("boom.scene.charges.length")


def open_level(page, lid):
    page.evaluate("id => boom.openLevel(id)", lid)
    page.wait_for_function(
        "id => boom.mode === 'aim' && document.getElementById('level').value === id",
        arg=lid,
        timeout=60000,
    )
    still(page)


def empty_spot(page):
    """A canvas point with nothing to aim at (no object within the snapping distance): open floor."""
    return page.evaluate("""() => { const r = document.querySelector('#stage canvas').getBoundingClientRect();
      for (const [fx, fy] of [[0.1, 0.85], [0.9, 0.85], [0.1, 0.6], [0.9, 0.6], [0.5, 0.95]]) {
        const x = r.left + fx * r.width, y = r.top + fy * r.height;
        if (!boom.aimAt(x, y) && boom.rayHits(x, y).length === 0) return [x, y]; }
      return null; }""")


def pulse(page):
    return "aim-ready" in (page.get_attribute("#detonate", "class") or "")


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    still(page)

    # no charge yet: Detonate is disabled and says why, no pulse
    assert (
        page.is_disabled("#detonate")
        and page.get_attribute("#detonate", "title") == NO_CHARGE_TIP
    )
    assert not pulse(page)

    # hover over the monitor: the object is tinted, a ghost charge and the reach sphere show, crosshair cursor
    x, y = page.evaluate("boom.screenPoint('obj1')")
    page.mouse.move(x - 30, y)
    page.mouse.move(x, y, steps=3)
    page.wait_for_function(
        "(a => a.hover && a.hover.object === 'obj1' && a.ghostVisible)(boom.aim())",
        timeout=5000,
    )
    a = aim(page)
    assert (
        a["tinted"] > 0
        and a["reach"]["type"] == "sphere"
        and a["cursor"] == "crosshair"
    ), a
    assert (
        abs(
            a["reach"]["r"]
            - page.evaluate(
                "boom.reachOf(Number(document.getElementById('yield').value))"
            )
        )
        < 1e-9
    )
    r_half = a["reach"]["r"]
    page.evaluate(
        "() => { const el = document.getElementById('yield'); el.value = 1.0; el.dispatchEvent(new Event('input')); }"
    )
    page.mouse.move(x + 1, y)
    page.wait_for_function(
        "r => (a => a.reach && a.reach.r > r * 1.2)(boom.aim())",
        arg=r_half,
        timeout=5000,
    )  # follows the Yield
    page.wait_for_timeout(300)
    shot(page, "hover-ghost")
    page.select_option("#ctype", "shaped")
    page.mouse.move(x, y)
    page.wait_for_function(
        "(a => a.reach && a.reach.type === 'cone')(boom.aim())", timeout=5000
    )
    page.select_option("#ctype", "blast")
    page.evaluate("document.activeElement.blur()")

    # empty floor: nothing highlighted, no ghost
    fx, fy = empty_spot(page)
    page.mouse.move(fx, fy, steps=3)
    page.wait_for_function(
        "(a => !a.hover && !a.ghostVisible && !a.tinted)(boom.aim())", timeout=5000
    )

    # a click on the floor: a cue and a message, no charge
    page.mouse.click(fx, fy)
    assert n_charges(page) == 0
    assert "No object there" in page.inner_text("#msg"), page.inner_text("#msg")
    a = aim(page)
    assert a["misses"] == 1 and a["missCue"], a
    shot(page, "miss")

    # an orbit drag starting on the floor is no click: no message, no count
    page.mouse.move(fx, fy)
    page.mouse.down()
    page.mouse.move(fx + 60, fy - 10, steps=4)
    page.mouse.up()
    assert aim(page)["misses"] == 1 and n_charges(page) == 0
    still(page)

    # an exact click on the monitor places a charge; Detonate pulses and its tooltip changes
    x, y = page.evaluate("boom.screenPoint('obj1')")
    assert page.evaluate("([x, y]) => boom.aimAt(x, y).exact", [x, y])
    page.mouse.click(x, y)
    assert n_charges(page) == 1
    assert (
        pulse(page)
        and not page.is_disabled("#detonate")
        and page.get_attribute("#detonate", "title") != NO_CHARGE_TIP
    )
    # an exact click on that marker still removes it; the pulse goes with the last charge
    mx, my = page.evaluate("boom.markerScreen(0)")
    page.mouse.move(mx, my)
    page.wait_for_function(
        "(a => a.hover && a.hover.marker && !a.ghostVisible)(boom.aim())", timeout=5000
    )  # no ghost over a charge
    page.mouse.click(mx, my)
    assert n_charges(page) == 0 and not pulse(page)
    assert page.get_attribute("#detonate", "title") == NO_CHARGE_TIP

    # the Move tool: no ghost, and its click selects instead of placing
    page.keyboard.press("m")
    page.mouse.move(x + 2, y + 2)
    page.mouse.move(x, y)
    page.wait_for_timeout(300)
    assert page.evaluate("boom.ghostVisible()") is False and not aim(page)["hover"]
    page.mouse.click(x, y)
    assert n_charges(page) == 0
    page.keyboard.press("c")

    # sandbox: no goal in the scene
    a = aim(page)
    assert (
        a["rings"] == [] and a["labels"] == [] and page.inner_html("#goal-tags") == ""
    ), a

    # Runaway piece: a click a few pixels beside the thin pole places a charge on it
    open_level(page, "runaway_wheel")
    a = aim(page)
    assert [(r["object"], r["radius"], r["role"]) for r in a["rings"]] == [
        ("pole1", 3, "target")
    ], a["rings"]
    assert [(t["object"], t["role"]) for t in a["labels"]] == [("pole1", "target")], a[
        "labels"
    ]
    near = page.evaluate("""() => { const r = document.querySelector('#stage canvas').getBoundingClientRect(), on = [];
      for (let y = r.top + 10; y < r.bottom - 10; y += 6) for (let x = r.left + 10; x < r.right - 10; x += 6) if (boom.rayHits(x, y).length) on.push([x, y]);
      const [px, py] = on[on.length >> 1];
      for (let d = 5; d <= 9; d++) for (let k = 0; k < 16; k++) {
        const x = px + d * Math.cos(k * Math.PI / 8), y = py + d * Math.sin(k * Math.PI / 8);
        if (!boom.rayHits(x, y).length) return {x, y, px, py, n: on.length, far: on[Math.max(on.length >> 3, 0)]}; }
      return null; }""")
    assert near and near["n"] > 3, near
    hit = page.evaluate("([x, y]) => boom.aimAt(x, y)", [near["x"], near["y"]])
    assert hit and hit["object"] == "pole1" and hit["exact"] is False, hit
    page.mouse.move(near["x"], near["y"])
    page.wait_for_function(
        "(a => a.hover && a.hover.object === 'pole1' && a.ghostVisible)(boom.aim())",
        timeout=5000,
    )
    page.mouse.click(near["x"], near["y"])
    assert (
        n_charges(page) == 1
        and page.evaluate("boom.scene.charges[0].object") == "pole1"
    )
    print(
        f"  pole hit {math.dist((near['x'], near['y']), (near['px'], near['py'])):.1f} px beside an exact hit"
    )
    # the level's cap: a click says so and adds nothing
    assert page.evaluate(CHARGE, ["pole1", "c0", "blast", 0.5])
    page.mouse.click(*near["far"])  # on the pole, away from the charge just placed
    assert n_charges(page) == 2 and "At most 2 charges" in page.inner_text("#msg"), (
        page.inner_text("#msg")
    )

    # Surgical strike: tags tv1 (keep in place) and tv2 (target); a ring for tv1's 0.5 m (tv2's goal has no radius)
    open_level(page, "surgical")
    a = aim(page)
    assert sorted((t["object"], t["role"]) for t in a["labels"]) == [
        ("tv1", "keep"),
        ("tv2", "target"),
    ], a["labels"]
    assert all(t["visible"] for t in a["labels"]) and "tv1" in page.inner_text(
        "#goal-tags"
    )
    assert [(r["object"], r["radius"], r["role"], r["centre"]) for r in a["rings"]] == [
        ("tv1", 0.5, "keep", [-0.5, 0])
    ], a["rings"]
    page.mouse.move(5, 5)
    page.wait_for_timeout(300)
    shot(page, "surgical-goal")

    # after the run the rings and tags show the level's own goal results
    assert page.evaluate(CHARGE, ["tv2", "c0", "blast", 1.0])
    page.evaluate("boom.detonate()")
    page.evaluate("boom.finish()")
    page.wait_for_function("boom.mode === 'done'")
    goals = page.evaluate("boom.goals()")
    a = aim(page)
    assert a["tinted"] == 0
    for r in a["rings"]:
        assert r["state"] == ("pass" if goals[r["goal"]]["ok"] else "fail"), (r, goals)
    want = {"tv1": goals[1]["ok"], "tv2": goals[0]["ok"]}
    for t in a["labels"]:
        assert t["state"] == ("pass" if want[t["object"]] else "fail"), (t, goals)
    print(
        f"  surgical after the run: goals {[g['ok'] for g in goals]}, rings {[r['state'] for r in a['rings']]}, "
        f"tags {[(t['object'], t['state']) for t in a['labels']]}"
    )
    page.wait_for_timeout(300)
    shot(page, "surgical-done")
    # Reset: pending again; back to the sandbox: gone
    page.click("#reset")
    page.wait_for_function("boom.mode === 'aim'")
    assert all(r["state"] == "pending" for r in aim(page)["rings"])
    page.select_option("#level", "")
    page.wait_for_function(
        "boom.mode === 'aim' && !document.getElementById('level').value", timeout=60000
    )
    a = aim(page)
    assert (
        a["rings"] == [] and a["labels"] == [] and page.inner_html("#goal-tags") == ""
    ), a


def test_aim_browser():
    with_page(checks, PORT, viewport=(1280, 800))


if __name__ == "__main__":
    test_aim_browser()
    print("ok test_aim_browser")
