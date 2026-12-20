"""Charge management (undo, x, right-click) and interior charges, in a real browser. Starts its own server on port 7883.
Run: python -m tests.test_boom_charges_browser"""
import os

from tests.test_boom_browser import with_page

PORT = 7883
SHOTS = os.environ.get("BOOM_SHOTS", "")  # directory for screenshots (skipped when empty)


def shot(page, name):
    if SHOTS:
        os.makedirs(SHOTS, exist_ok=True)
        page.screenshot(path=os.path.join(SHOTS, f"wp-b-{name}.png"))


def state(page):
    return page.evaluate("({n: boom.scene.charges.length, m: boom.markers().length, chips: document.querySelectorAll('#slot-charges .chip').length,"
                         " attached: boom.markers().every(m => m.attached)})")


# the camera has stopped (OrbitControls damping): points sampled now stay valid for the later clicks
WAIT_STILL = """() => { const r = boom.ray(300, 300), k = JSON.stringify([...r.o, ...r.d].map(v => Math.round(v * 1e5))), same = window.__ray === k; window.__ray = k;
  window.__still = same ? (window.__still || 0) + 1 : 0; return window.__still >= 10; }"""


def assert_sync(page, n):
    s = state(page)
    assert s["n"] == s["m"] == s["chips"] == n and s["attached"], (n, s)


def run_checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    # wait until the camera has stopped (OrbitControls damping, canvas resize): the sampled points must not depend on timing
    page.wait_for_function("""() => { const k = JSON.stringify(boom.ray(300, 300)), same = window.__ray === k; window.__ray = k;
      window.__still = same ? (window.__still || 0) + 1 : 0; return window.__still >= 10; }""", polling=100, timeout=30000)
    # screen points where the object is under the pointer (the TV lies flat, most chunks are tiny or hidden)
    # (sampled inside the canvas rect: the bottom banner covers the rest of the window)
    pts = page.evaluate("""() => { const out = [], r = document.querySelector('#stage canvas').getBoundingClientRect();
      for (let y = Math.ceil(r.top + 20); y < r.bottom - 20; y += 10) for (let x = Math.ceil(r.left + 20); x < r.right - 20; x += 10) {
      const h = boom.rayHits(x, y); if (h.length >= 2) out.push([x, y]); } return out; }""")
    assert len(pts) > 20, len(pts)
    spots = [pts[len(pts) // 6], pts[len(pts) // 2], pts[5 * len(pts) // 6]]

    # Undo with nothing placed is harmless (button disabled, shortcut and API do nothing)
    assert page.evaluate("boom.undo()") is False
    page.keyboard.press("Control+z")
    assert page.is_disabled("#slot-charges .ch-undo")
    assert_sync(page, 0)

    # three surface charges by real clicks; each removal path removes exactly one
    for x, y in spots:
        page.mouse.click(x, y)
    assert_sync(page, 3)
    page.click("#slot-charges .ch-undo")  # Undo button
    assert_sync(page, 2)
    page.keyboard.press("Control+z")  # Ctrl+Z
    assert_sync(page, 1)
    page.evaluate("boom.undo()")
    assert_sync(page, 0)

    # x on a chip removes that charge only; right click on a marker removes it; right drag does not
    for i, (x, y) in enumerate(spots):
        page.evaluate("([x, y]) => boom.placeAt(x, y)", [x, y])
        page.evaluate("boom.scene.charges[boom.scene.charges.length - 1].yield = " + str(0.1 + i / 4))
    assert_sync(page, 3)
    page.hover("#slot-charges .chip:nth-child(2)")
    page.click("#slot-charges .chip:nth-child(2) .x")
    assert_sync(page, 2)
    assert [round(c["yield"], 2) for c in page.evaluate("boom.scene.charges")] == [0.1, 0.6]
    x, y = page.evaluate("boom.markerScreen(0)")
    page.mouse.move(x, y)
    page.mouse.down(button="right")
    page.mouse.move(x + 30, y + 10, steps=3)
    page.mouse.up(button="right")
    assert_sync(page, 2)  # dragged: pan only
    x, y = page.evaluate("boom.markerScreen(0)")
    page.mouse.click(x, y, button="right")
    assert_sync(page, 1)
    x, y = page.evaluate("boom.markerScreen(0)")
    page.mouse.click(x, y)  # left click on a marker still removes it
    assert_sync(page, 0)

    page.evaluate("() => { window.__still = 0; }")
    page.wait_for_function(WAIT_STILL, polling=100, timeout=30000)  # the right drag panned the camera
    # Inside placement along a real click ray. The right drag above panned the camera, which is still gliding: the
    # point is sampled again in the same task as the click, so the camera cannot move in between.
    r = page.evaluate("""() => { const pts = [], c = document.querySelector('#stage canvas').getBoundingClientRect();
      for (let y = Math.ceil(c.top + 20); y < c.bottom - 20; y += 10) for (let x = Math.ceil(c.left + 20); x < c.right - 20; x += 10) {
        if (boom.rayHits(x, y).length >= 2) pts.push([x, y]); }
      const [x, y] = pts[pts.length >> 1];
      return {x, y, hits: boom.rayHits(x, y), ray: boom.ray(x, y), ok: boom.placeAt(x, y, {inside: true})}; }""")
    x, y = r["x"], r["y"]
    hits, ray = r["hits"], r["ray"]  # sampled in the same task as the click: the camera cannot move in between
    assert r["ok"]
    assert_sync(page, 1)
    c = page.evaluate("boom.scene.charges[0]")
    assert c["inside"] is True
    mk = page.evaluate("boom.markers()[0]")
    assert mk["inside"] and mk["depthTest"] is False and mk["renderOrder"] >= 900, mk
    box = page.evaluate("boom.sceneBox()")
    w = mk["world"]
    t = sum((w[i] - ray["o"][i]) * ray["d"][i] for i in range(3))  # distance along the ray
    assert hits[0] < t < max(h for h in hits if h > hits[0] + 0.002), (hits, t)
    assert all(box[0][i] - 1e-6 <= w[i] <= box[1][i] + 1e-6 for i in range(3)), (w, box)
    # the ray from the camera through the marker's world point is the click ray: distance off the ray ~ 0
    off = max(abs(w[i] - (ray["o"][i] + ray["d"][i] * t)) for i in range(3))
    assert off < 1e-4, off
    n_local = c["normal"]
    assert abs(sum(v * v for v in n_local) - 1) < 1e-3
    # X-ray: the marker's pixels differ from the same view without it, although the shell is in front
    mx, my = page.evaluate("boom.markerScreen(0)")
    clip = {"x": mx - 6, "y": my - 6, "width": 12, "height": 12}
    page.wait_for_timeout(300)
    with_marker = page.screenshot(clip=clip)
    page.evaluate("boom.undo()")
    page.wait_for_timeout(300)
    without = page.screenshot(clip=clip)
    assert with_marker != without, "inside marker is hidden by the shell"
    assert_sync(page, 0)
    # clicking where an inside marker is hidden behind the shell removes it (priority over the shell), in either mode
    assert page.evaluate("([x, y]) => boom.placeAt(x, y, {inside: true})", [x, y]), "no inside charge at the sampled point"
    mx, my = page.evaluate("boom.markerScreen(0)")
    assert page.evaluate("([x, y]) => boom.placeAt(x, y, {inside: false})", [mx, my])
    assert_sync(page, 0)

    # key I toggles; a real click in Inside mode places an inside charge; hover ghost does not break anything
    page.keyboard.press("i")
    assert "on" in page.get_attribute("[data-place=inside]", "class")
    page.mouse.move(x, y)
    page.wait_for_timeout(200)
    page.mouse.click(x, y)
    assert_sync(page, 1)
    assert page.evaluate("boom.scene.charges[0].inside") is True
    page.select_option("#ctype", "shaped")
    page.keyboard.press("i")
    page.mouse.click(x + 40, y + 10)
    s = state(page)
    assert s["n"] == 2 and page.evaluate("boom.scene.charges[1].inside") is None, s
    page.mouse.move(5, 5)
    page.hover("#slot-charges .chip:nth-child(1)")  # hover highlights the 3D marker
    page.wait_for_timeout(300)
    shot(page, "aim-surface-and-inside")
    page.evaluate("boom.undo(); boom.undo()")

    # inside charge: detonate, bodies break, nothing falls through; a rerun reproduces the same poses
    page.evaluate("([x, y]) => boom.placeAt(x, y, {inside: true})", [x, y])
    page.evaluate("boom.detonate(); boom.finish()")
    st = page.evaluate("boom.stats()")
    assert st["bodies"] > 1 and page.evaluate("boom.minY()") > -0.1, st
    first = page.evaluate("boom.poses()")
    page.evaluate("boom.rerun().then(() => boom.finish())")
    assert page.evaluate("boom.poses()") == first, "a rerun with an inside charge differs"
    print(f"  inside charge: {st['bodies']} bodies, a rerun reproduces the poses")

    # regression: debris must not sink through the floor. Inside charges at fixed chunk-local points of the flat TV's glass
    # (c0: thickness along local x, 0..0.1 m): both faces, near the lower edge and the side, one that once dropped a plate
    # through the floor (minY -365 m). The floor guard keeps every body's centre above -5 cm (game-plan.md 11: 2-3 cm).
    for pt in ([0.05, 0.2, 0.4], [0.02, 0.2, -0.4], [0.08, 0.2, 0.0], [0.02, 0.5, 0.0], [0.05, 0.5, 0.0], [0.08, 0.2, 0.4]):
        sc = {"seed": 42, "objects": [{"id": "obj1", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}}],
              "charges": [{"object": "obj1", "chunk": "c0", "point": pt, "normal": [1, 0, 0], "type": "blast", "yield": 0.5, "inside": True}]}
        assert page.evaluate("s => boom.openScene(s)", sc)
        page.evaluate("boom.detonate(); boom.finish()")
        low = page.evaluate("boom.minY()")
        assert low > -0.05, (pt, low)
    print("  inside charges at fixed points: nothing below the floor")

    # scene validation of the new field
    assert page.evaluate("s => boom.openScene(s)", {"seed": 1, "objects": [{"id": "a", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}}],
                                                    "charges": [{"object": "a", "chunk": "c0", "point": [0, 0, 0], "normal": [0, 1, 0], "type": "blast", "yield": 1, "inside": 1}]}) is False


def test_charges_browser():
    with_page(run_checks, PORT)


if __name__ == "__main__":
    test_charges_browser()
    print("ok test_charges_browser")
