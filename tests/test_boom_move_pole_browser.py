"""Move tool on the bamboo pole (one rigid body, 2.3 m long) in a real browser. Run: python -m tests.test_boom_move_pole_browser (port 7886).
Needs data/misc_pole_bamboo_a01 downloaded and `playwright` installed; skipped otherwise.
The old IV pole (22 jointed bodies: telescoping poles, swivelling middle pole) is gone from the catalog, so the joint checks that
belonged to it are gone too; the jointed monitor_c01 is covered by tests/test_boom_move_browser.py."""
import math
import os

from tests.test_boom_browser import CHARGE, tv_scene, with_page

PORT = 7886
SHOTS = r"C:\Users\qpdbc\AppData\Local\Temp\claude\s\394190608427\scratchpad\shots"
POLE = tv_scene([{"id": "pole", "asset": "misc_pole_bamboo_a01", "pose": {"pos": [0, 0, 0], "yaw": 0}}])


def settled(page):
    """The pole has landed: every body is at rest and nothing is under the ground."""
    page.wait_for_function("boom.mode === 'aim'", timeout=60000)
    awake = page.evaluate("boom.awake()")
    assert all(a["v"] < 0.1 and a["w"] < 1.5 for a in awake), ("bodies still moving", awake)
    assert page.evaluate("boom.minY()") > -0.05


def grab_point(page):
    """Client coordinates on the pole's mesh (a thin pole's box centre is mostly empty air): scan the screen around the
    object with the Move tool's own picking and take the hit closest to the middle of all hits."""
    pts = page.evaluate("""() => {
      const [cx, cy] = boom.screenPoint('pole'), hits = [];
      for (let x = cx - 250; x <= cx + 250; x += 10) for (let y = cy - 250; y <= cy + 250; y += 10) if (boom.pickAt(x, y) === 'pole') hits.push([x, y]);
      return hits;
    }""")
    assert len(pts) > 3, "no point of the pole found on screen"
    mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    return min(pts, key=lambda p: math.dist(p, (mx, my)))


def box(page):
    return page.evaluate("boom.objectBox('pole')")


def shot(page, name):
    os.makedirs(SHOTS, exist_ok=True)
    page.screenshot(path=os.path.join(SHOTS, f"pole-{name}.png"))


def xz_dist(a, b):
    return math.dist([a["center"][0], a["center"][2]], [b["center"][0], b["center"][2]])


def yaw_of_pose(page):
    return page.evaluate("boom.scene.objects[0].pose.yaw || 0")


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    assert page.evaluate("s => boom.openScene(s)", POLE)
    settled(page)
    assert page.evaluate("boom.bodies()") == 1
    b0 = box(page)
    print(f"  start: bamboo pole box {[round(v, 2) for v in b0['min']]} .. {[round(v, 2) for v in b0['max']]}")

    # a charge before moving, then a real mouse drag with the Move tool
    page.evaluate(CHARGE, ["pole", "c0", "blast", 0.5])
    m0 = page.evaluate("boom.markerWorld()[0]")
    page.keyboard.press("m")
    shot(page, "before-drag")
    x, y = grab_point(page)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 60, y + 10, steps=6)
    page.mouse.move(x + 160, y + 20, steps=6)
    mid = box(page)  # what the player sees at release
    assert xz_dist(mid, b0) > 0.3, (b0, mid)
    shot(page, "dragging")
    page.mouse.up()
    settled(page)
    b1 = box(page)
    assert xz_dist(b0, b1) > 0.3 and b1["min"][1] > -0.05, (b0, b1, mid)
    print(f"  drag: moved {xz_dist(b0, b1):.2f} m, centre at release vs settled {xz_dist(mid, b1) * 1000:.0f} mm")
    shot(page, "after-drag")
    m1 = page.evaluate("boom.markerWorld()[0]")
    assert math.dist([m1[0], m1[2]], [m0[0], m0[2]]) > 0.3, (m0, m1)  # the charge marker moved with the pole
    assert page.evaluate("boom.scene.charges.length") == 1

    # Shift+drag turns the pole about its vertical axis in place
    yaw0 = yaw_of_pose(page)
    page.keyboard.down("Shift")
    x, y = grab_point(page)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 90, y, steps=8)
    page.mouse.up()
    page.keyboard.up("Shift")
    settled(page)
    turned = (yaw_of_pose(page) - yaw0 + 180) % 360 - 180
    assert abs(turned) > 20, turned  # the pose records the turn
    print(f"  shift-drag: pose yaw changed by {turned:.1f} deg")

    # detonation after a move, and a rerun reproduces it exactly
    page.evaluate("boom.detonate(); boom.finish()")
    st = page.evaluate("boom.stats()")
    assert st["bodies"] > 1 and page.evaluate("boom.minY()") > -0.05, st
    poses = page.evaluate("boom.poses()")
    page.evaluate("boom.rerun().then(() => boom.finish())")
    assert page.evaluate("boom.poses()") == poses, "a rerun after a move differs"
    print(f"  detonation after the moves: {st['bodies']} bodies; rerun identical")

    # Turn: about 90 degrees; Flip: still on the ground; Reset pose: back to the plain pose
    page.click("#reset")
    settled(page)
    page.evaluate("boom.setPose('pole', {pos: [0, 0, 0], yaw: 0})")
    settled(page)
    page.click("#slot-move [data-act=turn]")
    settled(page)
    assert abs(abs(yaw_of_pose(page)) - 90) < 10, yaw_of_pose(page)
    page.click("#slot-move [data-act=flip]")
    settled(page)
    assert page.evaluate("boom.scene.objects[0].pose.rot") is not None
    assert box(page)["min"][1] > -0.05
    shot(page, "after-flip")
    page.click("#slot-move [data-act=reset]")
    settled(page)
    assert page.evaluate("boom.scene.objects[0].pose") == {"pos": [0, 0, 0], "yaw": 0}
    print("  turn about 90 deg, flip, reset pose: all rest on the ground")

    # settle is deterministic: the same moved scene opened twice gives identical poses
    page.evaluate("boom.flip('pole')")
    settled(page)
    page.evaluate("boom.turn('pole')")
    settled(page)
    moved = page.evaluate("structuredClone(boom.scene)")
    fresh = "s => { boom.clearSettleCache(); return boom.openScene(s); }"  # settle for real, not from the cache
    misses = page.evaluate("boom.settleCache().misses")
    page.evaluate(fresh, moved)
    first = page.evaluate("boom.poses()")
    page.evaluate(fresh, moved)
    assert page.evaluate("boom.settleCache().misses") == misses + 2
    assert page.evaluate("boom.poses()") == first, "the same moved scene settled differently"
    print("  the same moved scene opened twice settles to identical poses")


def test_move_pole_browser():
    with_page(checks, PORT)


if __name__ == "__main__":
    test_move_pole_browser()
    print("ok test_move_pole_browser")
