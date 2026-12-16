"""Move tool (drag / flip / turn an object) in a real browser. Run: python -m tests.test_boom_move_browser (port 7885)."""
import math
import os

from tests.test_boom_browser import CHARGE, tv_scene, with_page

PORT = 7885
SHOTS = r"C:\Users\qpdbc\AppData\Local\Temp\claude\s\394190608427\scratchpad\shots"
FLAT = "boom.poses().map(p => p.slice(1))"


def settled(page):
    page.wait_for_function("boom.mode === 'aim'", timeout=60000)
    awake = page.evaluate("boom.awake()")
    # monitor_c01's knob (button_03) sits on a revolute joint without friction and keeps spinning once nudged: each monitor may have one turning in place
    assert all(a["v"] < 0.1 for a in awake) and sum(a["w"] >= 1 for a in awake) <= len(page.evaluate("boom.scene.objects")), ("bodies still moving", awake)
    assert page.evaluate("boom.minY()") > -0.1


def box(page, oid="obj1"):
    return page.evaluate("id => boom.objectBox(id)", oid)


def shot(page, name):
    os.makedirs(SHOTS, exist_ok=True)
    page.screenshot(path=os.path.join(SHOTS, f"wp-d-{name}.png"))


def up_axis(page):
    """World direction of the asset's +Y axis (the TV's 'up') from the first body's quaternion."""
    x, y, z, w = page.evaluate("boom.poses()[0].slice(4)")
    return [2 * (x * y - z * w) * 0 + 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    settled(page)

    # validateScene rejects a non-unit rotation and accepts a unit one
    bad = {"seed": 1, "charges": [], "objects": [{"id": "a", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0, "rot": [0, 0, 0, 2]}}]}
    assert page.evaluate("s => boom.openScene(s)", bad) is False and "rot" in page.inner_text("#msg")
    settled(page)

    # a charge before moving; then a real mouse drag (Move tool)
    page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])
    m0 = page.evaluate("boom.markerWorld()[0]")
    page.keyboard.press("m")
    assert page.evaluate("document.body.dataset.tool") == "move"
    shot(page, "before-move")
    b0 = box(page)
    x, y = page.evaluate("boom.screenPoint('obj1')")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 60, y + 10, steps=6)
    page.mouse.move(x + 160, y + 20, steps=6)
    mid = box(page)  # preview during the drag, physics untouched
    assert abs(mid["center"][0] - b0["center"][0]) + abs(mid["center"][2] - b0["center"][2]) > 0.1, (b0, mid)
    page.mouse.up()
    settled(page)
    b1 = box(page)
    moved = math.dist([b1["center"][0], b1["center"][2]], [b0["center"][0], b0["center"][2]])
    assert moved > 0.1 and b1["min"][1] > -0.1, (b0, b1)
    # what was previewed is where it rests (within a few cm of settling)
    assert math.dist([b1["center"][0], b1["center"][2]], [mid["center"][0], mid["center"][2]]) < 0.1, (mid, b1)
    assert page.evaluate("boom.mode") == "aim" and page.evaluate("boom.scene.charges.length") == 1
    print(f"  mouse drag moved the TV {moved:.2f} m, rests at minY {b1['min'][1]:.3f}")
    shot(page, "after-move")

    # the charge marker moved with the object
    m1 = page.evaluate("boom.markerWorld()[0]")
    assert abs(m1[0] - m0[0]) + abs(m1[2] - m0[2]) > 0.1 and abs(m1[1] - m0[1]) < 0.1, (m0, m1)

    # detonating after the move works; a rerun reproduces it exactly
    page.evaluate("boom.detonate(); boom.finish()")
    st = page.evaluate("boom.stats()")
    assert st["bodies"] > 10 and page.evaluate("boom.minY()") > -0.1, st
    poses = page.evaluate("boom.poses()")
    page.evaluate("boom.rerun().then(() => boom.finish())")
    assert page.evaluate("boom.poses()") == poses, "a rerun after a move differs"
    print(f"  detonation after the move: {st['bodies']} bodies; rerun identical")

    # Flip (buttons act on the selected object): orientation changes, rests on the ground, charge stays attached
    page.click("#reset")
    settled(page)
    q0 = page.evaluate("boom.poses()[0].slice(4)")
    size0 = [round(v, 2) for v in box(page)["max"]]
    page.click("#slot-move [data-act=flip]")
    page.wait_for_function("boom.mode === 'aim'")
    settled(page)
    q1 = page.evaluate("boom.poses()[0].slice(4)")
    b2 = box(page)
    assert min(max(abs(a - c) for a, c in zip(q0, q1)), max(abs(a + c) for a, c in zip(q0, q1))) > 0.2, (q0, q1)
    assert b2["min"][1] > -0.1 and page.evaluate("boom.scene.objects[0].pose.rot") is not None, b2
    assert page.evaluate("boom.scene.charges.length") == 1
    print(f"  flip: box max before {size0}, after {[round(v, 2) for v in b2['max']]}; q {q0} -> {q1}")
    shot(page, "after-flip")
    mk = page.evaluate("boom.markerWorld()[0]")  # the marker is on the TV, wherever it lies now
    assert all(b2["min"][i] - 0.05 < mk[i] < b2["max"][i] + 0.05 for i in range(3)), (mk, b2)
    # a TV stood on its edge by a pose with rot rests on the ground too
    assert page.evaluate("boom.setPose('obj1', {pos: [0, 0, 0], yaw: 20, rot: [0.7071067811865476, 0, 0, 0.7071067811865476]})")
    settled(page)
    assert box(page)["min"][1] > -0.1

    # Turn and Reset pose
    page.click("#reset")
    settled(page)
    page.evaluate("boom.turn('obj1')")
    settled(page)
    assert abs(page.evaluate("boom.scene.objects[0].pose.yaw") % 360) > 1  # turned from the settled orientation
    page.click("#slot-move [data-act=reset]")
    settled(page)
    pose = page.evaluate("boom.scene.objects[0].pose")
    assert pose["yaw"] == 0 and pose["pos"] == [0, 0, 0] and "rot" not in pose, pose
    # Shift+drag turns the object in place
    b0 = box(page)
    x, y = page.evaluate("boom.screenPoint('obj1')")
    page.keyboard.down("Shift")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 80, y, steps=8)
    page.mouse.up()
    page.keyboard.up("Shift")
    settled(page)
    pose = page.evaluate("boom.scene.objects[0].pose")
    assert abs(pose["yaw"]) > 20, pose
    print(f"  shift-drag turned the object by {pose['yaw']:.0f} degrees")

    # Orbit still works on empty space with the Move tool
    cam0 = page.evaluate("boom.cameraPos()")
    page.mouse.move(960, 80)
    page.mouse.down()
    page.mouse.move(900, 80, steps=5)
    page.wait_for_timeout(300)
    page.mouse.up()
    assert page.evaluate("boom.cameraPos()") != cam0, "orbit did not work"

    # a rejected pose leaves the scene on the pose the simulation shows
    settled(page)
    pose0 = page.evaluate("boom.scene.objects[0].pose")
    assert page.evaluate("boom.setPose('obj1', {pos: [1, 0, 0], yaw: 5, rot: [0, 0, 0, 2]})") is False
    assert page.evaluate("boom.scene.objects[0].pose") == pose0, "pose not restored after a failed build"
    # a drag in progress when the scene is replaced ends cleanly (no exception, mode back to aim)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    x, y = page.evaluate("boom.screenPoint('obj1')")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 60, y + 10, steps=4)
    page.evaluate("s => boom.openScene(s)", tv_scene([{"id": "other", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}}]))
    settled(page)
    page.mouse.move(x + 90, y + 10, steps=3)
    page.mouse.up()
    page.wait_for_timeout(300)
    assert not errors and page.evaluate("boom.mode") == "aim", errors
    # the charge ghost is hidden once the Move tool is chosen from the keyboard
    page.keyboard.press("c")
    page.mouse.move(x, y)
    page.mouse.move(x + 3, y + 3)
    page.keyboard.press("m")
    page.wait_for_timeout(100)
    assert page.evaluate("boom.ghostVisible()") is False

    # two TVs: moving tv2 leaves tv1 alone
    a = {"id": "tv1", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}}
    # far apart: Flip tips tv2 by about its own length towards the camera-right axis and must not land on tv1
    b = {"id": "tv2", "asset": "monitor_c01", "pose": {"pos": [5, 0, 0], "yaw": 0}}
    page.evaluate("s => boom.openScene(s)", tv_scene([a, b]))
    settled(page)
    before = [p for p in page.evaluate("boom.poses()") if p[0].startswith("tv1/")]
    assert page.evaluate("boom.setPose('tv2', {pos: [5, 0, 1.0], yaw: 40})") is True
    settled(page)
    # tv1 is not moved: same bodies, poses within 2 cm / ~2 degrees. Not bit-identical: Rapier orders the contact
    # constraints of the whole world together, so where tv2 rests changes tv1's solver order, and tv1 (still rocking
    # slightly when the 5 s settle ends) lands up to ~1 cm differently. That was so before the room too (tv1 alone vs
    # next to a TV: 8.8 mm); the room's wall colliders only changed which tv2 poses happen to give the same order.
    def drift(now):
        assert [p[0] for p in now] == [p[0] for p in before], "tv1 broke up when tv2 moved"
        # the knob (button_03, chunk c18) spins on a frictionless joint whose axis is off its origin: its pose keeps changing
        return max(abs(x - y) for p, q in zip(now, before) if p[0] != "tv1/c18" for x, y in zip(p[1:], q[1:]))
    def tv1():
        return [p for p in page.evaluate("boom.poses()") if p[0].startswith("tv1/")]
    d_move = drift(tv1())
    assert before and d_move < 0.02, ("tv1 changed when tv2 moved", d_move)
    page.evaluate("boom.flip('tv2')")
    settled(page)
    d_flip = drift(tv1())
    assert d_flip < 0.02, ("tv1 changed when tv2 flipped", d_flip)
    print(f"  two TVs: tv1 stays put when tv2 moves / flips (largest pose change {max(d_move, d_flip) * 1000:.1f} mm)")


def test_move_browser():
    with_page(checks, PORT)


if __name__ == "__main__":
    test_move_browser()
    print("ok test_move_browser")
