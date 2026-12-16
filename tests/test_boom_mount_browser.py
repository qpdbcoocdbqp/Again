"""Stacking and hanging objects (Move tool). Needs data/monitor_c01 and `playwright`; skipped otherwise.
Run: python -m tests.test_boom_mount_browser  (also pytest-compatible). Own server on port 7890."""
import math

from tests.test_boom_browser import CHARGE, with_page

PORT = 7890
SCENE = {"seed": 42, "charges": [], "objects": [
    {"id": "tv1", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}},
    {"id": "tv2", "asset": "monitor_c01", "pose": {"pos": [2, 0, 0], "yaw": 0}}]}


# the monitor stands 0.39 m tall on a 0.08 m foot and would topple off a stack: stacks use a flat pad stack (6 cm thick)
PAD = "consumable_absorbent_pad_stack_a01"
STACK = {"seed": 42, "charges": [], "objects": [
    {"id": "tv1", "asset": PAD, "pose": {"pos": [0, 0, 0], "yaw": 0}},
    {"id": "tv2", "asset": PAD, "pose": {"pos": [2, 0, 0], "yaw": 0}}]}


def apply(page, js):
    assert page.evaluate(js), js
    page.wait_for_function("boom.mode === 'aim'")


def box(page, obj):
    return page.evaluate("id => boom.objectBox(id)", obj)


def run_checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)

    # stack: putting tv2 down on tv1 leaves it resting on top (not falling through), and tv1 stays put
    assert page.evaluate("s => boom.openScene(s)", STACK)
    base = box(page, "tv1")
    c = base["center"]
    from_ = box(page, "tv2")["center"]
    apply(page, f"boom.moveBy('tv2', {c[0] - from_[0]}, {c[2] - from_[2]})")
    top, now = box(page, "tv2"), box(page, "tv1")
    assert top["center"][1] > now["center"][1] + 0.02 and top["min"][1] > 0.02, (now, top)
    # Turn recomputes the height from what is under the object, so it stays on the stack
    apply(page, "boom.turn('tv2')")
    assert box(page, "tv2")["min"][1] > 0.02
    # a third TV dropped on the two-high stack goes on top of both, not inside the upper one
    third = {"id": "tv3", "asset": PAD, "pose": {"pos": [-2.5, 0, 0], "yaw": 0}}
    assert page.evaluate("s => boom.openScene(s)", dict(STACK, objects=STACK["objects"] + [third]))
    for obj in ("tv2", "tv3"):
        a, b = box(page, "tv1")["center"], box(page, obj)["center"]
        apply(page, f"boom.moveBy('{obj}', {a[0] - b[0]}, {a[2] - b[2]})")
    tops = [box(page, o)["center"] for o in ("tv1", "tv2", "tv3")]
    assert tops[0][1] + 0.02 < tops[1][1] < tops[2][1] - 0.02 and abs(tops[2][0] - tops[0][0]) < 0.3, tops
    # Floor takes the top one down to free floor without disturbing the stack
    apply(page, "boom.mount('tv3', 'floor')")
    assert box(page, "tv3")["min"][1] < 0.02 and box(page, "tv2")["min"][1] > 0.02
    assert abs(box(page, "tv1")["center"][0] - tops[0][0]) < 0.05
    print(f"  stack: tv2 rested {top['min'][1]:.2f} m up on tv1; three high, then Floor takes the top one down")

    # a hung object dragged into a corner stays inside the room
    for where in ("ceiling", "wall"):
        assert page.evaluate("s => boom.openScene(s)", SCENE)
        apply(page, f"boom.mount('tv2', '{where}')")
        apply(page, "boom.moveBy('tv2', 20, 20)")
        b = box(page, "tv2")
        assert max(b["max"][0], b["max"][2]) < 6.001, (where, b)

    # on every wall the TV's screen (its local +x) faces into the room
    for x, z in ((3, 0), (-3, 0), (0, 3), (0, -3)):
        tv = {"id": "tv1", "asset": "monitor_c01", "pose": {"pos": [x, 0, z], "yaw": 0}}
        assert page.evaluate("s => boom.openScene(s)", {"seed": 42, "charges": [], "objects": [tv]})
        apply(page, "boom.mount('tv1', 'wall')")
        yaw = math.radians(page.evaluate("boom.scene.objects[0].pose.yaw"))
        assert math.cos(yaw) * x - math.sin(yaw) * z < -2, (x, z, math.degrees(yaw))  # front . outwards < 0

    for where in ("ceiling", "wall"):
        assert page.evaluate("s => boom.openScene(s)", SCENE)
        apply(page, f"boom.mount('tv2', '{where}')")
        hung = box(page, "tv2")
        pose = page.evaluate("boom.scene.objects[1].pose")
        assert pose["mount"] == where and hung["min"][1] > 0.5, (pose, hung)
        if where == "ceiling":
            assert abs(hung["max"][1] - 4) < 0.02, hung
        else:
            assert max(abs(hung["min"][0]), abs(hung["max"][0]), abs(hung["min"][2]), abs(hung["max"][2])) > 5.98, hung

        # a blast on the other object, far away, leaves it hanging
        assert page.evaluate(CHARGE, ["tv1", "c0", "blast", 0.2])
        page.evaluate("boom.detonate(); boom.finish()")
        assert box(page, "tv2")["min"][1] > hung["min"][1] - 0.05, f"{where}: a far blast tore it off"

        # a charge on it tears it off, reproducibly (from the cached settled world too)
        page.click("#clear")
        page.wait_for_function("boom.mode === 'aim' && !boom.scene.charges.length")
        assert page.evaluate(CHARGE, ["tv2", "c0", "blast", 2.0])
        page.evaluate("boom.detonate(); boom.finish()")
        low = box(page, "tv2")["min"][1]
        first = page.evaluate("boom.poses()")
        assert low < 0.2, f"{where}: still hanging at {low:.2f} m"
        page.evaluate("boom.clearSettleCache(); boom.rerun().then(() => boom.finish())")
        assert page.evaluate("boom.poses()") == first
        page.evaluate("boom.rerun().then(() => boom.finish())")
        assert page.evaluate("boom.poses()") == first
        print(f"  {where}: hung at {hung['min'][1]:.2f} m, holds a far blast, torn off by a charge on it")


def front(pose):
    """World direction of the asset's local +x (the TV's screen) for a scene pose (orientation = q_yaw(yaw) * rot)."""
    h = math.radians(pose.get("yaw", 0)) / 2
    a = (0.0, math.sin(h), 0.0, math.cos(h))
    b = pose.get("rot", [0, 0, 0, 1])
    x, y, z, w = (a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2])
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


def check_moves(page):
    """The move rules a player would expect."""
    def pose(i):
        return page.evaluate(f"boom.scene.objects[{i}].pose")

    # an object on the floor can be pushed right up to a wall
    assert page.evaluate("s => boom.openScene(s)", SCENE)
    apply(page, "boom.moveBy('tv1', 20, 0)")
    assert box(page, "tv1")["max"][0] > 5.9, box(page, "tv1")

    # what lies on an object goes along when it is moved or turned
    assert page.evaluate("s => boom.openScene(s)", STACK)
    a, b = box(page, "tv1")["center"], box(page, "tv2")["center"]
    apply(page, f"boom.moveBy('tv2', {a[0] - b[0]}, {a[2] - b[2]})")
    for act in ("boom.moveBy('tv1', -2, 1)", "boom.turn('tv1')"):
        apply(page, act)
        lo, up = box(page, "tv1"), box(page, "tv2")
        assert up["min"][1] > lo["max"][1] - 0.05 and math.dist(lo["center"][::2], up["center"][::2]) < 0.3, (act, lo, up)
    print("  floor: pushed against a wall; a stack moves and turns as one")

    # a wall-hung object goes up / down / sideways on its wall, and onto another wall facing the room
    assert page.evaluate("s => boom.openScene(s)", SCENE)
    apply(page, "boom.mount('tv2', 'wall')")
    apply(page, "boom.moveTo('tv2', [6, 2.6, 1])")
    b = box(page, "tv2")
    assert abs(b["center"][1] - 2.6) < 0.03 and abs(b["center"][2] - 1) < 0.03 and b["max"][0] > 5.98, b
    apply(page, "boom.moveTo('tv2', [-1, 1.2, -6])")
    b, p = box(page, "tv2"), pose(1)
    assert b["min"][2] < -5.98 and abs(b["center"][1] - 1.2) < 0.03 and front(p)[2] > 0.99, (b, p)
    # Turn spins it in the wall's plane (still flat on the wall); Flip turns its back to the room
    apply(page, "boom.turn('tv2')")
    b, p = box(page, "tv2"), pose(1)
    assert b["min"][2] < -5.98 and b["max"][2] - b["min"][2] < 0.2 and front(p)[2] > 0.99, (b, p)
    apply(page, "boom.flip('tv2')")
    b, p = box(page, "tv2"), pose(1)
    assert b["min"][2] < -5.98 and front(p)[2] < -0.99, (b, p)
    # held near a corner: the wall the pointer is on decides, even if the grab offset reaches past the corner
    apply(page, "boom.moveTo('tv2', [6.3, 1.5, -6], 'z-')")
    b = box(page, "tv2")
    assert b["min"][2] < -5.98 and b["max"][0] < 6.001, b
    print("  wall: moved up and sideways, onto another wall facing the room; Turn in the wall's plane, Flip turns it round")

    # what lies on an object is not carried into another object: it stays behind and drops
    # (a TV hung low on the x+ wall: tv1 fits under it, tv2 lying on tv1 does not)
    hung = {"id": "tv3", "asset": "monitor_c01", "pose": {"pos": [4, 0, 0], "yaw": 0}}
    assert page.evaluate("s => boom.openScene(s)", dict(STACK, objects=STACK["objects"] + [hung]))
    apply(page, "boom.mount('tv3', 'wall')")
    h = box(page, "tv3")
    apply(page, f"boom.moveTo('tv3', [6, {box(page, 'tv1')['max'][1] + 0.05 + (h['max'][1] - h['min'][1]) / 2}, 0])")
    a, b = box(page, "tv1"), box(page, "tv2")
    apply(page, f"boom.moveBy('tv2', {a['center'][0] - b['center'][0]}, {a['center'][2] - b['center'][2]})")
    assert box(page, "tv2")["min"][1] > box(page, "tv1")["max"][1] - 0.05
    apply(page, "boom.moveBy('tv1', 20, 0)")
    a, b, h = box(page, "tv1"), box(page, "tv2"), box(page, "tv3")
    assert a["max"][0] > 5.9 and b["center"][0] < 1, (a, b)  # tv1 went under the hung TV, tv2 stayed behind
    assert not all(b["min"][k] < h["max"][k] - 0.01 and h["min"][k] < b["max"][k] - 0.01 for k in range(3)), (b, h)
    print("  a rider that would be pushed into another object stays behind")

    # dragging with the mouse: what the preview shows is what is built (a hung object does not settle: exactly)
    assert page.evaluate("s => boom.openScene(s)", SCENE)
    apply(page, "boom.mount('tv2', 'wall')")
    page.evaluate("""() => { boom.setTool('move'); const v = boom._view();
      v.camera.position.set(1.5, 1.5, 0); v.controls.target.set(6, 1.5, 0); v.controls.update(); }""")
    page.wait_for_timeout(500)
    before = box(page, "tv2")
    x, y = page.evaluate("boom.screenPoint('tv2')")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 40, y - 80, steps=8)
    preview = box(page, "tv2")
    page.mouse.up()
    page.wait_for_function("boom.mode === 'aim'")
    page.wait_for_timeout(300)
    after = box(page, "tv2")
    assert after["center"][1] > before["center"][1] + 0.2, (before, after)
    assert max(abs(u - v) for u, v in zip(preview["min"] + preview["max"], after["min"] + after["max"])) < 0.005, (preview, after)
    print(f"  mouse: dragged up {after['center'][1] - before['center'][1]:.2f} m on the wall; preview = result")


def test_mount_browser():
    with_page(lambda page, url: (run_checks(page, url), check_moves(page)), port=PORT)


if __name__ == "__main__":
    test_mount_browser()
    print("ok test_mount_browser")
