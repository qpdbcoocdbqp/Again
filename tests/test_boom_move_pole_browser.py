"""Move tool on the IV pole (22 jointed rigid bodies) in a real browser. Run: python -m tests.test_boom_move_pole_browser (port 7886).
Needs data/IV_pole_b01 downloaded and `playwright` installed; skipped otherwise."""
import math
import os

from tests.test_boom_browser import CHARGE, tv_scene, with_page

PORT = 7886
SHOTS = r"C:\Users\qpdbc\AppData\Local\Temp\claude\s\394190608427\scratchpad\shots"
POLE = tv_scene([{"id": "pole", "asset": "IV_pole_b01", "pose": {"pos": [0, 0, 0], "yaw": 0}}])

# Base-body frame, joint-anchor gaps and the lowest point of every collider-carrying body, from the physics world.
STATE_JS = """() => {
  const sim = boom._sim(), q4 = (r) => [r.x, r.y, r.z, r.w];
  const rot = (q, v) => { const [x, y, z, w] = q, [a, b, c] = v;
    const tx = 2 * (y * c - z * b), ty = 2 * (z * a - x * c), tz = 2 * (x * b - y * a);
    return [a + w * tx + y * tz - z * ty, b + w * ty + z * tx - x * tz, c + w * tz + x * ty - y * tx]; };
  const bodies = [...sim.bodies.values()];
  const base = bodies.find((w) => w.path.includes('body_01')), root = bodies[0];
  const world = (w, p) => { const t = w.rb.translation(), r = rot(q4(w.rb.rotation()), p); return [r[0] + t.x, r[1] + t.y, r[2] + t.z]; };
  let gap = 0, slide = 0;  // the telescoping top poles (prismatic, 0..0.41 m) legitimately slide apart: they are measured separately
  for (const j of sim.joints) {
    const a = j.joint.anchor1(), b = j.joint.anchor2();
    const pa = world(j.a, [a.x, a.y, a.z]), pb = world(j.b, [b.x, b.y, b.z]);
    const d = Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
    if (j.name.includes('topPole')) slide = Math.max(slide, d); else gap = Math.max(gap, d);
  }
  let geoMinY = Infinity;  // lowest visible vertex (the Box3 of rotated meshes is loose, so it cannot say whether anything is under the floor)
  for (const w of bodies) { const t = w.rb.translation(), q = q4(w.rb.rotation());
    for (const p of w.pieces) { const g = p.geom.pos; for (let i = 0; i < g.length; i += 3) geoMinY = Math.min(geoMinY, rot(q, [g[i], g[i + 1], g[i + 2]])[1] + t.y); } }
  const bt = base.rb.translation();
  return { n: bodies.length, joints: sim.joints.length, gap, slide, root: root.path, base: [bt.x, bt.y, bt.z], baseQ: q4(base.rb.rotation()),
           rootQ: q4(root.rb.rotation()), baseUp: rot(q4(base.rb.rotation()), [0, 1, 0]),
           maxCom: boom.maxY(), minY: boom.minY(), geoMinY };
}"""


def settled(page, lying=False):
    """The object has landed. Standing, every body is quiet except the three knobs (< 0.1 kg), which keep spinning at about
    4.5 rad/s even in the plain scene. Lying down, the free wheels dangling in the air keep spinning too (see report): only the
    heavy bodies (pole, base, container; >= 1 kg) must be at rest then."""
    page.wait_for_function("boom.mode === 'aim'", timeout=60000)
    awake = page.evaluate("boom.awake()")
    if lying:  # the wheels still swing and knock the pole a little (settling is capped at 5 s): "at rest" is v < 0.25 m/s, w < 3 rad/s
        assert all(a["v"] < 0.25 and a["w"] < 3 for a in awake if a["mass"] >= 1), ("heavy bodies still moving", awake)
    else:
        assert all(a["v"] < 0.1 and (a["w"] < 1.5 or a["mass"] < 0.1) for a in awake), ("bodies still moving", awake)


def grab_point(page):
    """Client coordinates on the pole's mesh (a thin pole's box centre is mostly empty air): scan the screen around the
    object with the Move tool's own picking and take the hit closest to the middle of all hits."""
    pts = page.evaluate("""() => {
      const [cx, cy] = boom.screenPoint('pole'), hits = [];
      for (let x = cx - 250; x <= cx + 250; x += 10) for (let y = cy - 250; y <= cy + 250; y += 10) if (boom.pickAt(x, y) === 'pole') hits.push([x, y]);
      return hits;
    }""")
    assert len(pts) > 5, "no point of the pole found on screen"
    mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    return min(pts, key=lambda p: math.dist(p, (mx, my)))


def box(page):
    return page.evaluate("boom.objectBox('pole')")


def state(page):
    return page.evaluate(STATE_JS)


def shot(page, name):
    os.makedirs(SHOTS, exist_ok=True)
    page.screenshot(path=os.path.join(SHOTS, f"pole-{name}.png"))


def yaw_of(q):
    return math.degrees(2 * math.atan2(q[1], q[3]))


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def angle_between(a, b):
    """Rotation angle (degrees) taking orientation a to orientation b."""
    rel = qmul(b, [-a[0], -a[1], -a[2], a[3]])
    return math.degrees(2 * math.atan2(math.hypot(*rel[:3]), abs(rel[3])))


def yaw_between(a, b):
    """Twist about the vertical axis (degrees, -180..180) of the rotation taking a to b."""
    rel = qmul(b, [-a[0], -a[1], -a[2], a[3]])
    yaw = math.degrees(2 * math.atan2(rel[1], rel[3]))
    return (yaw + 180) % 360 - 180


def xz_dist(a, b):
    return math.dist([a["center"][0], a["center"][2]], [b["center"][0], b["center"][2]])


def intact(page, label, lying=False):
    """22 bodies, 21 joints, joint anchors still together, nothing below the ground, everything quiet."""
    settled(page, lying)
    st = state(page)
    assert st["n"] == 22 and st["joints"] == 21, (label, st["n"], st["joints"])
    assert st["slide"] < 0.42, (label, "top pole slid beyond its limit", st["slide"])
    assert st["gap"] < (0.05 if lying else 0.01), (label, "joint anchors drifted apart", st["gap"])
    assert st["geoMinY"] > -0.05 and st["minY"] > -0.05, (label, "something is under the ground", st["geoMinY"], st["minY"])
    return st


def standing(st, b):
    assert st["baseUp"][1] > 0.99 and b["max"][1] - b["min"][1] > 1.6 and st["maxCom"] > 0.8, (st, b)


def lying(st, b):
    assert abs(st["baseUp"][1]) < 0.2 and b["max"][1] < 1.0 and st["geoMinY"] > -0.05, (st, b)


def twist(st):
    """Angle between the root body (middle pole) and the base body, which only a joint about the pole axis can change."""
    return angle_between(st["baseQ"], st["rootQ"])


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    assert page.evaluate("s => boom.openScene(s)", POLE)
    s0 = intact(page, "start")
    b0 = box(page)
    standing(s0, b0)
    print(f"  start: root body {s0['root'].rsplit('/', 1)[1]}, root-vs-base twist {twist(s0):.2f} deg, joint gap {s0['gap'] * 1000:.2f} mm")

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
    s1 = intact(page, "after drag")
    b1 = box(page)
    standing(s1, b1)
    jump = xz_dist(mid, b1)
    dyaw = yaw_between(s0["baseQ"], s1["baseQ"])
    assert jump < 0.1 and abs(dyaw) < 3 and abs(b1["center"][1] - mid["center"][1]) < 0.05, (mid, b1, dyaw)
    assert xz_dist(b0, b1) > 0.3 and twist(s1) < 20, (xz_dist(b0, b1), twist(s1), b0, b1, mid)
    print(f"  drag: moved {xz_dist(b0, b1):.2f} m; centre at release vs settled {jump * 1000:.0f} mm (dy {(b1['center'][1] - mid['center'][1]) * 1000:.0f} mm), "
          f"base yaw change {dyaw:.2f} deg, tilt {math.degrees(math.acos(min(1, s1['baseUp'][1]))):.2f} deg, joint gap {s1['gap'] * 1000:.2f} mm")
    shot(page, "after-drag")
    m1 = page.evaluate("boom.markerWorld()[0]")
    assert math.dist([m1[0], m1[2]], [m0[0], m0[2]]) > 0.3 and abs(m1[1] - m0[1]) < 0.1, (m0, m1)
    assert page.evaluate("boom.scene.charges.length") == 1

    # Shift+drag turns the pole about its vertical axis in place; the turn the player sees is the turn it gets
    page.keyboard.down("Shift")
    x, y = grab_point(page)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 90, y, steps=8)
    page.mouse.up()
    page.keyboard.up("Shift")
    s2 = intact(page, "after shift-drag")
    b2 = box(page)
    standing(s2, b2)
    dyaw = yaw_between(s1["baseQ"], s2["baseQ"])
    assert abs(abs(dyaw) - 51.6) < 5 and xz_dist(b1, b2) < 0.15, (dyaw, b1, b2)
    print(f"  shift-drag: base turned {dyaw:.1f} deg (drag 90 px = 51.6 deg expected), centre moved {xz_dist(b1, b2) * 1000:.0f} mm")

    # detonation after a move, and a rerun reproduces it exactly
    page.evaluate("boom.detonate(); boom.finish()")
    st = page.evaluate("boom.stats()")
    assert st["bodies"] > 22 and page.evaluate("boom.minY()") > -0.05, st
    poses = page.evaluate("boom.poses()")
    page.evaluate("boom.rerun().then(() => boom.finish())")
    assert page.evaluate("boom.poses()") == poses, "a rerun after a move differs"
    print(f"  detonation after the moves: {st['bodies']} bodies; rerun identical")

    # Turn: about 90 degrees, in place
    page.click("#reset")
    s3 = intact(page, "reset after boom")
    page.evaluate("boom.setPose('pole', {pos: [0, 0, 0], yaw: 0})")
    s3, b3 = intact(page, "plain"), box(page)
    page.click("#slot-move [data-act=turn]")
    s4 = intact(page, "after turn")
    b4 = box(page)
    standing(s4, b4)
    dyaw = yaw_between(s3["baseQ"], s4["baseQ"])
    assert abs(abs(dyaw) - 90) < 10 and xz_dist(b3, b4) < 0.1, (dyaw, b3, b4)
    print(f"  turn: base turned {dyaw:.1f} deg, centre moved {xz_dist(b3, b4) * 1000:.0f} mm, twist {twist(s4):.2f} deg")

    # Flip: the pole lies down on the ground; Reset pose stands it up again
    page.click("#slot-move [data-act=flip]")
    s5 = intact(page, "after flip", True)
    b5 = box(page)
    lying(s5, b5)
    print(f"  flip: lies at height {b5['max'][1]:.2f} m, minY {b5['min'][1]:.3f}, base up.y {s5['baseUp'][1]:.2f}, centre moved "
          f"{xz_dist(b4, b5) * 1000:.0f} mm, twist {twist(s5):.2f} deg, joint gap {s5['gap'] * 1000:.2f} mm")
    shot(page, "after-flip")
    mk = page.evaluate("boom.markerWorld()[0]")
    assert all(b5["min"][i] - 0.05 < mk[i] < b5["max"][i] + 0.05 for i in range(3)), (mk, b5)
    # a lying pole is dragged and turned, and stays lying
    page.keyboard.press("m")
    x, y = grab_point(page)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 120, y + 10, steps=8)
    page.mouse.up()
    s6, b6 = intact(page, "lying drag", True), box(page)
    lying(s6, b6)
    assert xz_dist(b5, b6) > 0.2
    # the base the player saw lying there is the base that lies there afterwards (a freely swivelling pole must not drag it round)
    base_jump = angle_between(s5["baseQ"], s6["baseQ"])
    print(f"  lying pole drag: base orientation changed by {base_jump:.1f} deg, twist of the middle pole before/after {twist(s5):.0f}/{twist(s6):.0f} deg, "
          f"joint gap {s6['gap'] * 1000:.1f} mm")
    # 60: the lying base re-settles chaotically (32-51 deg seen as collider hulls changed); the bug this guards gave 121
    assert base_jump < 60, base_jump  # was 121 deg with the swivelling middle pole as the frame; the rest is the lying base settling again
    page.evaluate("boom.turn('pole')")
    s7, b7 = intact(page, "lying turn", True), box(page)
    lying(s7, b7)
    print(f"  lying pole: dragged {xz_dist(b5, b6):.2f} m, then turned; still lying, joint gap {s7['gap'] * 1000:.2f} mm")
    page.click("#slot-move [data-act=reset]")
    s8 = intact(page, "reset pose")
    standing(s8, box(page))
    assert page.evaluate("boom.scene.objects[0].pose") == {"pos": [0, 0, 0], "yaw": 0}

    # settle is deterministic: the same moved scene opened twice gives identical poses
    page.evaluate("boom.flip('pole')")
    settled(page, True)
    page.evaluate("boom.turn('pole')")
    settled(page, True)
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
