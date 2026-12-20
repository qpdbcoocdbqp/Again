"""Room (floor, walls, ceiling) and multi-object scenes in a real browser.
Needs data/monitor_c01 and data/misc_pole_bamboo_a01 downloaded and `playwright` installed; skipped otherwise.
Run: python -m tests.test_boom_room_browser  (also pytest-compatible). Starts its own server on port 7889."""
from tests.test_boom_browser import CHARGE, with_page

PORT = 7889
TV = {"id": "tv", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}}
# Step the explosion by hand. After every step: the deepest point of any piece past a wall or the ceiling, and the number
# of body-steps whose centre of mass was outside the room. Returns those and the deepest point after the last step.
CONTAIN = """() => {
  const s = boom._sim(), {hx, hz, H} = s.room, out = {deep: 0, end: 0, outside: 0, steps: 0};
  const rot = (q, v) => { const tx = 2*(q.y*v[2]-q.z*v[1]), ty = 2*(q.z*v[0]-q.x*v[2]), tz = 2*(q.x*v[1]-q.y*v[0]);
    return [v[0]+q.w*tx+(q.y*tz-q.z*ty), v[1]+q.w*ty+(q.z*tx-q.x*tz), v[2]+q.w*tz+(q.x*ty-q.y*tx)]; };
  while (s.phase === 'live') {
    s.tick(); out.steps++;
    let deep = 0;
    for (const w of s.bodies.values()) {
      const q = w.rb.rotation(), t = w.rb.translation(), c = w.rb.worldCom();
      if (Math.abs(c.x) > hx || Math.abs(c.z) > hz || c.y > H) out.outside++;
      for (const p of w.pieces) for (let i = 0; i < p.hull.length; i += 3) {
        const v = rot(q, [p.hull[i], p.hull[i + 1], p.hull[i + 2]]);
        deep = Math.max(deep, Math.abs(v[0] + t.x) - hx, Math.abs(v[2] + t.z) - hz, v[1] + t.y - H);
      }
    }
    out.deep = Math.max(out.deep, deep);
    out.end = deep;
  }
  return out;
}"""
CHUNKS = ["c0", "c3", "c6", "c9", "c12", "c15", "c18", "c20"]  # the monitor has chunks c0..c20


def check_room(page):
    # the default room: floor, four walls and a ceiling
    assert page.evaluate("boom.room()") == {"size_m": [12, 12], "height_m": 4}
    assert page.evaluate("boom._sim().statics.size") == 6

    # 8 full-yield charges in a small room: no piece leaves it, and every piece ends inside
    small = {"size_m": [2.5, 2.5], "height_m": 1.6}
    assert page.evaluate("s => boom.openScene(s)", {"seed": 1, "charges": [], "room": small, "objects": [TV]})
    assert page.evaluate("boom.room()") == small
    for c in CHUNKS:
        assert page.evaluate(CHARGE, ["tv", c, "blast", 2.0])
    page.evaluate("boom.detonate()")
    r = page.evaluate(CONTAIN)
    print(f"  small room, 8 charges: {page.evaluate('boom.bodies()')} bodies, {r['steps']} steps, deepest point "
          f"{r['deep'] * 100:.1f} cm into a wall during the run, {r['end'] * 100:.1f} cm at the end")
    assert r["outside"] == 0 and r["deep"] < 0.3 and r["end"] < 0.01, r
    page.evaluate("boom.finish()")
    assert page.evaluate("boom.minY()") > -0.1

    # rooms and poses outside them are refused
    assert page.evaluate("s => boom.openScene(s)", {"seed": 1, "charges": [], "room": {"size_m": [0.5, 3], "height_m": 3},
                                                    "objects": [TV]}) is False
    assert "room" in page.inner_text("#msg")
    out = {**TV, "pose": {"pos": [6.5, 0, 0], "yaw": 0}}
    assert page.evaluate("s => boom.openScene(s)", {"seed": 1, "charges": [], "objects": [out]}) is False
    assert "inside the room" in page.inner_text("#msg")


def check_add_remove(page):
    assert page.evaluate("s => boom.openScene(s)", {"seed": 3, "charges": [], "objects": [TV]})
    assert page.evaluate("boom.addObject('misc_pole_bamboo_a01')") == "obj2"
    assert page.evaluate("boom.addObject('monitor_c01')") == "obj3"
    objs = page.evaluate("boom.scene.objects")
    assert [o["id"] for o in objs] == ["tv", "obj2", "obj3"], objs
    # the settled objects do not overlap (circles around their footprints)
    c = page.evaluate("boom.freeSpots()")
    for i in range(len(c)):
        for j in range(i):
            d = ((c[i]["x"] - c[j]["x"]) ** 2 + (c[i]["z"] - c[j]["z"]) ** 2) ** 0.5
            assert d > c[i]["r"] + c[j]["r"], (i, j, c)
    assert page.evaluate("boom.bodies()") == 5 + 1 + 5  # monitor, bamboo pole, monitor
    assert page.is_enabled("#slot-objects .obj-add")
    # an added object's start pose is where Add put it: Reset pose after a move goes back there
    start = objs[2]["pose"]
    assert page.evaluate("boom.setPose('obj3', {pos: [-3, 0, -3], yaw: 30})") is True
    assert page.evaluate("boom.resetPose('obj3')") is True
    assert page.evaluate("boom.scene.objects[2].pose") == start

    # removing an object also removes its charges; the last object stays
    assert page.evaluate(CHARGE, ["obj2", "c0", "blast", 1.0]) and page.evaluate(CHARGE, ["tv", "c0", "blast", 1.0])
    assert page.evaluate("boom.removeObject('obj2')") is True
    assert [o["id"] for o in page.evaluate("boom.scene.objects")] == ["tv", "obj3"]
    assert [ch["object"] for ch in page.evaluate("boom.scene.charges")] == ["tv"]
    assert page.evaluate("boom.bodies()") == 5 + 5
    assert page.evaluate("boom.removeObject('obj3')") is True
    assert page.evaluate("boom.removeObject('tv')") is False and len(page.evaluate("boom.scene.objects")) == 1

    # after an explosion, Add goes back to the scene before it
    page.evaluate("boom.detonate(); boom.finish()")
    assert page.evaluate("boom.addObject('monitor_c01')") == "obj2" and page.evaluate("boom.mode") == "aim"
    assert page.evaluate("boom.scene.charges.length") == 1
    print("  add / remove: placed on free floor without overlap, charges follow their object")


def check_multi_explosion(page):
    scene = {"seed": 9, "charges": [], "objects": [
        TV, {"id": "pole", "asset": "misc_pole_bamboo_a01", "pose": {"pos": [1.4, 0, 0.3], "yaw": 45}},
        {"id": "tv2", "asset": "monitor_c01", "pose": {"pos": [-0.5, 0, 1.6], "yaw": 90}}]}
    assert page.evaluate("s => boom.openScene(s)", scene)
    page.evaluate(CHARGE, ["pole", "c0", "blast", 2.0])
    page.evaluate(CHARGE, ["tv2", "c0", "shaped", 1.0])
    page.evaluate("boom.detonate(); boom.finish()")
    first = page.evaluate("boom.poses()")
    stats = page.inner_text("#stats")
    assert all(k in stats for k in ("tv", "pole", "tv2")), stats  # one line per object
    page.evaluate("boom.rerun().then(() => boom.finish())")
    assert page.evaluate("boom.poses()") == first, "a rerun differs in a multi-object scene"
    print(f"  three objects, two charges: {len(first)} bodies, rerun identical")


def check_levels(page):
    def play(level, obj, chunk, kind, y):
        page.evaluate("lv => boom.openLevel(lv)", level)
        page.wait_for_function("boom.mode === 'aim'")
        assert page.evaluate(CHARGE, [obj, chunk, kind, y])
        page.evaluate("boom.detonate(); boom.finish()")
        return page.evaluate("boom.goals()")

    # known solutions (deterministic) and a known failure: the levels can be cleared, and placement / yield matter
    g = play("chain_reaction", "pole1", "c0", "blast", 1.5)
    assert all(x["ok"] for x in g), g
    assert not page.is_enabled("#slot-objects .obj-add")  # no adding objects in a level
    g = play("chain_reaction", "pole1", "c0", "blast", 0.5)  # too weak: only the pole moves
    assert not all(x["ok"] for x in g), g
    g = play("surgical", "tv2", "c0", "blast", 0.3)
    assert all(x["ok"] for x in g), g
    g = play("surgical", "tv2", "c0", "blast", 1.0)
    assert [x["ok"] for x in g] == [True, False], g  # too strong: tv1 is pushed away
    print(f"  levels chain_reaction and surgical: solvable; {g[1]['text']} with a stronger charge")


def test_room_browser():
    def checks(page, url):
        page.goto(url)
        page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
        check_room(page)
        check_add_remove(page)
        check_multi_explosion(page)
        check_levels(page)

    with_page(checks, PORT)


if __name__ == "__main__":
    test_room_browser()
    print("ok test_room_browser")
