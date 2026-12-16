"""The explosion is not over while a piece is still flying: light pieces carry little energy, so the energy test alone
used to end the recording with them in mid-air. Run: python -m tests.test_boom_air_browser (port 7895)."""
from tests.test_boom_browser import CHARGE, with_page

PORT = 7895
FLYING = "() => [...boom._sim().bodies.values()].filter(w => { const v = w.rb.linvel(); return w.rb.worldCom().y > 0.4 && Math.hypot(v.x, v.y, v.z) > 1 }).length"


def scene(seed):
    return {"seed": seed, "charges": [], "objects": [
        {"id": "obj1", "asset": "appliance_tvCabinet_vintage_a01", "pose": {"pos": [0, 0, 0], "yaw": 0}},
        {"id": "obj2", "asset": "monitor_c01", "pose": {"pos": [0, 0.8, 0], "yaw": 0}},
        {"id": "obj3", "asset": "monitor_c01", "pose": {"pos": [0.3, 1.6, 0], "yaw": 40}}]}


def checks(page, url):
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    for seed in (51, 56):  # these two ended with a 20 g piece 0.6 m up, moving at 2-3 m/s
        page.evaluate("s => boom.openScene(s)", scene(seed))
        page.wait_for_function("boom.mode === 'aim'", timeout=120000)
        chunk = page.evaluate("boom._sim().pieces().find(p => p.objectId === 'obj1').chunk")
        page.evaluate(CHARGE, ["obj1", chunk, "blast", 0.5])
        page.evaluate("boom.detonate(); boom.finish()")
        assert page.evaluate(FLYING) == 0, f"seed {seed}: pieces still flying when the explosion ended"


def test_air_browser():
    with_page(checks, PORT)


if __name__ == "__main__":
    test_air_browser()
    print("ok test_air_browser")
