"""The explosion game in a real browser (Playwright + the system's Microsoft Edge, software WebGL).
Needs data/TV_a01 and data/IV_pole_b01 downloaded and `playwright` installed; skipped otherwise.
Run: python -m tests.test_boom_browser  (also pytest-compatible). Starts its own server on port 7881."""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

PORT = int(os.environ.get("BOOM_TEST_PORT", "7881"))  # other browser tests use other ports, so they can run at once
URL = f"http://127.0.0.1:{PORT}/"
CHARGE = """([obj, chunk, type, y]) => {
  const s = boom.chunkSurface(obj, chunk);
  return boom.placeCharge({object: obj, chunk, point: s.point, normal: s.normal, type, yield: y});
}"""


def tv_scene(objects):
    return {"seed": 42, "charges": [], "objects": objects}


def run_checks(page):
    t = time.time()
    page.goto(URL)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    print(f"  TV_a01 loaded and settled in {time.time() - t:.1f} s")

    # 1. the object rests on the ground before the player aims
    assert page.evaluate("boom.bodies()") == 1
    assert 0 < page.evaluate("boom.minY()") < 0.5

    # 2. a charge breaks it; nothing falls through the ground
    page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])
    page.evaluate("boom.detonate()")
    t = time.time()
    page.evaluate("boom.finish()")
    st = page.evaluate("boom.stats()")
    print(f"  explosion simulated in {time.time() - t:.1f} s: {st['bodies']} bodies, {st['pieces']} pieces, "
          f"{st['seconds']:.1f} s of simulated time, score {st['score']}")
    assert st["bodies"] > 10 and st["pieces"] > 132, st
    assert page.evaluate("boom.minY()") > -0.1
    assert page.evaluate("boom.mode") == "done"

    # 3. Again replays the recording without simulating again
    first = page.evaluate("boom.poses()")
    assert page.evaluate("""() => { const s = boom._sim(); boom.again();
      return boom._sim() === s && boom.mode === 'done' && document.getElementById('timeline').value === '0'; }"""), "Again rebuilt"
    page.wait_for_function("(t => t.value === t.max)(document.getElementById('timeline'))", timeout=30000)
    assert page.evaluate("boom.poses()") == first

    # a rebuild reproduces the run exactly, both from the cached settled world and from a fresh settle
    cache = page.evaluate("boom.settleCache()")
    t = time.time()
    page.evaluate("boom.rerun()")
    print(f"  rebuild from the settled snapshot: {(time.time() - t) * 1000:.0f} ms")
    page.evaluate("boom.finish()")
    assert page.evaluate("boom.settleCache().hits") == cache["hits"] + 1
    assert page.evaluate("boom.poses()") == first, "the rebuild from the settled snapshot differs"
    page.evaluate("boom.clearSettleCache(); boom.rerun().then(() => boom.finish())")
    assert page.evaluate("boom.settleCache().misses") == cache["misses"] + 1
    assert page.evaluate("boom.poses()") == first, "the fresh rebuild differs"

    # another seed while aiming only reseeds the settled world; the run equals a fresh build with that seed
    page.evaluate("document.getElementById('reset').click()")
    page.wait_for_function("boom.mode === 'aim'")
    assert page.evaluate("""() => { const s = boom._sim(), el = document.getElementById('seed');
      el.value = 7; el.onchange(); return boom._sim() === s && boom.scene.seed === 7; }"""), "a seed change rebuilt the scene"
    page.evaluate("boom.detonate(); boom.finish()")
    seven = page.evaluate("boom.poses()")
    assert seven != first
    page.evaluate("() => { const s = structuredClone(boom.scene); boom.clearSettleCache(); return boom.openScene(s); }")
    page.evaluate("boom.detonate(); boom.finish()")
    assert page.evaluate("boom.poses()") == seven, "reseeding differs from a fresh build with that seed"

    # New seed: the next seed, a different result
    t = time.time()
    page.evaluate("document.getElementById('newseed').click()")
    page.wait_for_function("boom.mode === 'live' || boom.mode === 'done'")
    print(f"  New seed until the blast: {(time.time() - t) * 1000:.0f} ms")
    page.evaluate("boom.finish()")
    assert page.evaluate("boom.scene.seed") == 8 and page.evaluate("boom.poses()") != seven

    # 4. multi-object scene: ids are prefixed, and how tv2 breaks does not depend on tv1 being there
    far = {"pos": [4, 0, 0], "yaw": 30}
    page.evaluate("s => boom.openScene(s)", tv_scene([{"id": "tv2", "asset": "TV_a01", "pose": far}]))
    page.evaluate(CHARGE, ["tv2", "c0", "blast", 0.5])
    page.evaluate("boom.detonate(); boom.finish()")
    alone = page.evaluate("boom.pieces('tv2')")
    page.evaluate("s => boom.openScene(s)", tv_scene([{"id": "tv1", "asset": "TV_a01", "pose": {"pos": [0, 0, 0], "yaw": 0}},
                                                      {"id": "tv2", "asset": "TV_a01", "pose": far}]))
    ids = page.evaluate("boom.pieces('tv1').map(p => p[0]).concat(boom.pieces('tv2').map(p => p[0]))")
    assert len(ids) == len(set(ids)) == 264 and all(i.startswith(("tv1/", "tv2/")) for i in ids)
    page.evaluate(CHARGE, ["tv2", "c0", "blast", 0.5])
    page.evaluate("boom.detonate(); boom.finish()")
    assert page.evaluate("boom.pieces('tv2')") == alone, "tv2 broke differently next to tv1"
    print(f"  two TVs: {len(alone)} tv2 pieces, identical with and without tv1")

    # 5. IV pole: 22 jointed bodies stand up; a blast at a wheel sends pieces flying
    page.evaluate("s => boom.openScene(s)", tv_scene([{"id": "pole", "asset": "IV_pole_b01", "pose": {"pos": [0, 0, 0], "yaw": 0}}]))
    assert page.evaluate("boom.bodies()") == 22
    # centres of mass: a body's origin is the asset's, so it only rises when a part turns about a high joint
    height = page.evaluate("boom.maxY()")
    assert height > 0.8, f"the pole fell or collapsed (highest centre of mass {height:.2f} m)"
    page.evaluate(CHARGE, ["pole", "c0", "shaped", 1.0])
    page.evaluate("boom.detonate(); boom.finish()")
    st = page.evaluate("boom.stats()")
    assert st["bodies"] > 22 and page.evaluate("boom.minY()") > -0.1, st
    print(f"  IV pole: {st['bodies']} bodies after a shaped charge, farthest {st['max_distance_m']:.1f} m")

    # 6. levels: rules apply and goals are evaluated
    page.evaluate("boom.openLevel('glass_only')")
    page.wait_for_function("boom.mode === 'aim'")
    assert page.evaluate(CHARGE, ["tv1", "c0", "blast", 0.2])
    assert page.evaluate(CHARGE, ["tv1", "c1", "blast", 0.2]) is False  # max 1 charge
    page.evaluate("boom.detonate(); boom.finish()")
    goals = page.evaluate("boom.goals()")
    assert len(goals) == 1 and isinstance(goals[0]["ok"], bool)
    print(f"  level glass_only: {goals[0]['text']} -> {'cleared' if goals[0]['ok'] else 'not cleared'}")

    # 7. "Clear charges" after an explosion rebuilds the scene; a failed rebuild is reported once, not retried forever
    page.evaluate("s => boom.openScene(s)", tv_scene([{"id": "tv1", "asset": "TV_a01", "pose": {"pos": [0, 0, 0], "yaw": 0}}]))
    page.evaluate(CHARGE, ["tv1", "c0", "blast", 0.5])
    page.evaluate("boom.detonate(); boom.finish(); boom.scene.objects[0].asset = 'missing_asset'")
    failures = []
    page.on("console", lambda m: failures.append(m.text) if m.type == "error" else None)
    page.click("#clear")
    page.wait_for_timeout(1500)
    assert len(failures) == 1 and "missing_asset" in page.inner_text("#msg"), failures

    # 8. blasts compile no shaders, whatever the number of charges (the flash light is always in the scene)
    frames = "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
    programs = "boom._view().renderer.info.programs.map(p => p.cacheKey)"  # removed markers may release one
    page.evaluate("s => boom.openScene(s)", tv_scene([{"id": "tv1", "asset": "TV_a01", "pose": {"pos": [0, 0, 0], "yaw": 0}}]))
    for chunks in (["c0"], ["c0", "c5", "c10"]):
        for c in chunks:
            page.evaluate(CHARGE, ["tv1", c, "blast", 0.5])
        page.evaluate(frames)  # the markers are drawn
        before = page.evaluate(programs)
        page.evaluate(f"boom.detonate(); {frames}")
        new = set(page.evaluate(programs)) - set(before)
        assert not new, f"a blast with {len(chunks)} charges compiled {len(new)} shader programs"
        page.evaluate("boom.finish(); document.getElementById('clear').click()")
        page.wait_for_function("boom.mode === 'aim' && !boom.scene.charges.length")
    print(f"  blasts with 1 and 3 charges compiled no shaders ({len(before)} programs)")

    # 9. invalid scenes are refused with a message
    assert page.evaluate("s => boom.openScene(s)", {"seed": -1, "objects": [], "charges": []}) is False
    assert "seed" in page.inner_text("#msg")


def with_page(checks, port=PORT, viewport=(1000, 700)):
    """Start the game server on `port`, open the page in headless Edge (software WebGL) and call checks(page, url).
    Uncaught page errors fail the run. Returns False (skipped) when playwright is not installed."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("skipped: playwright is not installed")
        return False
    url = f"http://127.0.0.1:{port}/"
    server = subprocess.Popen([sys.executable, "-m", "app.boom.serve", "--port", str(port)])
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url + "assets.json", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True,
                                        args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": viewport[0], "height": viewport[1]})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            checks(page, url)
            browser.close()
            assert not errors, json.dumps(errors)
    finally:
        server.terminate()
        server.wait(10)
    return True


def check_routes(url):
    """Only the documented GET routes exist: no HEAD/GET fallback to files under the working directory."""
    for method, path in (("HEAD", "pyproject.toml"), ("GET", "pyproject.toml"), ("GET", "web/../serve.py")):
        try:
            code = urllib.request.urlopen(urllib.request.Request(url + path, method=method), timeout=5).status
        except urllib.error.HTTPError as e:
            code = e.code
        assert code >= 400, (method, path, code)


def test_browser():
    def checks(page, url):
        check_routes(url)
        run_checks(page)

    with_page(checks)


if __name__ == "__main__":
    test_browser()
    print("ok test_browser")
