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

    # 3. Again: same seed -> identical final poses; another seed -> a different result
    first = page.evaluate("boom.poses()")
    page.evaluate("boom.again().then(() => boom.finish())")
    assert page.evaluate("boom.poses()") == first, "Again did not reproduce the run"
    page.evaluate("document.getElementById('newseed').click()")
    page.wait_for_function("boom.mode === 'live' || boom.mode === 'done'")
    page.evaluate("boom.finish()")
    assert page.evaluate("boom.poses()") != first

    # 4. multi-object scene: ids are prefixed, and how tv2 breaks does not depend on tv1 being there
    far = {"pos": [6, 0, 0], "yaw": 30}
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
    height = page.evaluate("Math.max(...boom.poses().map(p => p[2]))")
    assert height > 0.3, f"the pole fell or collapsed (highest body origin {height:.2f} m)"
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

    # 8. invalid scenes are refused with a message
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
