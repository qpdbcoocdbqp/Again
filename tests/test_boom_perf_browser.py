"""Performance of the explosion game on a real GPU (game-plan.md section 8: ~300 rigid bodies run at >= 30 fps).
Launches the system Microsoft Edge with hardware WebGL (ANGLE/D3D11) once per available GPU (NVIDIA via
--force_high_performance_gpu, the integrated one via --force_low_power_gpu), confirms the renderer with
WEBGL_debug_renderer_info, and measures with requestAnimationFrame timestamps:
  a  monitor_c01 aiming (idle render)            c  3 x monitor_c01 + misc_pole_bamboo_a01, 10 strong charges (~270 bodies), live
  b  monitor_c01 live explosion (yield 0.5)      d  replay of the run from c
Needs data/monitor_c01 and data/misc_pole_bamboo_a01 and `playwright`; skipped when playwright or a hardware GPU is missing.
Run: python -m tests.test_boom_perf_browser  (also pytest-compatible). Own server on port 7887.
BOOM_PERF_FULL=0 skips the 1920x1080 runs on the integrated GPU. Takes a few minutes: every scenario runs twice (plain
for fps and ms/step; once more with gl.finish() after each render so ms/render includes the GPU)."""
import os
import subprocess
import sys
import time
import urllib.request

PORT = int(os.environ.get("BOOM_PERF_PORT", "7887"))
HD, FHD = (1366, 768), (1920, 1080)
MIN_FPS = 30         # game-plan.md section 8
MIN_BODIES = 250     # scenario c must really come close to MAX_BODIES = 300
SOFTWARE = ("swiftshader", "llvmpipe", "microsoft basic", "software")
GPUS = {
    "NVIDIA": ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist", "--force_high_performance_gpu"],
    "Intel": ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist", "--force_low_power_gpu"],
}
RENDERER_JS = """() => {
  const g = document.createElement('canvas').getContext('webgl2');
  const e = g && g.getExtension('WEBGL_debug_renderer_info');
  return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown';
}"""
CHARGE = """([obj, chunk, type, y]) => {
  const s = boom.chunkSurface(obj, chunk);
  return {object: obj, chunk, point: s.point, normal: s.normal, type, yield: y};
}"""

# Page side: wraps Sim.tick and WebGLRenderer.render (same module instances as the game: one import map) and
# measures `seconds` of requestAnimationFrame frames (or until `until` is true).
INSTALL = """() => {
  const P = window.__perf = {sync: false, tickN: 0, tickMs: 0, tickMax: 0, loopN: 0, loopMs: 0, loopMax: 0, calls: 0, tris: 0};
  const proto = Object.getPrototypeOf(boom._sim());
  const tick = proto.tick;
  proto.tick = function () {
    const t = performance.now(); tick.call(this);
    const d = performance.now() - t; P.tickMs += d; P.tickMax = Math.max(P.tickMax, d); P.tickN++;
  };
  // draw calls and triangles per frame (three.js keeps `render` as an own property of each renderer, so it cannot be
  // wrapped from outside; the game loop callback is timed instead and the physics time is subtracted)
  let calls = 0, tris = 0;
  for (const fn of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced']) {
    const orig = WebGL2RenderingContext.prototype[fn];
    WebGL2RenderingContext.prototype[fn] = function (...a) {
      calls++; tris += a[1] / 3 * (fn.endsWith('Instanced') ? a[4] : 1);
      return orig.apply(this, a);
    };
  }
  const raf = window.requestAnimationFrame.bind(window);
  window.__raf = raf;
  window.requestAnimationFrame = (cb) => cb.name !== 'loop' ? raf(cb) : raf((t) => {
    calls = 0; tris = 0;
    const t0 = performance.now();
    cb(t);
    if (P.sync) document.querySelector('canvas').getContext('webgl2').finish();
    const d = performance.now() - t0; P.loopMs += d; P.loopMax = Math.max(P.loopMax, d); P.loopN++; P.calls = calls; P.tris = tris;
  });
}"""
MEASURE = """async ({seconds, until, start}) => {
  const P = window.__perf;
  Object.assign(P, {tickN: 0, tickMs: 0, tickMax: 0, loopN: 0, loopMs: 0, loopMax: 0});
  const s0 = boom._sim().steps;
  let peak = boom.bodies();
  const ts = [];
  const t0 = performance.now();
  if (start) eval(start);
  await new Promise((done) => {
    const f = (t) => {
      ts.push(t);
      peak = Math.max(peak, boom.bodies());
      if ((performance.now() - t0) / 1000 >= seconds || (until && eval(until))) done(); else window.__raf(f);
    };
    window.__raf(f);
  });
  const wall = (performance.now() - t0) / 1000;
  const dts = ts.slice(1).map((t, i) => t - ts[i]);
  return {dts, wall, steps: boom._sim().steps - s0, peak, ...P, mode: boom.mode};
}"""


def pct(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def summarize(raw, sync_raw):
    """One result row from the plain run (`raw`) and the gl.finish() run (`sync_raw`)."""
    dts = sorted(raw["dts"])
    return {
        "bodies": raw["peak"], "frames": len(dts), "mean_fps": len(dts) / raw["wall"], "worst_ms": dts[-1],
        "fps": 1000 / pct(dts, 0.5), "p5_fps": 1000 / pct(dts, 0.95),
        "max_step": raw["tickMax"], "max_loop": raw["loopMax"],
        "capacity_fps": 1000 * sync_raw["loopN"] / sync_raw["loopMs"],  # frames/s if vsync did not cap them
        "ms_step": raw["tickMs"] / raw["tickN"] if raw["tickN"] else 0.0,
        "steps_per_frame": raw["tickN"] / max(raw["loopN"], 1),
        "ms_render_cpu": (raw["loopMs"] - raw["tickMs"]) / raw["loopN"],
        "ms_render": (sync_raw["loopMs"] - sync_raw["tickMs"]) / sync_raw["loopN"],
        "sim_speed": raw["steps"] / 120 / raw["wall"], "calls": raw["calls"], "tris": raw["tris"],
    }


def scene_c():
    """Three monitors and a bamboo pole with 10 strong charges: the blast breaks up to the 300-body budget."""
    objs = [{"id": f"tv{i}", "asset": "monitor_c01", "pose": {"pos": [2.2 * (i - 1), 0, 0], "yaw": 30 * i}} for i in range(3)]
    objs.append({"id": "pole", "asset": "misc_pole_bamboo_a01", "pose": {"pos": [0, 0, -2.5], "yaw": 0}})
    return objs


def run_scenarios(page, url, label):
    """Returns {scenario: row}."""
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    page.evaluate(INSTALL)
    rows = {}

    def both(name, prepare, **kw):
        """Run twice (plain, then with gl.finish()) and store the summary."""
        raws = []
        for sync in (False, True):
            page.evaluate("v => { window.__perf.sync = v; }", sync)
            prepare()
            raws.append(page.evaluate(MEASURE, kw))
        rows[name] = summarize(*raws)
        r = rows[name]
        print(f"  {label} {name}: {r['bodies']} bodies, {r['fps']:.0f} fps (mean {r['mean_fps']:.0f}, p5 {r['p5_fps']:.0f}), "
              f"{r['ms_step']:.2f} ms/step (max {r['max_step']:.0f}), {r['ms_render']:.1f} ms/render, longest frame {r['worst_ms']:.0f} ms", flush=True)

    def open_scene(objs, charges=()):
        page.evaluate("s => boom.openScene(s)", {"seed": 42, "charges": list(charges), "objects": objs})

    tv = [{"id": "obj1", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}}]
    both("a aim TV", lambda: open_scene(tv), seconds=3)
    tv_charge = [page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])]  # asset-local points: valid in any fresh scene
    both("b live TV", lambda: open_scene(tv, tv_charge), seconds=30, until="boom.mode === 'done'", start="boom.detonate()")
    objs = scene_c()
    open_scene(objs)
    # the bamboo pole is a single chunk (c0); the monitors have 21 (c0..c20)
    charges = [page.evaluate(CHARGE, [o["id"], c, "blast", 2.0]) for o in objs
               for c in (("c0",) if o["asset"] == "misc_pole_bamboo_a01" else ("c0", "c5", "c10"))]
    both("c live ~300", lambda: open_scene(objs, charges), seconds=40, until="boom.mode === 'done'", start="boom.detonate()")
    peak = rows["c live ~300"]["bodies"]

    def replay():  # a finished run of scene c, rewound; Play starts the replay at 1x
        open_scene(objs, charges)
        page.evaluate("boom.detonate(); boom.finish()")
        page.evaluate("document.getElementById('timeline').value = 0; document.getElementById('timeline').oninput()")
    both("d replay ~300", replay, seconds=6, start="document.getElementById('play').click()")
    rows["d replay ~300"]["bodies"] = max(rows["d replay ~300"]["bodies"], peak)
    return rows


def print_table(results):
    head = f"{'GPU':<7}{'res':<10}{'scenario':<15}{'bodies':>7}{'fps':>6}{'p5 fps':>7}{'ms/step':>9}{'ms/render':>10}" \
           f"{'cpu ms':>8}{'steps/fr':>9}{'sim x':>7}{'mean':>6}{'worst':>7}{'cap fps':>8}{'draws':>7}{'tris':>9}"
    print(head)
    print("-" * len(head))
    for (gpu, res), rows in results.items():
        for name, r in rows.items():
            print(f"{gpu:<7}{f'{res[0]}x{res[1]}':<10}{name:<15}{r['bodies']:>7}{r['fps']:>6.0f}{r['p5_fps']:>7.0f}"
                  f"{r['ms_step']:>9.2f}{r['ms_render']:>10.1f}{r['ms_render_cpu']:>8.1f}{r['steps_per_frame']:>9.1f}"
                  f"{r['sim_speed']:>7.2f}{r['mean_fps']:>6.0f}{r['worst_ms']:>7.0f}{r['capacity_fps']:>8.0f}{r['calls']:>7}{r['tris']:>9.0f}")


def run():
    """Returns False (skipped) without playwright or a hardware GPU; asserts the section 8 acceptance otherwise."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("skipped: playwright is not installed")
        return False
    url = f"http://127.0.0.1:{PORT}/"
    server = subprocess.Popen([sys.executable, "-m", "app.boom.serve", "--port", str(PORT)])
    results, renderers = {}, {}
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url + "assets.json", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        with sync_playwright() as p:
            for gpu, args in GPUS.items():
                for res in (HD, FHD):
                    if gpu == "Intel" and res == FHD and os.environ.get("BOOM_PERF_FULL") == "0":
                        continue
                    browser = p.chromium.launch(channel="msedge", headless=True, args=args)
                    try:
                        page = browser.new_page(viewport={"width": res[0], "height": res[1]})
                        renderer = page.evaluate(RENDERER_JS)
                        if any(s in renderer.lower() for s in SOFTWARE):
                            print(f"  {gpu}: software renderer only ({renderer}), skipped")
                            continue
                        if renderers.setdefault(renderer, gpu) != gpu:  # the flag did not select a different adapter
                            print(f"  {gpu}: same adapter as {renderers[renderer]} ({renderer}), skipped")
                            continue
                        print(f"{gpu} {res[0]}x{res[1]}: {renderer}", flush=True)
                        errors = []
                        page.on("pageerror", lambda e, errs=errors: errs.append(str(e)))
                        results[(gpu, res)] = run_scenarios(page, url, f"{gpu} {res[0]}x{res[1]}")
                        assert not errors, errors
                    finally:
                        browser.close()
    finally:
        server.terminate()
        server.wait(10)
    if not results:
        print("skipped: no hardware WebGL renderer available")
        return False
    print_table(results)
    for (gpu, res), rows in results.items():
        c = rows["c live ~300"]
        assert c["bodies"] >= MIN_BODIES, f"{gpu}: scenario c only reached {c['bodies']} bodies"
        for name in ("c live ~300", "d replay ~300"):
            r = rows[name]
            assert min(r["fps"], r["mean_fps"]) >= MIN_FPS,                 f"{gpu} {res}: {name} runs at {r['fps']:.0f} fps (mean {r['mean_fps']:.0f}, need {MIN_FPS})"
    return True


def test_perf():
    run()


if __name__ == "__main__":
    run()
    print("ok test_perf")
