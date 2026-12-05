"""The control panel is a full-width banner docked to the bottom; the 3D stage fills the area above it.
Run: python -m tests.test_boom_banner_browser  (own server on port 7882; screenshots in BOOM_SHOTS if set)."""
import os

from tests.test_boom_browser import CHARGE, with_page

PORT = 7882
SHOTS = os.environ.get("BOOM_SHOTS", "")
GEOM = """() => {
  const r = (e) => { const b = e.getBoundingClientRect(); return {l: b.left, t: b.top, r: b.right, b: b.bottom, w: b.width, h: b.height}; };
  const vis = (e) => { const s = getComputedStyle(e); return s.display !== 'none' && s.visibility !== 'hidden' && e.getClientRects().length > 0; };
  const ctl = [...document.querySelectorAll('#panel button, #panel select')].filter(vis).map((e) => ({id: e.id || e.textContent, ...r(e)}));
  const f = document.querySelector('footer');
  return {w: innerWidth, h: innerHeight, panel: r(document.getElementById('panel')), stage: r(document.getElementById('stage')),
          canvas: r(document.querySelector('#stage canvas')), ctl, footer: {...r(f), vis: vis(f)}};
}"""


def check_layout(page, w, h, label):
    g = page.evaluate(GEOM)
    p = g["panel"]
    assert abs(p["b"] - h) <= 1 and abs(p["l"]) <= 1 and abs(p["w"] - w) <= 1, (label, p)
    assert p["h"] <= 0.3 * h, (label, "banner too tall", p["h"])
    assert g["stage"]["b"] <= p["t"] + 1, (label, g["stage"], p)
    assert g["canvas"]["b"] <= p["t"] + 1, (label, "canvas under banner", g["canvas"])
    assert len(g["ctl"]) >= 10, g["ctl"]
    for c in g["ctl"]:
        assert c["l"] >= -1 and c["t"] >= -1 and c["r"] <= w + 1 and c["b"] <= h + 1 and c["w"] > 0, (label, c)
        assert c["b"] <= p["b"] + 1 and c["t"] >= p["t"] - 1, (label, "outside banner", c)
    f = g["footer"]
    assert f["vis"] and f["l"] >= 0 and f["r"] <= w + 1 and f["b"] <= h + 1, (label, f)


def run(page, _url, w, h):
    page.goto(_url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    check_layout(page, w, h, "aim")
    if SHOTS:
        page.wait_for_timeout(500)  # let the software-GL frame land
        page.screenshot(path=f"{SHOTS}/wp-a-aim-{w}x{h}.png")
    page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])
    page.evaluate("boom.detonate(); boom.finish()")
    assert page.evaluate("document.getElementById('stats').children.length") > 0
    check_layout(page, w, h, "done")
    if SHOTS:
        page.wait_for_timeout(500)  # let the software-GL frame land
        page.screenshot(path=f"{SHOTS}/wp-a-done-{w}x{h}.png")


def test_banner():
    for w, h in ((1000, 700), (1366, 768)):
        if with_page(lambda page, url, w=w, h=h: run(page, url, w, h), PORT, (w, h)) is False:
            return
        print(f"  banner layout ok at {w}x{h}")


if __name__ == "__main__":
    test_banner()
    print("ok")
