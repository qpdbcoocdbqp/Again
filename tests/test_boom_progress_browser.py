"""Goals, stars and progress (app/boom/web/progress.js): the result card, stars from levels.yaml `stars:`, the last try
and hints on failure, progress kept in localStorage, Next level, the sandbox best, and the layout at 800x600.
Needs data/monitor_c01 and data/misc_pole_bamboo_a01 and `playwright`.
Run: python -m tests.test_boom_progress_browser  (also pytest-compatible). Own server on port 7897; screenshots of a
win card and a fail card go to BOOM_SHOTS if set."""

import json
import os

from tests.test_boom_browser import CHARGE, with_page

PORT = 7897
SHOTS = os.environ.get("BOOM_SHOTS", "")
LABELS = "[...document.getElementById('level').options].map((o) => o.textContent)"
# #detonate, #reset and the card must be inside the visible part of the scrolling banner body, not only above y=600
VISIBLE = """(ids) => { const pb = document.getElementById('panel-body').getBoundingClientRect();
  return ids.map((id) => { const e = document.getElementById(id), b = e && e.getBoundingClientRect();
    return {id, ok: !!b && b.width > 0 && b.top >= pb.top - 1 && b.bottom <= pb.bottom + 1 && b.bottom <= innerHeight && b.right <= innerWidth + 1,
            top: b && b.top, bottom: b && b.bottom, body: [pb.top, pb.bottom]}; }); }"""


def play(page, level, charges):
    page.evaluate("id => boom.openLevel(id)", level)
    page.wait_for_function("boom.mode === 'aim'")
    for c in charges:
        assert page.evaluate(CHARGE, c), (level, c)
    page.evaluate("boom.detonate(); boom.finish()")
    assert page.evaluate("boom.mode") == "done"
    return page.inner_text("#result")


def check_layout(page, ids, label):
    for w, h in ((1280, 800), (800, 600)):
        page.set_viewport_size({"width": w, "height": h})
        page.wait_for_timeout(400)
        for r in page.evaluate(VISIBLE, ids):
            assert r["ok"], (label, w, h, r)
        if SHOTS:
            page.wait_for_timeout(400)  # let the software-GL frame land
            page.screenshot(path=f"{SHOTS}/progress-{label}-{w}x{h}.png")
    page.set_viewport_size({"width": 1000, "height": 700})


def checks(page, url):
    # unknown or missing star criteria must not break a level: add two unknown ones, drop another level's list
    def levels(route):
        lv = json.loads(route.fetch().text())
        by_id = {x["id"]: x for x in lv}
        by_id["clear_out"]["stars"] += [
            {"bogus": 1},
            {"goal": {"type": "no_such_goal"}},
        ]
        del by_id["runaway_wheel"]["stars"]
        route.fulfill(json=lv)

    page.route("**/levels.json", levels)
    page.goto(url)
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    page.evaluate("localStorage.clear()")  # repeatable: no progress from an earlier run
    page.reload()
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    labels = page.evaluate(LABELS)
    assert labels[1:] == [
        "☆☆☆ 1. Clear the room",
        "☆☆☆ 2. Shatter the screen",
        "☆ 3. Runaway piece",
        "☆☆☆ 4. Chain reaction",
        "☆☆☆ 5. Surgical strike",
    ], labels

    # fail twice: the second card compares with the last try, gives a hint, and the level's tip appears
    card = play(page, "glass_only", [["tv1", "c8", "blast", 0.2]])
    assert (
        card.startswith("Not yet")
        and "10 glass pieces (need 12)" in card
        and "last try" not in card
    ), card
    assert "Tip:" not in card and "Tip:" not in page.inner_text("#goal")
    card = play(page, "glass_only", [["tv1", "c11", "blast", 0.2]])
    goal = page.inner_text("#goal")
    assert (
        "9 glass pieces (need 12) · last try 10" in card
        and "no charge sits on the glass" in card  # c11 is not glass (the shards came from the blast wave)
        and "Tip: Try a shaped charge" in card
    ), card
    assert (
        goal.startswith("Not yet")
        and "last try 10" in goal
        and "→ no charge sits on the glass: place one right on it" in goal
        and "Tip:" in goal
    ), goal
    assert "Next level" not in card
    page.evaluate("boom.finish()")  # finishing a finished run again is the same run: not counted twice
    assert page.evaluate("boom.progress().levels.glass_only.tries") == 2
    assert "last try 10" in page.inner_text("#goal") and "Tip:" in page.inner_text("#goal")
    check_layout(page, ["detonate", "reset", "result"], "fail")

    # clear it with all stars: verdict, stars, New best!, stored, dropdown label
    card = play(page, "glass_only", [["tv1", "c0", "shaped", 0.1]])
    assert (
        card.startswith("Level cleared")
        and "★★★" in card
        and "New best!" in card
        and "All stars!" in card
    ), card
    assert page.inner_text("#goal").startswith(
        "Level cleared"
    )  # the goal list keeps its verdict and rows
    assert page.evaluate("boom.progress().levels.glass_only.stars") == 3
    assert page.evaluate(LABELS)[2] == "★★★ 2. Shatter the screen"
    check_layout(page, ["detonate", "reset", "result", "next-level"], "win")

    # a clear with fewer stars keeps the 3 stars; its higher score (1014 > 200) is a new best score, not a new best
    card = play(page, "glass_only", [["tv1", "c0", "blast", 0.2]])
    assert (
        card.startswith("Level cleared")
        and "New best score!" in card
        and "New best!" not in card
        and "Next star: Total yield 0.15 or less" in card
    ), card
    assert page.evaluate("boom.progress().levels.glass_only.stars") == 3

    # Next level opens the next level of the list
    page.click("#next-level")
    page.wait_for_function(
        "boom.mode === 'aim' && document.getElementById('level').value === 'runaway_wheel'"
    )
    assert page.inner_text("#result") == ""  # the card belongs to a finished run

    # a level without star criteria: one star for clearing it
    card = play(page, "runaway_wheel", [["pole1", "c0", "blast", 0.5]])
    assert card.startswith("Level cleared") and "★" in card and "☆" not in card, card
    # a level with unknown criteria: they are skipped, the known ones still count
    card = play(page, "clear_out", [["tv1", "c10", "blast", 2.0]])
    assert (
        card.startswith("Level cleared")
        and "★★☆" in card
        and "Next star: Score 2800 or more" in card
    ), card

    # progress survives a reload
    page.reload()
    page.wait_for_function("window.boom && window.boom.mode === 'aim'", timeout=120000)
    labels = page.evaluate(LABELS)
    assert labels[1:4] == [
        "★★☆ 1. Clear the room",
        "★★★ 2. Shatter the screen",
        "★ 3. Runaway piece",
    ], labels

    # sandbox: a best score per layout, with "beat your best" on the card
    assert page.evaluate(CHARGE, ["obj1", "c0", "blast", 0.5])
    page.evaluate("boom.detonate(); boom.finish()")
    first = page.evaluate("boom.stats().score")
    card = page.inner_text("#result")
    assert (
        card.startswith(f"Score {first}") and "First score for this layout" in card
    ), card
    page.evaluate("boom.again()")  # a replay is the same run: not counted again
    assert page.evaluate(
        "Object.values(boom.progress().sandbox).map((s) => s.score)"
    ) == [first]
    page.evaluate("document.activeElement.blur()")
    page.click("#newseed")
    page.wait_for_function("boom.mode === 'live' || boom.mode === 'done'")
    page.evaluate("boom.finish()")
    second = page.evaluate("boom.stats().score")
    card = page.inner_text("#result")
    if second > first:
        assert (
            "New best!" in card
            and f"beat your best for this layout ({first}) by {second - first}" in card
        ), card
    else:
        assert (
            "New best!" not in card
            and f"Your best for this layout is {first}: beat your best by {first - second + 1}"
            in card
        ), card
    assert page.evaluate(
        "Object.values(boom.progress().sandbox).map((s) => s.score)"
    ) == [max(first, second)]
    check_layout(page, ["detonate", "reset", "result"], "sandbox")
    print(
        f"  stars stored and shown, last try + hints after failures, Next level, sandbox best {max(first, second)}"
    )


def test_progress_browser():
    with_page(checks, PORT)


if __name__ == "__main__":
    test_progress_browser()
    print("ok test_progress_browser")
