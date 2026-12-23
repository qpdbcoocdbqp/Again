"""Checks for app/boom/blendgame/stats.py (results, goals and stars of a boom-sim result.json) on synthetic results.
Run: python -m tests.test_blendgame_stats  (also pytest-compatible)."""

import math
from pathlib import Path

from app.boom.blendgame.stats import (
    EPS,
    criteria,
    evaluate,
    js_round,
    show_hint,
    stars,
    stats,
)

LEVELS = Path(__file__).resolve().parent.parent / "app" / "boom" / "levels.yaml"


def body(key, obj, path, mass, com, n=1):
    return {
        "key": key,
        "object": obj,
        "path": path,
        "pieces": [f"{key}.{i}" for i in range(n)],
        "mass": mass,
        "com": com,
    }


def piece(pid, obj, kind):
    return {
        "id": pid,
        "object": obj,
        "chunk": "c0",
        "part": 0,
        "kind": kind,
        "mass": 0.01,
        "fragment": None,
    }


# tv1 at the origin, tv2 at x = 10. Horizontal distances (x, z; y ignored): 5, 0 | 1, 2.
RESULT = {
    "seed": 42,
    "dt": 0.01,
    "settle_steps": 210,
    "steps": 900,
    "detonated": True,
    "peak_kinetic_J": 123.4,
    "objects": [
        {"id": "tv1", "asset": "monitor_c01", "origin": [0, 0, 0]},
        {"id": "tv2", "asset": "monitor_c01", "origin": [10, 0, 0]},
    ],
    "bodies": [
        body("tv1/a", "tv1", "/World/tv1/screen", 1.0, [3, 9, 4], n=2),
        body("tv1/b", "tv1", "/World/tv1/base", 1.0, [0, 0, 0]),
        body("tv2/a", "tv2", "/World/tv2/pole_a", 2.0, [11, 0, 0]),
        body("tv2/b", "tv2", "/World/tv2/pole_b", 2.0, [10, 0, 2], n=3),
    ],
    "pieces": [
        piece("tv1/c0.0", "tv1", "glass"),
        piece("tv1/c0.1", "tv1", "glass"),
        piece("tv1/c1", "tv1", "glass"),
        piece("tv1/c2", "tv1", "metal"),
        piece("tv2/c0", "tv2", "glass"),
        piece("tv2/c1", "tv2", "metal"),
    ],
    "blasts": [{"p": [0, 0.5, 0], "yield": 1.0, "type": "blast"}],
}
ST = stats(RESULT)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def test_js_round_rounds_halves_up():
    assert (js_round(2.5), js_round(0.5), js_round(-2.5), js_round(1.4999)) == (
        3,
        1,
        -2,
        1,
    )


def test_scene_summary_and_score_formula():
    assert (ST.bodies, ST.pieces, ST.mass) == (4, 7, 6.0)
    assert close(ST.effective_pieces, 36 / 10)  # M^2 / sum(m^2)
    assert close(ST.spread_rms_m, math.sqrt((1 * 25 + 2 * 1 + 2 * 4) / 6))
    assert ST.max_distance_m == 5.0
    assert ST.score == js_round(100 * ST.spread_rms_m * math.log2(1 + 3.6)) == 532
    assert ST.peak_kinetic_J == 123.4 and close(ST.seconds, 9.0)


def test_per_object_summaries():
    tv1, tv2 = ST.objects["tv1"], ST.objects["tv2"]
    assert (
        tv1.bodies,
        tv1.pieces,
        tv1.mass,
        tv1.effective_pieces,
        tv1.max_distance_m,
    ) == (2, 3, 2.0, 2.0, 5.0)
    assert close(tv1.spread_rms_m, math.sqrt(12.5)) and tv1.score == 560
    assert (
        tv2.bodies,
        tv2.pieces,
        tv2.mass,
        tv2.effective_pieces,
        tv2.max_distance_m,
    ) == (2, 4, 4.0, 2.0, 2.0)
    assert close(tv2.spread_rms_m, math.sqrt(2.5)) and tv2.score == 251


def test_object_without_bodies_measures_zero():
    r = dict(
        RESULT,
        objects=[
            *RESULT["objects"],
            {"id": "tv3", "asset": "monitor_c01", "origin": [0, 0, 5]},
        ],
    )
    o = stats(r).objects["tv3"]
    assert (
        o.bodies,
        o.pieces,
        o.mass,
        o.effective_pieces,
        o.spread_rms_m,
        o.score,
        o.mass_outside(1),
    ) == (0, 0, 0, 0, 0, 0, 0)


def test_mass_outside_is_strictly_beyond_the_radius():
    assert ST.mass_outside(1.5) == 3 / 6 and ST.mass_outside(0.5) == 5 / 6
    assert ST.objects["tv2"].mass_outside(1.0) == 0.5  # d == 1 is not beyond 1
    assert ST.objects["tv1"].mass_outside(10) == 0.0


def test_part_pieces_and_body_distance_with_object_filter():
    assert (
        ST.part_pieces("glass"),
        ST.part_pieces("glass", "tv1"),
        ST.part_pieces("metal", "tv2"),
    ) == (4, 3, 1)
    assert ST.part_pieces("wood") == 0
    assert (
        ST.body_distance("/pole_") == 2.0 and ST.body_distance("/pole_", "tv1") == 0.0
    )
    assert (
        ST.body_distance("/screen") == 5.0 and ST.body_distance("/screen", "tv2") == 0.0
    )


def test_mass_goals_texts():
    res = evaluate(
        {
            "goals": [
                {"type": "mass_outside", "radius_m": 1.5, "fraction": 0.8},
                {
                    "type": "mass_inside",
                    "radius_m": 1.5,
                    "fraction": 0.5,
                    "object": "tv1",
                },
                {
                    "type": "mass_outside",
                    "radius_m": 2,
                    "fraction": 0.3,
                    "object": "tv2",
                },
            ]
        },
        ST,
    )
    assert res[0] == {
        "ok": False,
        "v": 0.5,
        "text": "50% of the mass beyond 1.5 m (need 80%)",
    }
    assert res[1] == {
        "ok": True,
        "v": 0.5,
        "text": "50% of the mass of tv1 within 1.5 m (need 50%)",
    }
    assert res[2] == {
        "ok": False,
        "v": 0.0,
        "text": "0% of the mass of tv2 beyond 2 m (need 30%)",
    }


def test_part_pieces_and_body_distance_goals():
    res = evaluate(
        {
            "goals": [
                {"type": "part_pieces", "kind": "glass", "n": 4},
                {"type": "part_pieces", "kind": "glass", "n": 4, "object": "tv1"},
                {
                    "type": "body_distance",
                    "match": "/screen",
                    "distance_m": 3,
                    "object": "tv1",
                },
                {"type": "body_distance", "match": "/pole_", "distance_m": 2.5},
            ]
        },
        ST,
    )
    assert res[0] == {"ok": True, "v": 4, "text": "4 glass pieces (need 4)"}
    assert res[1] == {"ok": False, "v": 3, "text": "3 glass pieces of tv1 (need 4)"}
    assert res[2] == {
        "ok": True,
        "v": 5.0,
        "text": "5.00 m for /screen of tv1 (need 3 m)",
    }
    assert res[3] == {"ok": False, "v": 2.0, "text": "2.00 m for /pole_ (need 2.5 m)"}


def test_objects_cleared():
    goal = {"type": "objects_cleared", "radius_m": 0.5, "n": 2}
    a, b = evaluate({"goals": [dict(goal, fraction=0.5), dict(goal, fraction=0.6)]}, ST)
    assert a == {
        "ok": True,
        "v": 2,
        "text": "2 objects with 50% of their mass beyond 0.5 m (need 2)",
    }
    assert b == {
        "ok": False,
        "v": 1,
        "text": "1 objects with 60% of their mass beyond 0.5 m (need 2)",
    }


def test_unknown_goal_type_and_object():
    res = evaluate(
        {
            "goals": [
                {"type": "explode"},
                {
                    "type": "mass_outside",
                    "radius_m": 1,
                    "fraction": 0.1,
                    "object": "tv9",
                },
            ]
        },
        ST,
    )
    assert res == [
        {"ok": False, "text": "unknown goal type explode", "v": None},
        {"ok": False, "text": "unknown object tv9", "v": None},
    ]


LEVEL = {
    "id": "t",
    "goals": [{"type": "part_pieces", "kind": "glass", "n": 4}],
    "hint": "Aim at the screen.",
    "stars": [
        {"charges_at_most": 1},
        {"yield_at_most": 0.15},
        {"score_at_least": 400},
        {
            "text": "A pole piece 2 m away",
            "goal": {"type": "body_distance", "match": "/pole_", "distance_m": 2},
        },
        {
            "goal": {
                "type": "mass_outside",
                "radius_m": 1,
                "fraction": 0.1,
                "object": "tv9",
            }
        },  # understood, never met
        {"bogus": 3},  # not understood: skipped
        {
            "goal": {"type": "nope"}
        },  # unknown goal type: skipped (the probe gives it no value)
        {"charges_at_most": True},  # a bool is not a number in JS: skipped
        "score_at_least: 5",
    ],
}


def test_criteria_texts_and_skipped_entries():
    assert [c.text for c in criteria(LEVEL)] == [
        "1 charge or fewer",
        "Total yield 0.15 or less",
        "Score 400 or more",
        "A pole piece 2 m away",
        "Extra goal: mass_outside",
    ]
    assert criteria({"stars": [{"charges_at_most": 3}]})[0].text == "3 charges or fewer"
    assert criteria({"goals": []}) == [] and criteria({"stars": "x"}) == []


def test_star_rows_when_goals_are_met():
    got, mx, rows = stars(LEVEL, ST, 1, 0.1 + 0.05)
    assert (
        0.1 + 0.05 > 0.15 and EPS == 1e-9
    )  # the float sum is above 0.15: EPS lets it count
    assert (got, mx) == (5, 6)
    assert rows == [
        {"text": "1 charge or fewer", "ok": True, "v": "1 charge"},
        {"text": "Total yield 0.15 or less", "ok": True, "v": "yield 0.15"},
        {"text": "Score 400 or more", "ok": True, "v": "score 532"},
        {"text": "A pole piece 2 m away", "ok": True, "v": "2.00 m for /pole_"},
        {"text": "Extra goal: mass_outside", "ok": False, "v": "unknown object tv9"},
    ]


def test_each_criterion_can_fail():
    got, mx, rows = stars(LEVEL, ST, 2, 0.16)
    assert [r["ok"] for r in rows] == [False, False, True, True, False]
    assert (rows[0]["v"], rows[1]["v"]) == ("2 charges", "yield 0.16") and (
        got,
        mx,
    ) == (3, 6)
    strict = dict(
        LEVEL,
        stars=[
            {"score_at_least": 533},
            {"goal": {"type": "body_distance", "match": "/pole_", "distance_m": 2.01}},
        ],
    )
    assert stars(strict, ST, 1, 0.1)[:2] == (1, 3)


def test_stars_count_only_when_the_goals_are_met():
    lost = dict(LEVEL, goals=[{"type": "part_pieces", "kind": "glass", "n": 5}])
    got, mx, rows = stars(lost, ST, 1, 0.1)
    assert (got, mx) == (0, 6) and rows[0][
        "ok"
    ]  # criteria still report, but no star without the goals
    assert stars(dict(LEVEL, stars=[]), ST, 9, 9.0) == (1, 1, [])


def test_hint_after_two_failed_tries():
    assert (
        show_hint(LEVEL, 1) is None
        and show_hint(LEVEL, 2) == "Aim at the screen."
        and show_hint(LEVEL, 5)
    )
    assert show_hint(LEVEL, 3, win=True) is None
    assert (
        show_hint({"hint": ""}, 3) is None
        and show_hint({}, 3) is None
        and show_hint({"hint": 7}, 3) is None
    )


def test_every_level_star_criterion_is_understood():
    import yaml  # dev venv only: the module under test itself is stdlib-only

    levels = yaml.safe_load(LEVELS.read_text(encoding="utf-8"))
    assert levels
    for lv in levels:
        assert len(lv["stars"]) == 2 and len(criteria(lv)) == 2, lv["id"]
        objs = lv["scene"][
            "objects"
        ]  # one body per object, 1 m from its start, to check every goal is known
        result = dict(
            RESULT,
            objects=[
                {"id": o["id"], "asset": o["asset"], "origin": o["pose"]["pos"]}
                for o in objs
            ],
            bodies=[
                body(
                    f"{o['id']}/a",
                    o["id"],
                    f"/World/{o['id']}/pole_a",
                    1.0,
                    [o["pose"]["pos"][0] + 1, 0, o["pose"]["pos"][2]],
                )
                for o in objs
            ],
            pieces=[piece(f"{o['id']}/c0", o["id"], "glass") for o in objs],
        )
        st = stats(result)
        assert all(r["v"] is not None for r in evaluate(lv, st)), lv["id"]
        got, mx, rows = stars(lv, st, 1, 0.1)
        assert mx == 3 and 0 <= got <= 3 and len(rows) == 2, lv["id"]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} passed")
