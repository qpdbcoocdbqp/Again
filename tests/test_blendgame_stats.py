"""Checks for app/boom/blendgame/stats.py (results of a boom-sim result.json) on synthetic results.
Run: python -m tests.test_blendgame_stats  (also pytest-compatible)."""

import math

from app.boom.blendgame.stats import js_round, stats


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
    ) == (0, 0, 0, 0, 0, 0)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} passed")
