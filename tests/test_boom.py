"""Checks for the explosion game's data (need data/monitor_c01 and data/misc_pole_bamboo_a01 downloaded).
Run: python -m tests.test_boom  (also pytest-compatible)."""
import pytest

from app.asset import load_parts
from app.boom.prepare import DEFAULT_PHYSICS, components, prepare

TV = prepare("monitor_c01")
POLE = prepare("misc_pole_bamboo_a01")


def test_chunks_are_the_parts_connected_components():
    parts = load_parts("monitor_c01")
    assert len(TV["chunks"]) == sum(len(components(p)) for p in parts) == 21
    assert sum(c["tris"] for c in TV["chunks"]) == sum(len(p.triangles) for p in parts) == 51057
    assert all(c["tris"] > 0 and c["area"] > 0 and c["mass"] > 0 for c in TV["chunks"])


def test_every_part_has_its_asset_physics_material():
    for d in (TV, POLE):
        for p in d["parts"]:
            assert p["density"] != DEFAULT_PHYSICS["density"], p["name"]
    steel = next(p for p in TV["parts"] if p["material"] == "m_opaque__metal__chrome_a01")
    assert (steel["density"], steel["kind"]) == (7850.0, "metal")
    assert sum(p["screen"] for p in TV["parts"]) == 1
    assert next(p for p in TV["parts"] if p["screen"])["kind"] == "glass"


def test_masses_are_plausible():
    assert 1 <= TV["mass_kg"] <= 3, TV["mass_kg"]
    assert 0.3 <= POLE["mass_kg"] <= 1.5, POLE["mass_kg"]


def test_monitor_bodies_and_joints():
    n = len(TV["bodies"])
    assert n == 5 and len(TV["joints"]) == 4
    assert {j["type"] for j in TV["joints"]} == {"revolute", "prismatic", "fixed"}
    for j in TV["joints"]:
        assert 0 <= j["body0"] < n and 0 <= j["body1"] < n and j["body0"] != j["body1"]
        if j["type"] != "fixed":  # a fixed joint has no axis
            assert abs(sum(a * a for a in j["axis"]) - 1) < 1e-6
    for j in (j for j in TV["joints"] if j["type"] == "prismatic"):  # the buttons: a few tenths of a millimetre
        assert j["limits"] and j["limits"][0] <= j["limits"][1]
    # each chunk belongs to exactly one body
    assert sorted(c for b in TV["bodies"] for c in b["chunks"]) == sorted(c["node"] for c in TV["chunks"])


def test_glb_and_json_are_written():
    from app.boom.prepare import out_dir
    for a in ("monitor_c01", "misc_pole_bamboo_a01"):
        assert (out_dir(a) / "pieces.glb").stat().st_size > 0 and (out_dir(a) / "physics.json").exists()


def test_glb_colours_are_exact_linear_and_glass_is_the_game_glass():
    import json
    import struct

    from app.boom.prepare import GLASS_LOOK, out_dir, srgb_to_linear
    raw = (out_dir("monitor_c01") / "pieces.glb").read_bytes()
    doc = json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]])
    factors = {m["name"]: m["pbrMetallicRoughness"]["baseColorFactor"] for m in doc["materials"]}
    for i, p in enumerate(TV["parts"]):
        src = GLASS_LOOK["base_color"] if p["kind"] == "glass" else p["color"]
        # linear (glTF), and not rounded to 8 bits: the glass would be black
        assert factors[f"p{i}"][:3] == pytest.approx([srgb_to_linear(c) for c in src], abs=1e-6), p["name"]
    assert any(p["kind"] == "glass" for p in TV["parts"])
