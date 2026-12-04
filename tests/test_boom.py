"""Checks for the explosion game's data (need data/TV_a01 and data/IV_pole_b01 downloaded).
Run: python -m tests.test_boom  (also pytest-compatible)."""
from app.asset import load_parts
from app.boom.prepare import DEFAULT_PHYSICS, components, prepare
from app.boom.serve import WEB_DIR, inside

TV = prepare("TV_a01")
POLE = prepare("IV_pole_b01")


def test_chunks_are_the_parts_connected_components():
    parts = load_parts("TV_a01")
    assert len(TV["chunks"]) == sum(len(components(p)) for p in parts) == 132
    assert sum(c["tris"] for c in TV["chunks"]) == sum(len(p.triangles) for p in parts) == 136861
    assert all(c["tris"] > 0 and c["area"] > 0 and c["mass"] > 0 for c in TV["chunks"])


def test_every_part_has_its_asset_physics_material():
    for d in (TV, POLE):
        for p in d["parts"]:
            assert p["density"] != DEFAULT_PHYSICS["density"], p["name"]
    steel = next(p for p in TV["parts"] if p["material"] == "m_opaque__metal__steel_a01")
    assert (steel["density"], steel["kind"]) == (7850.0, "metal")
    assert sum(p["screen"] for p in TV["parts"]) == 1
    assert next(p for p in TV["parts"] if p["screen"])["kind"] == "glass"


def test_masses_are_plausible():
    assert 10 <= TV["mass_kg"] <= 25, TV["mass_kg"]
    assert 10 <= POLE["mass_kg"] <= 40, POLE["mass_kg"]


def test_pole_bodies_and_joints():
    assert len(POLE["bodies"]) == 22 and len(POLE["joints"]) == 21
    assert {j["type"] for j in POLE["joints"]} == {"revolute", "prismatic"}
    for j in POLE["joints"]:
        assert 0 <= j["body0"] < 22 and 0 <= j["body1"] < 22 and j["body0"] != j["body1"]
        assert abs(sum(a * a for a in j["axis"]) - 1) < 1e-6
    lifts = [j for j in POLE["joints"] if j["type"] == "prismatic"]
    assert all(j["limits"] and j["limits"][1] > 0.4 for j in lifts)  # the telescopic pole: 0..0.41 m
    # each chunk belongs to exactly one body
    assert sorted(n for b in POLE["bodies"] for n in b["chunks"]) == sorted(c["node"] for c in POLE["chunks"])


def test_glb_and_json_are_written():
    from app.boom.prepare import out_dir
    for a in ("TV_a01", "IV_pole_b01"):
        assert (out_dir(a) / "pieces.glb").stat().st_size > 0 and (out_dir(a) / "physics.json").exists()


def test_static_files_stay_inside_their_folder():
    assert inside(WEB_DIR, "game.js") is not None
    assert inside(WEB_DIR, "../serve.py") is None
    assert inside(WEB_DIR, "../../../pyproject.toml") is None
    assert inside(WEB_DIR, "missing.js") is None


def test_server_error_with_multiline_non_latin_message_is_a_valid_response():
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from app.boom import serve

    def broken(name, force=False):
        raise ValueError("建置失敗\nsecond line")

    original, serve.prepare = serve.prepare, broken
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/asset/TV_a01/physics.json", timeout=10)
        raise AssertionError("expected HTTP 500")
    except urllib.error.HTTPError as e:
        assert e.code == 500
        assert "建置失敗" in e.read().decode("utf-8")
    finally:
        serve.prepare = original
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} passed")
