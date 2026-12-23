"""The Blender version of the game (app/boom/blendgame): the native engine it runs, and the whole flow in bpy.
Needs native/target/release/boom-sim (cargo build --release -p boom-sim in native/) and data/monitor_c01; the flow
also needs bpy. Skipped otherwise. Run: python -m tests.test_blendgame  (also pytest-compatible)."""

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from app.boom.blendgame import engine

ROOT = engine.project_root()
TV = {"id": "tv1", "asset": "monitor_c01", "pose": {"pos": [0, 0, 0], "yaw": 0}}
CHARGE = {
    "object": "tv1",
    "chunk": "c0",
    "point": [0, 0.3, 0],
    "normal": [0, 0, 1],
    "type": "blast",
    "yield": 1.0,
}


def ready() -> bool:
    try:
        engine.exe(ROOT)
    except engine.EngineError as e:
        print(f"skipped: {e}")
        return False
    if "monitor_c01" not in engine.ready_assets(ROOT):
        print("skipped: data/monitor_c01 has no game data")
        return False
    return True


def test_levels_come_from_levels_yaml():
    if not ready():
        return
    ids = [lv["id"] for lv in engine.levels(ROOT)]
    assert ids[:2] == ["clear_out", "glass_only"] and len(ids) >= 5


def test_settle_only_gives_one_frame_of_whole_chunks():
    if not ready():
        return
    r = engine.run(ROOT, {"seed": 42, "objects": [TV]})
    assert r.frames.shape[0] == 1 and not r.result["detonated"]
    assert len(r.result["pieces"]) == 21 and all(
        p["fragment"] is None for p in r.result["pieces"]
    )
    assert 0 < r.result["settle_steps"] <= 600


def test_same_scene_same_run_and_another_seed_another_run():
    if not ready():
        return
    scene = {"seed": 42, "objects": [TV], "charges": [CHARGE]}
    a, b = engine.run(ROOT, scene), engine.run(ROOT, scene)
    assert a.frames.shape == b.frames.shape and np.array_equal(a.frames, b.frames)
    assert a.result["detonated"] and a.frames.shape[1] == len(a.result["bodies"]) > 5
    frag = next(p for p in a.result["pieces"] if p["fragment"])
    pos, nrm, tris = a.fragment(frag)
    assert pos.shape == nrm.shape and tris.max() < len(pos) and len(tris) > 0
    c = engine.run(ROOT, {**scene, "seed": 43})
    assert c.frames.shape != a.frames.shape or not np.array_equal(c.frames, a.frames)


def test_unknown_chunk_is_an_error_not_a_crash():
    if not ready():
        return
    try:
        engine.run(
            ROOT, {"seed": 1, "objects": [TV], "charges": [{**CHARGE, "chunk": "nope"}]}
        )
        raise AssertionError("expected EngineError")
    except engine.EngineError as e:
        assert "unknown chunk tv1/nope" in str(e)


def test_blender_flow():
    if not ready():
        return
    if importlib.util.find_spec("bpy") is None:
        print("skipped: bpy is not installed")
        return
    r = subprocess.run(
        [sys.executable, "-m", "tests.blendgame_flow"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        cwd=ROOT,
    )
    assert r.returncode == 0 and "ALL OK" in r.stdout, (
        r.stdout[-3000:] + r.stderr[-3000:]
    )


def blender_app() -> Path | None:
    """$BLENDER, else the default Windows install of Blender 5.x."""
    if os.environ.get("BLENDER"):
        return Path(os.environ["BLENDER"])
    found = sorted(Path("C:/Program Files/Blender Foundation").glob("Blender 5.*/blender.exe"))
    return found[-1] if found else None


def test_blender_window():
    """Real window: clicks in the viewport and on the sidebar, the game keys, the sandbox (tests/blendgame_gui.py)."""
    if not ready():
        return
    app = blender_app()
    if app is None or not app.is_file():
        print("skipped: no Blender app (set BLENDER to blender.exe)")
        return
    with tempfile.TemporaryDirectory() as out:
        r = subprocess.run([str(app), "--enable-event-simulate", "--factory-startup", "-p", "0", "0", "1600", "900",
                            "--python", "app/boom/blendgame/start.py", "--python", "tests/blendgame_gui.py"],
                           capture_output=True, text=True, timeout=600, check=False, cwd=ROOT, env={**os.environ, "BOOM_GUI_OUT": out})
        log = (Path(out) / "gui_log.txt").read_text(encoding="utf-8") if (Path(out) / "gui_log.txt").exists() else ""
    assert log.rstrip().endswith("DONE") and "FAIL" not in log, log + r.stdout[-2000:] + r.stderr[-2000:]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
