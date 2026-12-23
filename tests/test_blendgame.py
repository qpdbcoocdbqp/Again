"""The Blender version of the game (app/boom/blendgame): the native engine session it runs, and the whole flow in bpy.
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
SCENE = {"seed": 42, "objects": [TV]}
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


def session() -> engine.Session:
    s = engine.Session(ROOT)
    s.open(SCENE)
    return s


def test_open_settles_the_scene_and_keeps_it():
    if not ready():
        return
    s = session()
    try:
        st = s.call("op", op="turn", object="tv1")["state"]  # works on the kept scene
        assert [o["id"] for o in st["objects"]] == ["tv1"] and len(st["pieces"]) == 21
        assert len(st["bodies"]) == len(st["poses"]) and 0 < st["settle_steps"] <= 600
        assert (
            all(p["fragment"] is None for p in st["pieces"])
            and st["frames"]["tv1"]["wall"] is None
        )
        r = s.detonate(42, [])
        assert r.frames.shape[0] == 1 and not r.result["detonated"]
    finally:
        s.close()


def test_same_charges_same_run_and_another_seed_another_run():
    if not ready():
        return
    s = session()
    try:
        a, b = (
            s.detonate(42, [CHARGE]),
            s.detonate(42, [CHARGE]),
        )  # the settled scene stays as it was
        assert a.frames.shape == b.frames.shape and np.array_equal(a.frames, b.frames)
        assert (
            a.result["detonated"] and a.frames.shape[1] == len(a.result["bodies"]) > 5
        )
        frag = next(p for p in a.result["pieces"] if p["fragment"])
        pos, nrm, tris = a.fragment(frag)
        assert pos.shape == nrm.shape and tris.max() < len(pos) and len(tris) > 0
        c = s.detonate(43, [CHARGE])
        assert c.frames.shape != a.frames.shape or not np.array_equal(
            c.frames, a.frames
        )
        fresh = session()  # a new process from the same scene: the same run
        try:
            assert np.array_equal(fresh.detonate(42, [CHARGE]).frames, a.frames)
        finally:
            fresh.close()
    finally:
        s.close()


def test_errors_leave_the_session_working():
    if not ready():
        return
    s = session()
    try:
        try:
            s.detonate(42, [{**CHARGE, "chunk": "nope"}])
            raise AssertionError("expected EngineError")
        except engine.EngineError as e:
            assert "unknown chunk tv1/nope" in str(e), e
        try:
            s.op("remove", object="tv1")
            raise AssertionError("expected EngineError")
        except engine.EngineError as e:
            assert "last object" in str(e), e
        assert s.detonate(42, [CHARGE]).result["detonated"]
    finally:
        s.close()


def test_a_dead_engine_restarts_with_the_scene_it_had():
    if not ready():
        return
    s = session()
    try:
        turned = s.op("turn", object="tv1")["state"]["objects"]
        s.proc.kill()
        s.proc.wait()
        again = s.op("turn", object="tv1")["state"][
            "objects"
        ]  # restarts, replays the turned scene, turns it on
        step = (again[0]["pose"]["yaw"] - turned[0]["pose"]["yaw"]) % 360
        assert abs(step - 90) < 1, (turned, again)
        assert s.proc.poll() is None
    finally:
        s.close()


def test_a_refused_open_keeps_the_scene_to_replay():
    if not ready():
        return
    s = session()
    try:
        turned = s.op("turn", object="tv1")["state"]["objects"]
        try:
            s.open({"seed": 1, "objects": [{**TV, "asset": "no_such_asset"}]}, settle=False)
            raise AssertionError("expected EngineError")
        except engine.EngineError:
            pass
        s.proc.kill()
        s.proc.wait()
        again = s.op("turn", object="tv1")["state"]["objects"]  # replays the turned scene, not nothing
        assert abs((again[0]["pose"]["yaw"] - turned[0]["pose"]["yaw"]) % 360 - 90) < 1, (turned, again)
    finally:
        s.close()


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
    found = sorted(
        Path("C:/Program Files/Blender Foundation").glob("Blender 5.*/blender.exe")
    )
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
        r = subprocess.run(
            [
                str(app),
                "--enable-event-simulate",
                "--factory-startup",
                "-p",
                "0",
                "0",
                "1600",
                "900",
                "--python",
                "app/boom/blendgame/start.py",
                "--python",
                "tests/blendgame_gui.py",
            ],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            cwd=ROOT,
            env={**os.environ, "BOOM_GUI_OUT": out},
        )
        log = (
            (Path(out) / "gui_log.txt").read_text(encoding="utf-8")
            if (Path(out) / "gui_log.txt").exists()
            else ""
        )
    assert log.rstrip().endswith("DONE") and "FAIL" not in log, (
        log + r.stdout[-2000:] + r.stderr[-2000:]
    )
    # an exception in a panel's draw() or an operator only reaches the console
    assert "Traceback" not in r.stdout + r.stderr, r.stdout[-3000:] + r.stderr[-3000:]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
