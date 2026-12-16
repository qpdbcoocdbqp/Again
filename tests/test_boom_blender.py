"""Blender import of an asset's game pieces (app/boom/blender.py). bpy and pxr cannot share a process, so it runs as a
subprocess. Skipped when bpy or the asset is missing. Run: python -m tests.test_boom_blender"""
import importlib.util
import subprocess
import sys
from pathlib import Path

ASSET = "monitor_c01"


def test_blender_import(tmp_path=None):
    if importlib.util.find_spec("bpy") is None or not Path(f"data/{ASSET}/boom/pieces.glb").exists():
        print("skipped: bpy or the asset is missing")
        return
    out = Path(tmp_path or "data") / "roundtrip.glb"
    r = subprocess.run([sys.executable, "-m", "app.boom.blender", ASSET, "--export", str(out)], capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0 and "PROBLEM" not in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    assert "21 chunks" in r.stdout and out.exists()
    out.unlink()


if __name__ == "__main__":
    test_blender_import()
    print("ok test_blender_import")
