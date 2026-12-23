"""The simulation engine of the Blender game: the native boom-sim CLI (native/boom-sim), run as a subprocess.

Blender's rigid bodies cannot be given the blast's impulses (no initial velocity, see the game's README section), so the
explosion is simulated by the same Rapier code as the native game and played back in Blender as keyframes.

    run(root, scene) -> Run         settle (no charges) or settle + detonate + explosion (with charges)
    levels(root)                    app/boom/levels.yaml as a list of dicts
    ready_assets(root)              assets under data/ with game data (boom/physics.json + boom/pieces.glb)

stdlib + numpy only: this module also runs in Blender's bundled Python.
"""

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = (
    Path(__file__).resolve().parents[3]
)  # the repository, when the add-on runs from it
TIMEOUT_S = 600


class EngineError(RuntimeError):
    pass


def project_root(root: str | Path | None = None) -> Path:
    """`root`, else $BOOM_ROOT, else the repository this file is in."""
    return Path(root or os.environ.get("BOOM_ROOT") or ROOT)


def exe(root: Path) -> Path:
    p = (
        root
        / "native"
        / "target"
        / "release"
        / ("boom-sim.exe" if os.name == "nt" else "boom-sim")
    )
    if not p.is_file():
        raise EngineError(
            f"{p} is missing: build it with `cargo build --release -p boom-sim` in {root / 'native'}"
        )
    return p


def _call(root: Path, args: list[str], stdin: str | None = None) -> str:
    r = subprocess.run(
        [str(exe(root)), *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if r.returncode != 0:
        raise EngineError(r.stderr.strip() or f"boom-sim exited with {r.returncode}")
    return r.stdout


def levels(root: Path) -> list[dict]:
    return json.loads(
        _call(root, ["levels", str(root / "app" / "boom" / "levels.yaml")])
    )


def ready_assets(root: Path) -> list[str]:
    data = root / "data"
    return sorted(
        p.parent.parent.name
        for p in data.glob("*/boom/pieces.glb")
        if (p.parent / "physics.json").is_file()
    )


@dataclass
class Run:
    """One engine run. frames: (steps, bodies, 7) float32 poses (x y z qx qy qz qw, Y-up) of result["bodies"]."""

    result: dict
    frames: np.ndarray
    floats: np.ndarray
    ints: np.ndarray

    @property
    def dt(self) -> float:
        return self.result["dt"]

    def fragment(self, piece: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions (N, 3), normals (N, 3), triangles (M, 3) of a fragment piece (piece["fragment"] is not None)."""
        f = piece["fragment"]
        o, n = f["pos"], f["vertices"]
        pos = self.floats[o : o + 3 * n].reshape(-1, 3)
        nrm = self.floats[o + 3 * n : o + 6 * n].reshape(-1, 3)
        tris = self.ints[f["idx"] : f["idx"] + f["indices"]].reshape(-1, 3)
        return pos, nrm, tris


def run(root: Path, scene: dict) -> Run:
    out = Path(tempfile.mkdtemp(prefix="boom-sim-"))
    try:
        _call(root, ["run", str(root / "data"), str(out)], json.dumps(scene))
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        frames = np.fromfile(out / "frames.bin", dtype="<f4").reshape(
            result["steps"], len(result["bodies"]), 7
        )
        return Run(
            result,
            frames,
            np.fromfile(out / "fragments.bin", dtype="<f4"),
            np.fromfile(out / "indices.bin", dtype="<u4"),
        )
    finally:
        shutil.rmtree(out, ignore_errors=True)
