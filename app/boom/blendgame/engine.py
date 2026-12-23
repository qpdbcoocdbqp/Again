"""The simulation engine of the Blender game: `boom-sim serve` (native/boom-sim), a long-running process that keeps
the settled scene and answers one JSON line per request.

Blender's rigid bodies cannot be given the blast's impulses (no initial velocity), so settling, the Move tool's rules
(native/boom-core/src/moves.rs) and the explosion all run in the same Rapier code as the native game; Blender builds,
previews, keyframes and renders.

    s = Session(root)
    state = s.open(scene)                              # settle; STATE: objects (rest poses), bodies, poses, pieces, frames
    state = s.op("turn", object="obj1")["state"]       # turn / flip / reset / mount / add / remove, then settle again
    s.drag_start(...); s.drag_move(...); s.drag_end(True)
    run = s.detonate(seed, charges)                    # Run: result.json + recorded poses + fragment meshes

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


def ready_assets(root: Path) -> list[str]:
    """Assets under data/ with game data (boom/physics.json + boom/pieces.glb)."""
    data = root / "data"
    return sorted(
        p.parent.parent.name
        for p in data.glob("*/boom/pieces.glb")
        if (p.parent / "physics.json").is_file()
    )


@dataclass
class Run:
    """One explosion. frames: (steps, bodies, 7) float32 poses (x y z qx qy qz qw, Y-up) of result["bodies"]."""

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


def read_run(out: Path) -> Run:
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


class Session:
    """A `boom-sim serve` process. If it dies, the next request starts a new one and first reopens the last scene
    (with its rest poses, so nothing settles differently)."""

    def __init__(self, root: Path):
        self.root = root
        self.proc: subprocess.Popen | None = None
        self.scene: dict | None = (
            None  # the scene the engine holds now (objects with rest poses)
        )
        self.log = (
            Path(tempfile.gettempdir()) / f"boom-sim-{os.getpid()}.log"
        )  # the engine's stderr

    def _start(self):
        with open(self.log, "wb") as err:  # the child keeps its own handle
            self.proc = subprocess.Popen(
                [str(exe(self.root)), "serve", str(self.root / "data")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def _send(self, req: dict) -> dict:
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except OSError:
            line = ""
        if (
            not line
        ):  # the process ended: say why (its stderr) and start afresh next time
            code = self.proc.wait(timeout=10)
            self.proc = None
            why = (
                self.log.read_text(encoding="utf-8", errors="replace").strip()[-500:]
                if self.log.exists()
                else ""
            )
            raise EngineError(f"the engine stopped ({why or f'exit code {code}'})")
        reply = json.loads(line)
        if "error" in reply:
            raise EngineError(reply["error"])
        return reply

    def call(self, cmd: str, **kw) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
            if cmd != "open" and self.scene is not None:
                try:
                    self._send({"cmd": "open", "scene": self.scene, "settle": False})
                except EngineError:
                    self._kill()  # a process without the scene must not look like a ready one next time
                    raise
        reply = self._send({"cmd": cmd, **kw})
        if "state" in reply and self.scene is not None:
            self.scene["objects"] = reply["state"]["objects"]
        return reply

    def open(self, scene: dict, settle: bool = True) -> dict:
        """Build and keep `scene`. If the engine refuses it, it keeps the scene it had, and so does the replay copy."""
        spec = {k: v for k, v in scene.items() if k != "charges"}
        reply = self._send_open(spec, settle)
        self.scene = {**spec, "objects": reply["state"]["objects"]}
        return reply["state"]

    def _send_open(self, spec: dict, settle: bool) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self._start()  # nothing to replay: this open replaces the scene
        return self._send({"cmd": "open", "scene": spec, "settle": settle})

    def _kill(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait(timeout=10)
            self.proc = None

    def op(self, op: str, **kw) -> dict:
        """{"state", "selected"} after the change (see boom-sim serve)."""
        return self.call("op", op=op, **kw)

    def drag_start(self, obj: str, origin, direction, hit) -> None:
        self.call(
            "drag_start",
            object=obj,
            ray={"o": list(origin), "d": list(direction)},
            hit=list(hit),
        )

    def drag_move(
        self, origin, direction, delta_px, shift: bool, camera_right
    ) -> list[dict]:
        return self.call(
            "drag_move",
            ray={"o": list(origin), "d": list(direction)},
            delta_px=list(delta_px),
            shift=shift,
            camera_right=list(camera_right),
        )["previews"]

    def drag_end(self, commit: bool) -> dict:
        return self.call("drag_end", commit=commit)

    def detonate(self, seed: int, charges: list) -> Run:
        out = Path(tempfile.mkdtemp(prefix="boom-sim-"))
        try:
            self.call("detonate", seed=seed, charges=charges, out=str(out))
            return read_run(out)
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
        self.proc = None
