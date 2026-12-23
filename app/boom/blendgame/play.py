"""Play the Blender game headless (the bpy module), for scripted runs, checks and renders.

    python -m app.boom.blendgame.play --asset monitor_c01 --charge obj1/c0:2.0 --render out.png
    python -m app.boom.blendgame.play --charge obj1/c12:1.0:shaped --charge obj1/c3:0.5:inside --new-seed --save run.blend
    python -m app.boom.blendgame.play --add monitor_c01 --op obj2:mount=wall --op obj1:turn --charge obj2/c0:1.5

The scene is the sandbox: --asset as obj1, then every --add (obj2, obj3, ... on free floor). An --op is a Move tool
action OBJECT:turn | flip | reset | remove | mount=floor|ceiling|wall (flip as seen from the game camera), applied in
order before the charges. A charge is OBJECT/CHUNK:YIELD[:shaped][:inside], placed like the tests of the other
versions place it (Sim::charge_at): on the chunk's vertex nearest its area centroid, with that vertex's normal. Prints
the result card and, with --json, the statistics as JSON. --render writes a PNG of --frame (a number or "end";
default end).
"""

import argparse
import json
import sys

import numpy as np

from . import game, stats, ui
from .glb import read_chunks


def charge_at(obj: str, chunk: str, yld: float, ctype: str, inside: bool) -> dict:
    asset = next(o["asset"] for o in game.S.spec["objects"] if o["id"] == obj)
    m = read_chunks(game.S.root / "data" / asset / "boom" / "pieces.glb")[chunk]
    t = m.positions[m.triangles]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    c = (t.mean(1) * area[:, None]).sum(0) / max(area.sum(), 1e-12)
    i = int(np.argmin(((m.positions - c) ** 2).sum(1)))
    normal = m.normals[i] if m.normals is not None else np.array([0.0, 1.0, 0.0])
    ch = {
        "object": obj,
        "chunk": chunk,
        "point": m.positions[i].tolist(),
        "normal": normal.tolist(),
        "type": ctype,
        "yield": yld,
    }
    if inside:  # a little behind the surface, facing out: what the inside pick gives for a ray along -normal
        ch["point"] = (m.positions[i] - 0.01 * normal).tolist()
        ch["inside"] = True
    return ch


def parse_charge(s: str) -> dict:
    target, yld, *flags = s.split(":")
    obj, chunk = target.split("/")
    return charge_at(
        obj,
        chunk,
        float(yld),
        "shaped" if "shaped" in flags else "blast",
        "inside" in flags,
    )


def move(s: str) -> str | None:
    """One --op: OBJECT:turn | flip | reset | remove | mount=TO. An error message if it is refused."""
    obj, _, op = s.partition(":")
    op, _, arg = op.partition("=")
    if obj not in {o["id"] for o in game.S.spec["objects"]}:
        return f"no object {obj}"
    if op == "turn":
        return game.turn(obj)
    if op == "flip":
        return game.flip(ui.camera_right(game.bpy.context), obj)
    if op == "reset":
        return game.reset_pose(obj)
    if op == "remove":
        return game.remove_object(obj)
    if op == "mount" and arg in ("floor", "ceiling", "wall"):
        return game.mount(arg, obj)
    return f"unknown op {op}{'=' + arg if arg else ''}"


def render(path: str, frame: str, engine_name: str):
    sc = game.bpy.context.scene
    sc.frame_set(sc.frame_end if frame == "end" else int(frame))
    sc.render.engine = engine_name
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = (
        960,
        540,
        100,
    )
    sc.render.filepath = path
    game.bpy.ops.render.render(write_still=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--asset", default="monitor_c01")
    p.add_argument("--seed", type=int)
    p.add_argument("--add", action="append", default=[], help="add an object (asset) to the scene")
    p.add_argument("--op", action="append", default=[], help="Move tool action OBJECT:OP[=ARG]")
    p.add_argument("--charge", action="append", default=[])
    p.add_argument(
        "--inner",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="inner colliders on (default)",
    )
    p.add_argument(
        "--new-seed",
        action="store_true",
        help="after the run, detonate again with the next seed",
    )
    p.add_argument("--render")
    p.add_argument("--frame", default="end")
    p.add_argument("--render-engine", default="BLENDER_WORKBENCH")
    p.add_argument("--save")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    game.bpy.ops.wm.read_factory_settings(use_empty=True)
    game.open_sandbox(a.asset, game.DEFAULT_SEED if a.seed is None else a.seed, not a.inner)
    for asset in a.add:
        err = game.add_object(asset)
        if err:
            print(f"add {asset}: {err}", file=sys.stderr)
            return 2
    for o in a.op:
        err = move(o)
        if err:
            print(f"op {o}: {err}", file=sys.stderr)
            return 2
    for s in a.charge:
        err = game.place(parse_charge(s))
        if err:
            print(f"charge {s}: {err}", file=sys.stderr)
            return 2
    if a.charge:
        err = game.detonate()
        if err:
            print(err, file=sys.stderr)
            return 2
        if a.new_seed:
            print("\n".join(game.S.report), "\n-- new seed")
            game.new_seed()
    print("\n".join(game.S.report))
    if a.json and game.S.run:
        st = stats.stats(game.S.run.result)
        print(
            json.dumps(
                {
                    "seed": game.S.spec["seed"],
                    "score": st.score,
                    "bodies": st.bodies,
                    "pieces": st.pieces,
                    "spread_rms_m": st.spread_rms_m,
                    "frames": game.bpy.context.scene.frame_end,
                }
            )
        )
    if a.render:
        render(a.render, a.frame, a.render_engine)
    if a.save:
        game.bpy.ops.wm.save_as_mainfile(filepath=a.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
