"""Game flow in Blender (bpy): build a scene, place charges, detonate, replay. No UI here (see ui.py), so a headless
bpy session runs exactly what the buttons do.

Frames: everything of the game lives under the empty "Boom", which turns the engine's Y-up frame into Blender's Z-up;
below it a body empty per rigid body (its pose from the engine) and, below that, one object per piece whose mesh is in
the asset's own frame (identity local transform). So a piece object's local frame is the asset frame, the frame charge
points and normals are given in (scene.js).

After detonation every body empty carries the recorded poses as keyframes (DT = 1/120 s steps, sampled at the scene's
frame rate): Again plays the same timeline, New seed simulates again from the settled scene.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import engine, stats
from .glb import read_chunks

COLLECTION = "Boom"
ROOT = "Boom"
FPS = 60
SANDBOX = {"max_charges": 8, "max_yield": 2.0, "seed": 42}
DEFAULT_ROOM = {"size_m": [12, 12], "height_m": 4}
CHARGE_TYPES = ("blast", "shaped")
MARKER_RADIUS = 0.012  # m
INSIDE_GAP = (
    0.002  # m: the exit hit must be this far past the entry (pickInside in view.js)
)
LINEAR = 1  # index of 'LINEAR' in Keyframe.interpolation


@dataclass
class State:
    root: Path = field(default_factory=engine.project_root)
    level: dict | None = None
    spec: dict | None = None  # scene without charges: seed, objects, room, skip_covered
    charges: list = field(default_factory=list)
    settled: engine.Run | None = None  # engine run without charges: the poses to aim at
    run: engine.Run | None = None  # last explosion
    mode: str = "empty"  # empty -> aim -> done
    report: list = field(default_factory=list)  # lines of the result card
    failed: dict = field(default_factory=dict)  # level id -> failed tries
    meshes: dict = field(default_factory=dict)  # asset -> {node: bpy mesh}
    view: tuple | None = None  # (target, eye) of the game camera, Blender frame
    stats: object = None


S = State()


def rules() -> dict:
    return S.level or SANDBOX


# ---------------------------------------------------------------- scene objects
def _collection():
    col = bpy.data.collections.get(COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COLLECTION)
        bpy.context.scene.collection.children.link(col)
    return col


def _new(name, data=None, parent=None):
    o = bpy.data.objects.new(name, data)
    _collection().objects.link(o)
    o.parent = parent
    return o


def _remove(objs):
    for o in list(objs):
        data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if (
            isinstance(data, bpy.types.Mesh)
            and data.users == 0
            and data.get("boom_fragment")
        ):
            bpy.data.meshes.remove(data)


def root_obj():
    return bpy.data.objects.get(ROOT)


def clear():
    col = bpy.data.collections.get(COLLECTION)
    if col:
        _remove(col.objects)
    S.run, S.settled, S.mode, S.report = None, None, "empty", []


def _material(asset: str, i: int, part: dict):
    name = f"boom:{asset}:p{i}"
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if part["kind"] == "glass":
        bsdf.inputs["Base Color"].default_value = (0.02, 0.025, 0.03, 1)
        bsdf.inputs["Roughness"].default_value = 0.04
        bsdf.inputs["Transmission Weight"].default_value = 0.6
        m.diffuse_color = (0.05, 0.06, 0.07, 1)
    else:
        rgb = [
            c**2.2 for c in part["color"]
        ]  # sRGB -> linear, like THREE.SRGBColorSpace in assets.js
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
        bsdf.inputs["Roughness"].default_value = part["roughness"]
        bsdf.inputs["Metallic"].default_value = part["metallic"]
        m.diffuse_color = (*rgb, 1)
        m.roughness, m.metallic = part["roughness"], part["metallic"]
    return m


def _mesh(name, pos, tris, material, normals=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", np.ascontiguousarray(pos, dtype=np.float32).ravel())
    me.loops.add(tris.size)
    me.loops.foreach_set(
        "vertex_index", np.ascontiguousarray(tris, dtype=np.int32).ravel()
    )
    me.polygons.add(len(tris))
    me.polygons.foreach_set("loop_start", np.arange(0, tris.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    if normals is not None and len(normals) == len(pos):
        me.normals_split_custom_set_from_vertices([tuple(n) for n in normals])
    me.materials.append(material)
    return me


def physics(asset: str) -> dict:
    return json.loads(
        (S.root / "data" / asset / "boom" / "physics.json").read_text(encoding="utf-8")
    )


def chunk_meshes(asset: str) -> dict:
    """The asset's chunk meshes (shared by every instance of it), built once per Blender session."""
    cached = S.meshes.get(asset)
    if cached and all(m.name in bpy.data.meshes for m in cached.values()):
        return cached
    ph = physics(asset)
    mats = [_material(asset, i, p) for i, p in enumerate(ph["parts"])]
    glb = read_chunks(S.root / "data" / asset / "boom" / "pieces.glb")
    out = {}
    for c in ph["chunks"]:
        g = glb[c["node"]]
        out[c["node"]] = _mesh(
            f"boom:{asset}:{c['node']}",
            g.positions,
            g.triangles,
            mats[c["part"]],
            g.normals,
        )
    S.meshes[asset] = out
    return out


def _room(spec):
    room = spec.get("room") or DEFAULT_ROOM
    (sx, sz), h = room["size_m"], room["height_m"]
    r = root_obj()
    floor = _mesh(
        "boom:floor",
        np.array(
            [
                [-sx / 2, 0, -sz / 2],
                [sx / 2, 0, -sz / 2],
                [sx / 2, 0, sz / 2],
                [-sx / 2, 0, sz / 2],
            ]
        ),
        np.array([[0, 2, 1], [0, 3, 2]]),
        _flat("boom:floor", (0.35, 0.36, 0.38, 1)),
    )
    _new("Floor", floor, r)
    box = np.array(
        [
            [x, y, z]
            for x in (-sx / 2, sx / 2)
            for y in (0, h)
            for z in (-sz / 2, sz / 2)
        ]
    )
    walls = bpy.data.meshes.new("boom:room")
    walls.from_pydata(
        box.tolist(),
        [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 6),
            (5, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ],
        [],
    )
    _new("Room", walls, r).hide_render = True


def _flat(name, rgba):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = rgba
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = rgba
    return m


def _set_pose(o, pose):
    o.location = pose[:3]
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (pose[6], pose[3], pose[4], pose[5])


def _bodies(run: engine.Run, frame: int = 0):
    """A body empty per body of `run`, posed at `frame`, with its piece objects (reused by id, else created)."""
    r, pieces = root_obj(), {p["id"]: p for p in run.result["pieces"]}
    have = {o["boom_piece"]: o for o in _collection().objects if "boom_piece" in o}
    old = [o for o in _collection().objects if "boom_body" in o]
    keep = {pid for b in run.result["bodies"] for pid in b["pieces"]}
    _remove([o for pid, o in have.items() if pid not in keep])
    empties = []
    for b, pose in zip(run.result["bodies"], run.frames[frame]):
        e = _new(f"body:{b['key']}", None, r)
        e["boom_body"] = b["key"]
        e.empty_display_size = 0.02
        _set_pose(e, pose)
        for pid in b["pieces"]:
            o = have.get(pid) or _piece_obj(run, pieces[pid])
            o.parent = e
            o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_basis = Matrix.Identity(4)
        empties.append(e)
    _remove(old)
    return empties


def _piece_obj(run, p):
    obj_spec = next(o for o in S.spec["objects"] if o["id"] == p["object"])
    if p["fragment"] is None:
        me = chunk_meshes(obj_spec["asset"])[p["chunk"]]
    else:
        pos, nrm, tris = run.fragment(p)
        mat = _material(
            obj_spec["asset"], p["part"], physics(obj_spec["asset"])["parts"][p["part"]]
        )
        me = _mesh(f"frag:{p['id']}", pos, tris, mat, nrm)
        me["boom_fragment"] = True
    o = _new(p["id"], me)
    o["boom_piece"], o["boom_object"], o["boom_chunk"] = (
        p["id"],
        p["object"],
        p["chunk"],
    )
    return o


def _camera_and_light(spec):
    r = root_obj()
    lo, hi = _bounds()
    c = (lo + hi) / 2
    size = max(float(np.linalg.norm(hi - lo)), 0.5)
    cam = bpy.data.cameras.new("boom:camera")
    cam.lens = 35
    co = _new("Camera", cam)
    eye = Vector(
        (c[0] + 1.2 * size, -(c[2] + 1.6 * size), c[1] + 0.9 * size)
    )  # Blender frame
    target = Vector((c[0], -c[2], c[1]))
    co.location = eye
    S.view = (target, eye)
    co.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = co
    sun = bpy.data.lights.new("boom:sun", "SUN")
    sun.energy = 3
    _new("Sun", sun).rotation_euler = (math.radians(50), 0, math.radians(30))
    del r, spec


def _bounds():
    bpy.context.view_layer.update()  # world matrices of objects created since the last update
    pts = [
        o.matrix_world @ Vector(b)
        for o in _collection().objects
        if "boom_piece" in o
        for b in o.bound_box
    ]
    if not pts:
        return np.zeros(3), np.ones(3)
    a = np.array([(p.x, p.z, -p.y) for p in pts])  # back to Y-up
    return a.min(0), a.max(0)


# ---------------------------------------------------------------- game flow
def open_scene(spec: dict, level: dict | None = None):
    """Build `spec` (scene.js format, charges ignored), let it settle, and start aiming."""
    clear()
    S.level, S.spec, S.charges = (
        level,
        {k: v for k, v in spec.items() if k != "charges"},
        [],
    )
    sc = bpy.context.scene
    sc.render.fps = FPS
    r = _new(ROOT)
    r.rotation_euler = (math.pi / 2, 0, 0)  # Y-up -> Z-up: (x, y, z) -> (x, -z, y)
    _room(spec)
    S.settled = engine.run(S.root, _engine_scene([]))
    _bodies(S.settled)
    _camera_and_light(spec)
    _clear_animation()
    S.mode = "aim"
    S.report = [f"{level['title']}: {level['text']}"] if level else []


def open_sandbox(asset: str, seed: int = SANDBOX["seed"]):
    open_scene(
        {
            "seed": seed,
            "objects": [
                {"id": "obj1", "asset": asset, "pose": {"pos": [0, 0, 0], "yaw": 0}}
            ],
        }
    )


def open_level(level: dict):
    open_scene(level["scene"], level)


def _engine_scene(charges):
    return {**S.spec, "charges": charges}


def set_seed(seed: int):
    S.spec["seed"] = int(seed) & 0x7FFFFFFF  # the seed field is a Blender int


def reset():
    """Back to the settled scene (keeps the charges and the seed)."""
    if S.settled is None:
        return
    _clear_animation()
    _bodies(S.settled)
    for i, c in enumerate(S.charges):
        _marker(c, i)
    S.mode, S.run = "aim", None


def pieces_by_id():
    return {o["boom_piece"]: o for o in _collection().objects if "boom_piece" in o}


def hit_to_charge(
    obj, world_point, world_normal, ray_dir, inside_point=None, ctype="blast", yld=1.0
):
    """Charge dict (scene.js) for a hit on piece object `obj`. With inside_point: an interior charge whose normal is the
    reversed ray (pickInside in view.js); else a surface charge whose normal faces the viewer (pick)."""
    inv, m3 = obj.matrix_world.inverted(), obj.matrix_world.to_3x3()
    if inside_point is not None:  # a direction: world -> local with the inverse
        point, normal = inv @ Vector(inside_point), m3.inverted() @ -Vector(ray_dir)
    else:
        n = Vector(world_normal)
        if n.dot(Vector(ray_dir)) > 0:  # double-sided shells: the side facing us
            n = -n
        point, normal = (
            inv @ Vector(world_point),
            m3.transposed() @ n,
        )  # a normal: world -> local with M^T
    normal.normalize()
    c = {
        "object": obj["boom_object"],
        "chunk": obj["boom_chunk"],
        "point": list(point),
        "normal": list(normal),
        "type": ctype,
        "yield": round(float(yld), 4),
    }
    if inside_point is not None:
        c["inside"] = True
    return c


def pick(origin, direction, inside=False, ctype="blast", yld=1.0):
    """Cast a world ray: a charge dict for the piece it hits, or ("marker", index) for a marker, or None."""
    sc, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    origin, direction = Vector(origin), Vector(direction).normalized()
    ok, loc, nrm, _, obj, _ = sc.ray_cast(dg, origin, direction)
    while (
        ok
        and obj
        and obj.original.get("boom_marker") is None
        and "boom_piece" not in obj.original
    ):
        ok, loc, nrm, _, obj, _ = sc.ray_cast(
            dg, loc + direction * 1e-4, direction
        )  # floor, room: look through
    if not ok:
        return None
    obj = obj.original
    if obj.get("boom_marker") is not None:
        return ("marker", int(obj["boom_marker"]))
    if not inside:
        return hit_to_charge(obj, loc, nrm, direction, ctype=ctype, yld=yld)
    ok2, loc2, *_ = sc.ray_cast(dg, loc + direction * INSIDE_GAP, direction)
    lo, hi = _bounds()
    depth = (
        (loc2 - loc).length / 2
        if ok2
        else min(0.05, float(np.linalg.norm(hi - lo)) / 4)
    )
    return hit_to_charge(
        obj,
        loc,
        nrm,
        direction,
        inside_point=loc + direction * depth,
        ctype=ctype,
        yld=yld,
    )


def place(c: dict) -> str | None:
    """Add a charge; an error message if the rules forbid it."""
    if S.mode != "aim":
        reset()
    if len(S.charges) >= rules()["max_charges"]:
        return f"At most {rules()['max_charges']} charges here."
    if not (0 < c["yield"] <= rules()["max_yield"] + 1e-9):
        return f"Yield must be in (0, {rules()['max_yield']}] here."
    if c["type"] not in CHARGE_TYPES:
        return f"type must be one of {', '.join(CHARGE_TYPES)}"
    if f"{c['object']}/{c['chunk']}" not in pieces_by_id():
        return f"no chunk {c['object']}/{c['chunk']}"
    S.charges.append(c)
    _marker(c, len(S.charges) - 1)
    return None


def remove_charge(i: int):
    if S.mode != "aim" or not 0 <= i < len(S.charges):
        return False
    S.charges.pop(i)
    _redraw_markers()
    return True


def clear_charges():
    if S.mode != "aim":
        reset()
    S.charges = []
    _redraw_markers()


def _redraw_markers():
    _remove([o for o in _collection().objects if o.get("boom_marker") is not None])
    for i, c in enumerate(S.charges):
        _marker(c, i)


def _marker(c, i):
    shaped = c["type"] == "shaped"
    name = f"boom:marker:{c['type']}{':in' if c.get('inside') else ''}"
    me = bpy.data.meshes.get(name) or _marker_mesh(name, shaped, c.get("inside"))
    host = pieces_by_id()[f"{c['object']}/{c['chunk']}"]
    o = _new(f"charge {i + 1}", me, host)
    o["boom_marker"] = i
    o.matrix_parent_inverse = Matrix.Identity(4)
    o.location = c["point"]
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 1, 0)).rotation_difference(
        -Vector(c["normal"])
    )  # cone tip along the blast
    o.show_in_front = bool(c.get("inside"))
    return o


def _marker_mesh(name, shaped, inside):
    import bmesh

    bm = bmesh.new()
    if shaped:
        bmesh.ops.create_cone(
            bm,
            segments=12,
            radius1=MARKER_RADIUS,
            radius2=0,
            depth=3 * MARKER_RADIUS,
            matrix=Matrix.Rotation(-math.pi / 2, 4, "X"),
        )
    else:
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=MARKER_RADIUS)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(
        _flat(
            "boom:marker:in" if inside else "boom:marker",
            (0.2, 0.6, 1, 1) if inside else (1, 0.35, 0.05, 1),
        )
    )
    return me


# ---------------------------------------------------------------- detonation and replay
def detonate() -> str | None:
    if S.mode != "aim":
        return "Reset first."
    if not S.charges:
        return "Place a charge first."
    S.run = engine.run(S.root, _engine_scene(S.charges))
    _redraw_markers()
    _remove(
        [o for o in _collection().objects if o.get("boom_marker") is not None]
    )  # they went off
    empties = _bodies(S.run)
    end = _keyframe(empties, S.run)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, end
    sc.frame_set(1)
    S.mode = "done"
    _results()
    return None


def _keyframe(empties, run) -> int:
    """Body poses of every step, sampled at the scene's frame rate, as linear keyframes. Returns the last frame."""
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    stride = max(1, round(1 / (run.dt * fps)))
    steps = np.arange(0, len(run.frames), stride)
    if steps[-1] != len(run.frames) - 1:
        steps = np.append(steps, len(run.frames) - 1)
    frames = 1 + steps / stride
    poses = run.frames[steps].astype(np.float64)  # (n, bodies, 7)
    q = poses[:, :, [6, 3, 4, 5]]  # w x y z
    sign = np.ones(q.shape[:2])
    for i in range(
        1, len(q)
    ):  # q and -q are one rotation: keep neighbours in one hemisphere so interpolation is short
        sign[i] = sign[i - 1] * np.where((q[i] * q[i - 1]).sum(-1) < 0, -1, 1)
    q *= sign[:, :, None]
    for bi, e in enumerate(empties):
        e.animation_data_create()
        act = bpy.data.actions.new(f"boom:{e.name}")
        e.animation_data.action = act
        for path, values in (
            ("location", poses[:, bi, :3]),
            ("rotation_quaternion", q[:, bi]),
        ):
            for k in range(values.shape[1]):
                fc = act.fcurve_ensure_for_datablock(e, path, index=k)
                fc.keyframe_points.add(len(frames))
                fc.keyframe_points.foreach_set(
                    "co", np.column_stack([frames, values[:, k]]).ravel()
                )
                fc.keyframe_points.foreach_set("interpolation", [LINEAR] * len(frames))
                fc.update()
    return int(frames[-1])


def _clear_animation():
    for o in _collection().objects:
        if o.animation_data and o.animation_data.action:
            act = o.animation_data.action
            o.animation_data.action = None
            if act.users == 0:
                bpy.data.actions.remove(act)
    sc = bpy.context.scene
    sc.frame_start = sc.frame_end = 1
    sc.frame_set(1)


def again():
    """Replay the last explosion from its start: the recording is the result, so it is identical."""
    if S.mode == "done":
        bpy.context.scene.frame_set(1)


def new_seed():
    """Next seed, simulated again from the settled scene with the same charges."""
    if not S.charges:
        return "Place a charge first."
    set_seed(S.spec["seed"] + 1)
    reset()
    return detonate()


def _results():
    st = stats.stats(S.run.result)
    lines = [
        f"Pieces {st.bodies}  ·  effective {st.effective_pieces:.1f}  ·  score {st.score}",
        f"Spread {st.spread_rms_m:.2f} m  ·  farthest {st.max_distance_m:.2f} m  ·  {st.seconds:.1f} s",
    ]
    if len(st.objects) > 1:
        lines += [
            f"{oid}: {o.bodies} pcs · {o.spread_rms_m:.2f} m"
            for oid, o in st.objects.items()
        ]
    if S.level:
        res = stats.evaluate(S.level, st)
        win = all(r["ok"] for r in res)
        got, top, rows = stats.stars(
            S.level, st, len(S.charges), sum(c["yield"] for c in S.charges)
        )
        lines.insert(
            0,
            f"{'Level cleared' if win else 'Not yet'}  {'★' * got}{'☆' * (top - got)}",
        )
        lines += [f"{'✓' if r['ok'] else '✗'} {r['text']}" for r in res]
        lines += [f"{'★' if r['ok'] else '☆'} {r['text']}" for r in rows]
        if not win:
            S.failed[S.level["id"]] = S.failed.get(S.level["id"], 0) + 1
            hint = stats.show_hint(S.level, S.failed[S.level["id"]])
            if hint:
                lines.append(f"Hint: {hint}")
    S.report = lines
    S.stats = st
