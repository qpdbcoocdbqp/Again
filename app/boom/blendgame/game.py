"""Game flow in Blender (bpy): the sandbox scene, charges, the Move tool, detonation and replay. No UI here (see
ui.py), so a headless bpy session runs exactly what the buttons do.

Frames: everything of the game lives under the empty "Boom", which turns the engine's Y-up frame into Blender's Z-up;
below it a body empty per rigid body (its pose from the engine) and, below that, one object per piece whose mesh is in
the asset's own frame (identity local transform). So a piece object's local frame is the asset frame, the frame charge
points and normals are given in (scene.js), and a body empty's local transform is the engine's pose as it is.

The engine (engine.Session, `boom-sim serve`) holds the settled scene. Every Move tool change (drag, Turn, Flip, Reset
pose, Floor / Ceiling / Wall, Add, Remove, Undo) goes to it and comes back as a new settled STATE that is rebuilt
here; a drag is previewed by moving the body empties as the engine plans it (the preview is the result). After
detonation every body empty carries the recorded poses as keyframes (DT = 1/120 s steps, sampled at the scene's frame
rate): Again plays the same timeline, New seed simulates again from the settled scene.
"""

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import engine, stats
from .glb import read_chunks

COLLECTION = "Boom"
ROOT = "Boom"
FPS = 60
RULES = {"max_charges": 8, "max_yield": 2.0}  # the sandbox's (game.js SANDBOX)
DEFAULT_SEED = 42
DEFAULT_ROOM = {"size_m": [12, 12], "height_m": 4}
CHARGE_TYPES = ("blast", "shaped")
MAX_OBJECTS = 8  # boom-core moves.rs
MARKER_RADIUS = 0.012  # m
INSIDE_GAP = (
    0.002  # m: the exit hit must be this far past the entry (pickInside in view.js)
)
DRAG_PX = 5  # below this a press-and-release is a click (selects), not a drag
HISTORY = 30  # Move tool undo steps
LINEAR = 1  # index of 'LINEAR' in Keyframe.interpolation


@dataclass
class State:
    root: Path = field(default_factory=engine.project_root)
    session: engine.Session | None = None
    spec: dict | None = (
        None  # scene without charges: seed, objects (rest poses), room, skip_covered
    )
    state: dict | None = None  # the engine's settled STATE
    charges: list = field(default_factory=list)
    run: engine.Run | None = None  # last explosion
    mode: str = "empty"  # empty -> aim -> done
    tool: str = "charge"  # charge | move
    selected: str | None = None  # object id (Move tool)
    initial: dict = field(
        default_factory=dict
    )  # object id -> pose it entered the scene with (Reset pose)
    history: list = field(
        default_factory=list
    )  # (objects, charges) before each Move tool change
    drag: dict | None = None
    report: list = field(default_factory=list)  # lines of the result card
    meshes: dict = field(default_factory=dict)  # asset -> {node: bpy mesh}
    view: tuple | None = None  # (target, eye) of the game camera, Blender frame


S = State()


def rules() -> dict:
    return RULES


def session() -> engine.Session:
    if S.session is None or S.session.root != S.root:
        S.session = engine.Session(S.root)
    return S.session


# ---------------------------------------------------------------- frames
def to_yup(v) -> list:
    """Blender world (Z-up) -> engine world (Y-up), for points and directions."""
    return [v[0], v[2], -v[1]]


def from_yup(v) -> Vector:
    return Vector((v[0], -v[2], v[1]))


# ---------------------------------------------------------------- scene objects
def _collection():
    col = bpy.data.collections.get(COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COLLECTION)
        bpy.context.scene.collection.children.link(col)
    return col


def _objects(key):
    return [o for o in _collection().objects if key in o]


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
    S.run, S.state, S.mode, S.report, S.drag = None, None, "empty", [], None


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


def _flat(name, rgba):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = rgba
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = rgba
    return m


def _room(spec):
    room = spec.get("room") or DEFAULT_ROOM
    (sx, sz), h = room["size_m"], room["height_m"]
    r = root_obj()
    corners = np.array(
        [
            [-sx / 2, 0, -sz / 2],
            [sx / 2, 0, -sz / 2],
            [sx / 2, 0, sz / 2],
            [-sx / 2, 0, sz / 2],
        ]
    )
    floor = _mesh(
        "boom:floor",
        corners,
        np.array([[0, 2, 1], [0, 3, 2]]),
        _flat("boom:floor", (0.35, 0.36, 0.38, 1)),
    )
    _new("Floor", floor, r)
    box = [
        [x, y, z] for x in (-sx / 2, sx / 2) for y in (0, h) for z in (-sz / 2, sz / 2)
    ]
    edges = [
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
    ]
    walls = bpy.data.meshes.new("boom:room")
    walls.from_pydata(box, edges, [])
    _new("Room", walls, r).hide_render = True


def _set_pose(o, pose):
    o.location = pose[:3]
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (pose[6], pose[3], pose[4], pose[5])


def _bodies(bodies, poses, pieces, run=None):
    """A body empty per body, posed as `poses`, with its piece objects (reused by id, else created; fragments come from
    `run`). Pieces that no longer exist are removed."""
    r, by_id = root_obj(), {p["id"]: p for p in pieces}
    have = {o["boom_piece"]: o for o in _objects("boom_piece")}
    old = _objects("boom_body")
    keep = {pid for b in bodies for pid in b["pieces"]}
    _remove(
        [
            o
            for o in _objects("boom_marker")
            if o.parent and o.parent.get("boom_piece") not in keep
        ]
    )
    _remove([o for pid, o in have.items() if pid not in keep])
    empties = []
    for b, pose in zip(bodies, poses):
        e = _new(f"body:{b['key']}", None, r)
        e["boom_body"], e["boom_object"] = b["key"], b["object"]
        e.empty_display_size = 0.02
        _set_pose(e, pose)
        for pid in b["pieces"]:
            o = have.get(pid) or _piece_obj(run, by_id[pid])
            o.parent = e
            o.matrix_parent_inverse = Matrix.Identity(4)
            o.matrix_basis = Matrix.Identity(4)
        empties.append(e)
    _remove(old)
    return empties


def _asset_of(object_id: str) -> str:
    return next(o["asset"] for o in S.spec["objects"] if o["id"] == object_id)


def _piece_obj(run, p):
    asset = _asset_of(p["object"])
    if p["fragment"] is None:
        me = chunk_meshes(asset)[p["chunk"]]
    else:
        pos, nrm, tris = run.fragment(p)
        mat = _material(asset, p["part"], physics(asset)["parts"][p["part"]])
        me = _mesh(f"frag:{p['id']}", pos, tris, mat, nrm)
        me["boom_fragment"] = True
    o = _new(p["id"], me)
    o["boom_piece"], o["boom_object"], o["boom_chunk"] = (
        p["id"],
        p["object"],
        p["chunk"],
    )
    return o


def _camera_and_light():
    lo, hi = _bounds()
    c = (lo + hi) / 2
    size = max(float(np.linalg.norm(hi - lo)), 0.5)
    cam = bpy.data.cameras.new("boom:camera")
    cam.lens = 35
    co = _new("Camera", cam)
    eye = Vector(
        (c[0] + 1.2 * size, -(c[2] + 1.6 * size), c[1] + 0.9 * size)
    )  # Blender frame
    target = from_yup(c)
    co.location = eye
    co.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
    S.view = (target, eye)
    bpy.context.scene.camera = co
    sun = bpy.data.lights.new("boom:sun", "SUN")
    sun.energy = 3
    _new("Sun", sun).rotation_euler = (math.radians(50), 0, math.radians(30))


def _bounds():
    bpy.context.view_layer.update()  # world matrices of objects created since the last update
    pts = [
        o.matrix_world @ Vector(b) for o in _objects("boom_piece") for b in o.bound_box
    ]
    if not pts:
        return np.zeros(3), np.ones(3)
    a = np.array([to_yup(p) for p in pts])
    return a.min(0), a.max(0)


def pieces_by_id():
    return {o["boom_piece"]: o for o in _objects("boom_piece")}


def _highlight():
    """Select the Move tool's object in Blender (its outline shows), nothing else."""
    for o in _collection().objects:
        try:
            o.select_set(
                S.tool == "move"
                and o.get("boom_object") == S.selected
                and "boom_piece" in o
            )
        except RuntimeError:
            pass  # not in the active view layer


# ---------------------------------------------------------------- the settled scene
def _apply_state(state: dict):
    """Show the engine's settled STATE: bodies at rest, the charges that still have their object, no animation."""
    _clear_animation()
    S.state, S.run = state, None
    S.spec["objects"] = state["objects"]
    ids = {o["id"] for o in state["objects"]}
    S.charges = [c for c in S.charges if c["object"] in ids]
    for o in state["objects"]:
        S.initial.setdefault(o["id"], copy.deepcopy(o["pose"]))
    for k in [k for k in S.initial if k not in ids]:
        del S.initial[k]
    if S.selected not in ids:
        S.selected = state["objects"][0]["id"] if len(ids) == 1 else None
    _bodies(state["bodies"], state["poses"], state["pieces"])
    _redraw_markers()
    S.mode = "aim"
    _highlight()
    bpy.context.view_layer.update()  # world matrices of the rebuilt bodies, for picking and drags


def open_scene(spec: dict):
    """Build `spec` (scene.js format, charges ignored), let it settle, and start aiming."""
    clear()
    S.spec = {k: copy.deepcopy(v) for k, v in spec.items() if k != "charges"}
    S.charges, S.initial, S.history, S.selected = [], {}, [], None
    bpy.context.scene.render.fps = FPS
    r = _new(ROOT)
    r.rotation_euler = (math.pi / 2, 0, 0)  # Y-up -> Z-up: (x, y, z) -> (x, -z, y)
    _room(S.spec)
    _apply_state(session().open(S.spec))
    _camera_and_light()
    bpy.context.view_layer.update()
    S.report = []


def open_sandbox(asset: str, seed: int = DEFAULT_SEED, skip_covered: bool = False):
    obj = {"id": "obj1", "asset": asset, "pose": {"pos": [0, 0, 0], "yaw": 0}}
    open_scene({"seed": seed, "skip_covered": skip_covered, "objects": [obj]})


def set_seed(seed: int):
    S.spec["seed"] = int(seed) & 0x7FFFFFFF  # the seed field is a Blender int


def reset():
    """Back to the settled scene (keeps the charges and the seed)."""
    if S.state is not None:
        _apply_state(S.state)


# ---------------------------------------------------------------- Move tool
def set_tool(tool: str):
    if S.drag:
        drag_finish(False)
    S.tool = tool
    _highlight()


def _remember():
    """An undo step: objects, charges and the poses they entered the scene with (Reset pose after undoing a remove)."""
    S.history.append(
        (
            copy.deepcopy(S.spec["objects"]),
            copy.deepcopy(S.charges),
            copy.deepcopy(S.initial),
        )
    )
    del S.history[:-HISTORY]


def _change(op: str, **kw) -> str | None:
    """A Move tool change through the engine; an error message if it is refused (nothing changes then)."""
    if S.mode == "empty":
        return "Open a scene first."
    if S.mode != "aim":
        reset()
    _remember()
    try:
        reply = session().op(op, **kw)
    except engine.EngineError as e:
        S.history.pop()
        return str(e)
    if "selected" in reply:
        S.selected = reply["selected"]
    _apply_state(reply["state"])
    return None


def _need(object_id):
    """The object a Move tool action works on (given, else the selected one, else the only one) or an error."""
    one = S.spec["objects"][0]["id"] if S.spec and len(S.spec["objects"]) == 1 else None
    oid = object_id or S.selected or one
    return oid, (None if oid else "Click an object with the Move tool first.")


def turn(object_id=None):
    oid, err = _need(object_id)
    return err or _change("turn", object=oid)


def flip(camera_right, object_id=None):
    """Tip the object 90 degrees over its side as seen from the camera (on a wall: turn its back to the room)."""
    oid, err = _need(object_id)
    return err or _change("flip", object=oid, camera_right=to_yup(camera_right))


def reset_pose(object_id=None):
    oid, err = _need(object_id)
    return err or _change("reset", object=oid, pose=S.initial[oid])


def mount(to: str, object_id=None):
    """Hang the object from the "ceiling" or on the nearest "wall", or put it back on the "floor"."""
    oid, err = _need(object_id)
    return err or _change("mount", object=oid, to=to)


def add_object(asset: str):
    if S.spec and len(S.spec["objects"]) >= MAX_OBJECTS:
        return f"At most {MAX_OBJECTS} objects in a scene."
    return _change("add", asset=asset)


def remove_object(object_id=None):
    oid, err = _need(object_id)
    if err:
        return err
    if len(S.spec["objects"]) < 2:
        return "The last object cannot be removed."
    return _change("remove", object=oid)


def undo_move() -> str | None:
    """The objects and charges as they were before the last Move tool change."""
    if not S.history:
        return "Nothing to undo."
    if S.mode != "aim":
        reset()
    step = S.history.pop()
    objects, charges, initial = step
    try:
        state = session().open({**S.spec, "objects": objects}, settle=False)
    except engine.EngineError as e:
        S.history.append(step)
        return str(e)
    S.charges, S.initial = charges, copy.deepcopy(initial)
    _apply_state(state)
    return None


def pick_object(origin, direction):
    """(object id, hit point in Blender world) of the first piece the ray hits, or None."""
    sc, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    origin, direction = Vector(origin), Vector(direction).normalized()
    ok, loc, _, _, obj, _ = sc.ray_cast(dg, origin, direction)
    while ok and obj and "boom_piece" not in obj.original:
        ok, loc, _, _, obj, _ = sc.ray_cast(dg, loc + direction * 1e-4, direction)
    return (obj.original["boom_object"], loc) if ok else None


def drag_begin(origin, direction, mouse_xy) -> bool:
    """Press with the Move tool: grab (and select) the object under the ray. False if there is none (deselects)."""
    if S.mode != "aim":
        reset()
    hit = pick_object(origin, direction)
    if hit is None:
        S.selected = None
        _highlight()
        return False
    oid, loc = hit
    S.selected = oid
    session().drag_start(oid, to_yup(origin), to_yup(direction), to_yup(loc))
    saved = {
        e.name: (e.location.copy(), e.rotation_quaternion.copy())
        for e in _objects("boom_body")
    }
    S.drag = {
        "object": oid,
        "from": tuple(mouse_xy),
        "moved": False,
        "saved": saved,
        "previews": [],
    }
    _highlight()
    return True


def drag_update(origin, direction, mouse_xy, shift: bool, camera_right) -> None:
    """Pointer moved while grabbing: once past DRAG_PX, show where the engine would put things."""
    d = S.drag
    if d is None:
        return
    dx, dy = mouse_xy[0] - d["from"][0], mouse_xy[1] - d["from"][1]
    if not d["moved"] and math.hypot(dx, dy) <= DRAG_PX:
        return
    d["moved"] = True
    # the engine counts pixels with y down (bevy), Blender's mouse y goes up
    try:
        d["previews"] = session().drag_move(
            to_yup(origin), to_yup(direction), (dx, -dy), shift, to_yup(camera_right)
        )
    except engine.EngineError:
        drag_abort()
        raise
    _restore(d)
    for p in d["previews"]:
        dt = Quaternion((p["dt"][3], *p["dt"][:3]))
        old, new = Vector(p["old_centre"]), Vector(p["new_centre"])
        for e in _objects("boom_body"):
            if e["boom_object"] == p["object"]:
                e.location = new + dt @ (e.location - old)
                e.rotation_quaternion = dt @ e.rotation_quaternion


def drag_abort():
    """End a drag after an engine error: the bodies back where they were, the engine's drag dropped if it has one."""
    d, S.drag = S.drag, None
    if d is None:
        return
    _restore(d)
    _highlight()
    try:
        session().drag_end(False)
    except engine.EngineError:
        pass  # the engine is gone or has no drag: nothing of it is left to cancel


def _restore(d):
    for e in _objects("boom_body"):
        if e.name in d["saved"]:
            e.location, e.rotation_quaternion = d["saved"][e.name]


def drag_finish(commit: bool) -> str | None:
    """Release (commit: the previewed poses become the scene and it settles) or cancel (Esc / right click)."""
    d, S.drag = S.drag, None
    if d is None:
        return None
    _restore(d)
    _highlight()
    if not (commit and d["moved"] and d["previews"]):
        session().drag_end(False)
        return None
    _remember()
    try:
        reply = session().drag_end(True)
    except engine.EngineError as e:
        S.history.pop()
        try:
            session().drag_end(
                False
            )  # a refused commit keeps the engine's drag: drop it, as ours is gone
        except engine.EngineError:
            pass  # the engine is gone: no drag left in it
        return str(e)
    if "state" not in reply:  # the engine had no plan after all
        S.history.pop()
        return None
    S.selected = reply.get("selected") or d["object"]
    _apply_state(reply["state"])
    return None


# ---------------------------------------------------------------- charges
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
    if S.mode == "empty":
        return "Open a scene first."
    if S.mode != "aim":
        reset()
    if len(S.charges) >= RULES["max_charges"]:
        return f"At most {RULES['max_charges']} charges here."
    if not (0 < c["yield"] <= RULES["max_yield"] + 1e-9):
        return f"Yield must be in (0, {RULES['max_yield']}] here."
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
    _remove(_objects("boom_marker"))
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
    colour = (0.2, 0.6, 1, 1) if inside else (1, 0.35, 0.05, 1)
    me.materials.append(_flat("boom:marker:in" if inside else "boom:marker", colour))
    return me


# ---------------------------------------------------------------- detonation and replay
def detonate() -> str | None:
    if S.mode != "aim":
        return "Reset first."
    if not S.charges:
        return "Place a charge first."
    if S.drag:
        drag_finish(False)
    S.run = session().detonate(S.spec["seed"], S.charges)
    _remove(_objects("boom_marker"))  # they went off
    empties = _bodies(
        S.run.result["bodies"], S.run.frames[0], S.run.result["pieces"], S.run
    )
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
    S.report = lines
