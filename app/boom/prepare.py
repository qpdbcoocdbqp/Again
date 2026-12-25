"""Asset -> game data: data/<asset>/boom/pieces.glb (one node per chunk) + physics.json.

A chunk is one connected component of one part (GeomSubset): the asset's natural debris (screws, panels, brackets).
Everything here is in the glTF frame (Y-up, meters); the browser fractures chunks further at detonation time.

    python -m app.boom.prepare monitor_c01 [--force]
"""
import json
from pathlib import Path
from typing import Any

import click
import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from app.asset import Part, find_screen, load_parts, rigid_body_of, size_of
from app.glb import vertex_normals
from app.recipe import default_material
from src.simready import CACHE_DIR, root_usd

VERSION = 3                      # bump when the output format or content changes; older outputs are rebuilt
# 3: pieces.glb colours are linear (glTF), and glass parts carry the dark screen-glass look the game draws
MERGE_TOL = 1e-5                 # m: vertices closer than this are the same point when finding components
# The look of a glass part in pieces.glb (sRGB colour): the dark glossy screen glass the game draws for parts of kind glass.
GLASS_LOOK: dict[str, Any] = {"base_color": [0.02, 0.024, 0.027], "roughness": 0.04, "metallic": 0.0}


def srgb_to_linear(c: float) -> float:
    """An sRGB channel (0-1) as linear light, as glTF's baseColorFactor holds it."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def exact_colours(glb: bytes, factors: dict[str, list[float]]) -> bytes:
    """A glb with the baseColorFactor of each named material set to `factors` exactly: trimesh stores colours as 8-bit,
    which turns dark linear colours (the glass, 0.0015) to black."""
    length = int.from_bytes(glb[12:16], "little")
    assert glb[:4] == b"glTF" and glb[16:20] == b"JSON", "not a glb with a JSON chunk first"
    doc = json.loads(glb[20:20 + length])
    for m in doc.get("materials", []):
        if m.get("name") in factors:
            m.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = factors[m["name"]]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)  # chunks are 4-byte aligned; JSON pads with spaces
    rest = glb[20 + length:]
    total = 12 + 8 + len(text) + len(rest)
    return (glb[:8] + total.to_bytes(4, "little") + len(text).to_bytes(4, "little") + b"JSON" + text + rest)


# Wall thickness assumed for open (non-watertight) shells, by material kind; mass = area x shell x density.
SHELL_M = {"metal": 0.002, "plastic": 0.003, "rubber": 0.005, "fabric": 0.003, "glass": 0.004}
DEFAULT_SHELL_M = 0.003
DEFAULT_PHYSICS = {"density": 1000.0, "friction": 0.5, "restitution": 0.3}
ROOT_BODY = "<root>"             # parts outside any rigid body share one body


def out_dir(asset: str) -> Path:
    return CACHE_DIR / asset / "boom"


def yup(v: np.ndarray) -> np.ndarray:
    """USD Z-up -> glTF Y-up (same mapping as app/glb.py)."""
    v = np.asarray(v, dtype=np.float64)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def material_kind(material: str | None) -> str:
    """'m_opaque__metal__steel_a01' -> 'metal'."""
    n = (material or "").lower()
    return n.split("__")[1] if n.count("__") >= 2 else "other"


# ---------------------------------------------------------------- USD physics
def physics_materials(stage: Usd.Stage) -> dict[str, dict]:
    """Physics material per *render* material name: SimReady names them physics_mat_<render material>."""
    out = {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.MaterialAPI):
            continue
        api = UsdPhysics.MaterialAPI(prim)
        name = prim.GetName().removeprefix("physics_mat_")
        out[name] = {
            "density": float(api.GetDensityAttr().Get() or DEFAULT_PHYSICS["density"]),
            "friction": float(api.GetDynamicFrictionAttr().Get() or DEFAULT_PHYSICS["friction"]),
            "restitution": float(api.GetRestitutionAttr().Get() or 0.0),
        }
    return out


def body_material(stage: Usd.Stage, body: str | None) -> str | None:
    """Render-material name of the physics material bound to a rigid body (fallback when a subset has no match)."""
    if not body:
        return None
    rel = stage.GetPrimAtPath(body).GetRelationship("material:binding:physics")
    targets = rel.GetTargets() if rel else []
    return targets[0].name.removeprefix("physics_mat_") if targets else None


def _world(stage: Usd.Stage, path) -> Gf.Matrix4d:
    return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def _finite(x) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def load_joints(stage: Usd.Stage, body_index: dict[str, int]) -> list[dict]:
    """Revolute / prismatic / fixed joints with world anchor and axis (Y-up, meters). body -1 = the world.
    Angular limits are converted to radians; infinite limits become None."""
    meters = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    joints = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        kind = ("revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else
                "prismatic" if prim.IsA(UsdPhysics.PrismaticJoint) else
                "fixed" if prim.IsA(UsdPhysics.FixedJoint) else None)
        if kind is None:
            continue  # spherical/distance/D6 joints do not occur in the assets used so far
        t0, t1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        bodies = []
        for t in (t0, t1):
            b = rigid_body_of(stage.GetPrimAtPath(t[0])) if t else None
            bodies.append(body_index.get(b, -1) if b else -1)
        if bodies[0] == bodies[1]:
            continue
        ref = t0[0] if t0 else t1[0]
        local_pos = j.GetLocalPos0Attr().Get() if t0 else j.GetLocalPos1Attr().Get()
        local_rot = j.GetLocalRot0Attr().Get() if t0 else j.GetLocalRot1Attr().Get()
        m = _world(stage, ref)
        anchor = np.array(m.Transform(Gf.Vec3d(local_pos or Gf.Vec3f(0)))) * meters
        joint = {"name": prim.GetName(), "type": kind, "body0": bodies[0], "body1": bodies[1],
                 "anchor": yup(anchor).round(6).tolist(), "axis": None, "limits": None, "drive": None}
        if kind != "fixed":
            api = UsdPhysics.RevoluteJoint(prim) if kind == "revolute" else UsdPhysics.PrismaticJoint(prim)
            local_axis = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[api.GetAxisAttr().Get()]
            if local_rot is not None:
                local_axis = Gf.Rotation(Gf.Quatd(local_rot)).TransformDir(local_axis)
            axis = np.array(m.TransformDir(local_axis))
            joint["axis"] = yup(axis / np.linalg.norm(axis)).round(6).tolist()
            lo, hi = _finite(api.GetLowerLimitAttr().Get()), _finite(api.GetUpperLimitAttr().Get())
            if lo is not None and hi is not None:
                scale = np.pi / 180 if kind == "revolute" else meters
                joint["limits"] = [lo * scale, hi * scale]
            drive = UsdPhysics.DriveAPI.Get(prim, "angular" if kind == "revolute" else "linear")
            if drive and (drive.GetStiffnessAttr().Get() or drive.GetDampingAttr().Get()):
                per_rad = 180 / np.pi if kind == "revolute" else 1.0  # USD angular drives are per degree
                joint["drive"] = {"stiffness": float(drive.GetStiffnessAttr().Get() or 0) * per_rad,
                                  "damping": float(drive.GetDampingAttr().Get() or 0) * per_rad,
                                  "target": float(drive.GetTargetPositionAttr().Get() or 0)}
        joints.append(joint)
    return joints


# ---------------------------------------------------------------- geometry
def components(p: Part) -> list[np.ndarray]:
    """Triangle indices of each connected component of a part (vertices within MERGE_TOL count as shared)."""
    q = np.round(p.vertices / MERGE_TOL).astype(np.int64)
    _, vid = np.unique(q, axis=0, return_inverse=True)
    f = vid.ravel()[p.triangles]
    nf, nv = len(f), int(vid.max()) + 1
    # bipartite graph face <-> vertex: two faces are connected when they share a vertex
    rows = np.repeat(np.arange(nf), 3)
    graph = coo_matrix((np.ones(3 * nf, dtype=np.int8), (rows, nf + f.ravel())), shape=(nf + nv, nf + nv))
    _, labels = connected_components(graph, directed=False)
    face_labels = labels[:nf]
    order = np.argsort(face_labels, kind="stable")
    cuts = np.flatnonzero(np.diff(face_labels[order])) + 1
    return np.split(order, cuts)


def measure(v: np.ndarray, f: np.ndarray) -> tuple[float, bool, float | None]:
    """(area m^2, closed, volume m^3 or None) of a triangle set."""
    tri = v[f]
    area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
    m = trimesh.Trimesh(v, f, process=True)
    if m.is_watertight:
        vol = abs(float(m.volume))
        if vol > 0:
            return area, True, vol
    return area, False, None


# ---------------------------------------------------------------- build
def build(asset: str) -> dict:
    """Compute chunks, physics and joints; write pieces.glb and physics.json. Returns the physics dict."""
    parts = load_parts(asset)
    screen = find_screen(parts)
    stage = Usd.Stage.Open(str(root_usd(CACHE_DIR / asset)))
    phys = physics_materials(stage)

    bodies: list[str] = []
    for p in parts:
        if (p.body or ROOT_BODY) not in bodies:
            bodies.append(p.body or ROOT_BODY)
    body_index = {b: i for i, b in enumerate(bodies)}

    part_info: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    factors: dict[str, list[float]] = {}
    scene = trimesh.Scene()
    for pi, p in enumerate(parts):
        kind = "glass" if pi == screen else material_kind(p.material)
        pm = phys.get(p.material or "") or phys.get(body_material(stage, p.body) or "") or DEFAULT_PHYSICS
        look = default_material(p.material)
        part_info.append({
            "name": p.name, "material": p.material, "kind": kind, "screen": pi == screen,
            "density": pm["density"], "friction": round(pm["friction"], 4), "restitution": round(pm["restitution"], 4),
            "shell_m": SHELL_M.get(kind, DEFAULT_SHELL_M),
            "color": look["base_color"], "roughness": look["roughness"], "metallic": look["metallic"],
        })
        drawn = GLASS_LOOK if kind == "glass" else look
        factors[f"p{pi}"] = [*(round(srgb_to_linear(c), 7) for c in drawn["base_color"]), 1.0]
        material = trimesh.visual.material.PBRMaterial(
            name=f"p{pi}", baseColorFactor=factors[f"p{pi}"], metallicFactor=drawn["metallic"],
            roughnessFactor=drawn["roughness"], doubleSided=True)
        v_all = yup(p.vertices)
        n_all = vertex_normals(v_all, p.triangles)
        for faces in components(p):
            tri = p.triangles[faces]
            used, inv = np.unique(tri, return_inverse=True)
            v, f = v_all[used], inv.reshape(-1, 3)
            area, closed, volume = measure(v, f)
            # closed shells have a volume (measure); open ones weigh their area times the assumed wall thickness
            mass = volume * pm["density"] if volume is not None else area * part_info[-1]["shell_m"] * pm["density"]
            ci = len(chunks)
            chunks.append({
                "node": f"c{ci}", "part": pi, "body": body_index[p.body or ROOT_BODY], "tris": len(f),
                "area": round(area, 8), "closed": closed, "volume": round(volume, 10) if volume else None,
                "mass": round(mass, 6), "centroid": v.mean(0).round(6).tolist(),
            })
            mesh = trimesh.Trimesh(v, f, vertex_normals=n_all[used], process=False,
                                   visual=trimesh.visual.TextureVisuals(material=material))
            scene.add_geometry(mesh, node_name=f"c{ci}", geom_name=f"c{ci}")

    lo = np.min([yup(p.vertices).min(0) for p in parts], axis=0)
    hi = np.max([yup(p.vertices).max(0) for p in parts], axis=0)
    data = {
        "version": VERSION, "asset": asset, "up": "Y",
        "size_m": np.abs(yup(size_of(parts))).round(4).tolist(),
        "bbox": [lo.round(6).tolist(), hi.round(6).tolist()],
        "mass_kg": round(sum(c["mass"] for c in chunks), 3),
        "parts": part_info,
        "bodies": [{"path": b, "chunks": [c["node"] for c in chunks if c["body"] == i]} for i, b in enumerate(bodies)],
        "chunks": chunks,
        "joints": load_joints(stage, body_index),
        "license": "CC-BY-4.0, nvidia/simready-assets",
    }

    out = out_dir(asset)
    out.mkdir(parents=True, exist_ok=True)
    glb = out / "pieces.glb"
    tmp = glb.with_suffix(".tmp")
    tmp.write_bytes(exact_colours(scene.export(file_type="glb", include_normals=True), factors))
    tmp.replace(glb)
    js = out / "physics.json"
    tmp = js.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    tmp.replace(js)  # written last: its presence with the current VERSION marks a complete build
    return data


def prepare(asset: str, force: bool = False) -> dict:
    """physics.json of an asset, building it (and pieces.glb) when missing, outdated or forced."""
    js, glb = out_dir(asset) / "physics.json", out_dir(asset) / "pieces.glb"
    if not force and js.exists() and glb.exists():
        data = json.loads(js.read_text(encoding="utf-8"))
        if data.get("version") == VERSION:
            return data
    return build(asset)


@click.command()
@click.argument("assets", nargs=-1, required=True)
@click.option("--force", is_flag=True, help="rebuild even if an up-to-date build exists")
def main(assets: tuple[str, ...], force: bool):
    """Build the explosion-game data of downloaded ASSETS and print a summary."""
    for a in assets:
        d = prepare(a, force)
        closed = sum(c["closed"] for c in d["chunks"])
        tiny = sum(c["tris"] < 4 for c in d["chunks"])
        click.echo(f"{a}: {len(d['chunks'])} chunks ({closed} closed, {tiny} with <4 triangles), "
                   f"{len(d['bodies'])} bodies, {len(d['joints'])} joints, {sum(c['tris'] for c in d['chunks'])} "
                   f"triangles, {d['mass_kg']} kg, size {d['size_m']} m")


if __name__ == "__main__":
    main()
