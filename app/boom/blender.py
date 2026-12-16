"""Open an asset's game pieces in Blender (bpy): data/<asset>/boom/pieces.glb -> a checked scene and a .blend file.

    python -m app.boom.blender monitor_c01                 # import, check against physics.json, save boom/pieces.blend
    python -m app.boom.blender monitor_c01 --export out.glb  # also re-export through Blender (names / bounds are verified)
    python -m app.boom.blender --all                       # every prepared asset

The game reads pieces.glb itself; Blender is for looking at the chunks (one object per chunk, named like physics.json's
`node`), checking them and making edits that are exported back. `bpy` is not a project dependency, and it cannot be imported together with `pxr` (usd-core): keep this module free of
app.boom.prepare / app.asset imports. Install it with:
    uv pip install --python C:\\Users\\qpdbc\\.venv\\Scripts\\python.exe bpy
"""
import json
from pathlib import Path

import click
import numpy as np

DATA = Path("data")  # as src.simready.CACHE_DIR (not imported: bpy and usd-core (pxr) cannot share one process)

BOUNDS_TOL = 1e-4  # m: bounds of the original and the Blender round trip must agree
TRIS_TOL = 1e-4    # relative: the glTF importer drops a few degenerate triangles of the biggest chunks


def out_dir(asset: str) -> Path:
    return DATA / asset / "boom"


def _bpy():
    try:
        import bpy
    except ImportError as e:
        raise click.ClickException("bpy is not installed (uv pip install --python <venv python> bpy)") from e
    return bpy


def import_pieces(glb: Path):
    """Empty scene, then the glb: the chunk objects by name (glTF Y-up is converted to Blender Z-up by the importer)."""
    bpy = _bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    return {o.name: o for o in bpy.context.scene.objects if o.type == "MESH"}


def world_bounds_yup(objs) -> np.ndarray:
    """World bounding box of `objs`, in the game's frame (Blender Z-up -> glTF Y-up: (x, y, z) -> (x, z, -y))."""
    pts = np.array([(o.matrix_world @ v.co)[:] for o in objs for v in o.data.vertices])
    pts = np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=1)
    return np.array([pts.min(axis=0), pts.max(axis=0)])


def check(asset: str, objs: dict) -> list[str]:
    """Problems found comparing the Blender scene with physics.json (empty list: fine)."""
    phys = json.loads((out_dir(asset) / "physics.json").read_text())
    want = {c["node"]: c for c in phys["chunks"]}
    problems = [f"chunk {n} is missing in Blender" for n in want if n not in objs]
    problems += [f"object {n} is not a chunk of physics.json" for n in objs if n not in want]
    for n, o in objs.items():
        if n in want:
            tris = sum(len(p.vertices) - 2 for p in o.data.polygons)
            if abs(tris - want[n]["tris"]) > TRIS_TOL * want[n]["tris"]:
                problems.append(f"chunk {n}: {tris} triangles in Blender, {want[n]['tris']} in physics.json")
    if objs:
        got, bbox = world_bounds_yup(objs.values()), np.array(phys["bbox"])
        if np.abs(got - bbox).max() > BOUNDS_TOL:
            problems.append(f"bounds differ from physics.json: {got.round(4).tolist()} vs {bbox.tolist()}")
    return problems


def summary(objs: dict) -> str:
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs.values())
    return f"{len(objs)} chunks, {tris} triangles, {len({m.name for o in objs.values() for m in o.data.materials})} materials"


def export_glb(path: Path) -> None:
    _bpy().ops.export_scene.gltf(filepath=str(path), export_format="GLB", export_yup=True, export_apply=True)


def process(asset: str, export: Path | None) -> bool:
    bpy = _bpy()
    glb = out_dir(asset) / "pieces.glb"
    if not glb.exists():
        raise click.ClickException(f"{glb} does not exist: python -m app.boom.prepare {asset}")
    objs = import_pieces(glb)
    problems = check(asset, objs)
    blend = out_dir(asset) / "pieces.blend"
    bpy.context.preferences.filepaths.save_version = 0  # no pieces.blend1 backup
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    print(f"{asset}: {summary(objs)} -> {blend}")
    if export:
        export_glb(export)
        again = import_pieces(export)
        problems += [f"round trip: {p}" for p in check(asset, again)]
        print(f"{asset}: re-exported {export}")
    for p in problems:
        print(f"  PROBLEM {p}")
    return not problems


@click.command()
@click.argument("asset", required=False)
@click.option("--all", "every", is_flag=True, help="every asset that has boom/pieces.glb")
@click.option("--export", "export", type=click.Path(path_type=Path), help="re-export through Blender to this .glb and verify it")
def main(asset: str | None, every: bool, export: Path | None) -> None:
    names = sorted(p.parent.parent.name for p in DATA.glob("*/boom/pieces.glb")) if every else [asset]
    if not names or names == [None]:
        raise click.UsageError("give an asset name or --all")
    ok = [process(n, export if len(names) == 1 else None) for n in names]
    raise SystemExit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
