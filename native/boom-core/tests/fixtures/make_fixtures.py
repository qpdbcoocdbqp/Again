"""Build the Blender test scene for boom-core's glb import (tests/import.rs) with the `bpy` module.

    python native/boom-core/tests/fixtures/make_fixtures.py [OUT_DIR]

Writes OUT_DIR/scene.glb (exported with export_extras, so object custom properties become node extras) and
OUT_DIR/scene.expect.json (world bounding boxes in the glTF Y-up frame, worked out in Blender, for the tests).
OUT_DIR defaults to this file's folder. The scene:

    Box      textured cube (a generated 16x16 checker image), material m_opaque__plastic__red
    Lamp     one object, two closed boxes with two materials: m_opaque__metal__steel and Shade (alpha blended)
    Cart     plastic box, moved and turned; child Wheel (rubber), with its own non-identity transform
    Crate    cube, material Material, custom properties boom_kind="wood", boom_density=600, boom_body="crate"
    Lid      thin box, material Material, boom_body="crate" (shares Crate's body)
    Sheet    open plane, material Cloth
"""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def material(name, color, metallic=0.0, roughness=0.5, alpha=1.0, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        m.surface_render_method = "BLENDED"
    if image is not None:
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        m.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def checker(n=16):
    img = bpy.data.images.new("checker", n, n, alpha=False)
    px = []
    for y in range(n):
        for x in range(n):
            on = (x // 4 + y // 4) % 2
            px += [0.9, 0.1, 0.1, 1.0] if on else [1.0, 1.0, 1.0, 1.0]
    img.pixels = px
    img.pack()
    return img


def box(name, size, location=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location, rotation=rotation)
    o = bpy.context.active_object
    o.name = o.data.name = name
    o.data.transform(Matrix.Diagonal((*size, 1.0)))
    o.scale = scale
    return o


def world_bbox_yup(o):
    """World bounding box of a mesh object in glTF Y-up: Blender (x, y, z) -> (x, z, -y)."""
    pts = [o.matrix_world @ v.co for v in o.data.vertices]
    pts = [(p.x, p.z, -p.y) for p in pts]
    return [
        [min(p[k] for p in pts) for k in range(3)],
        [max(p[k] for p in pts) for k in range(3)],
    ]


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)

    cube = box("Box", (0.2, 0.2, 0.2), location=(0, 0, 0.1))
    cube.data.materials.append(
        material("m_opaque__plastic__red", (0.8, 0.2, 0.2), image=checker())
    )

    # two closed boxes in one object, one material each
    lamp = box("Lamp", (0.1, 0.1, 0.05), location=(0.5, 0, 0.025))
    shade = box("LampShade", (0.08, 0.08, 0.1), location=(0.5, 0, 0.15))
    lamp.data.materials.append(
        material(
            "m_opaque__metal__steel", (0.7, 0.7, 0.72), metallic=1.0, roughness=0.3
        )
    )
    shade.data.materials.append(
        material("Shade", (0.9, 0.9, 1.0), roughness=0.05, alpha=0.3)
    )
    bpy.ops.object.select_all(action="DESELECT")
    shade.select_set(True)
    lamp.select_set(True)
    bpy.context.view_layer.objects.active = lamp
    bpy.ops.object.join()
    lamp.name = lamp.data.name = "Lamp"

    # a parent with a transform and a child with its own (non-identity, non-uniform) transform
    cart = box(
        "Cart",
        (0.3, 0.15, 0.08),
        location=(-0.6, 0.2, 0.3),
        rotation=(0, 0, math.radians(30)),
    )
    cart.data.materials.append(material("m_opaque__plastic__blue", (0.1, 0.2, 0.8)))
    wheel = box(
        "Wheel",
        (0.06, 0.06, 0.06),
        location=(0, 0, 0),
        rotation=(math.radians(20), 0, 0),
    )
    wheel.data.materials.append(
        material("rubber_tyre", (0.05, 0.05, 0.05), roughness=0.9)
    )
    wheel.parent = cart
    wheel.matrix_parent_inverse.identity()
    wheel.location = (0.12, -0.1, -0.06)
    wheel.rotation_euler = Euler((math.radians(90), 0, math.radians(15)))
    wheel.scale = (1.0, 1.5, 1.0)

    plain = material("Material", (0.6, 0.5, 0.3))
    crate = box("Crate", (0.25, 0.25, 0.25), location=(0, 0.6, 0.125))
    crate.data.materials.append(plain)
    crate["boom_kind"] = "wood"
    crate["boom_density"] = 600
    crate["boom_body"] = "crate"
    lid = box("Lid", (0.25, 0.25, 0.02), location=(0, 0.6, 0.26))
    lid.data.materials.append(plain)
    lid["boom_body"] = "crate"

    bpy.ops.mesh.primitive_plane_add(size=0.4, location=(0.6, 0.6, 0.002))
    sheet = bpy.context.active_object
    sheet.name = sheet.data.name = "Sheet"
    sheet.data.materials.append(material("Cloth", (0.3, 0.6, 0.3), roughness=1.0))

    bpy.context.view_layer.update()
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    return {
        o.name: {
            "bbox": world_bbox_yup(o),
            "parent": o.parent.name if o.parent else None,
        }
        for o in objs
    }


def main():
    expect = build()
    OUT.mkdir(parents=True, exist_ok=True)
    glb = OUT / "scene.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(glb),
        export_format="GLB",
        export_extras=True,
        export_yup=True,
        export_apply=True,
        export_cameras=False,
        export_lights=False,
    )
    (OUT / "scene.expect.json").write_text(
        json.dumps(expect, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{glb}: {glb.stat().st_size} bytes, {len(expect)} objects")


if __name__ == "__main__":
    main()
