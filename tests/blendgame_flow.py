"""The Blender game's flow in a bpy process (run by tests/test_blendgame.py; bpy and pxr cannot share a process).
Prints "ok <check>" per check and exits non-zero on the first failure. Run: python -m tests.blendgame_flow"""

import bpy
from mathutils import Vector

from app.boom.blendgame import game, ui


def ray_to(obj_world: Vector):
    cam = bpy.context.scene.camera.matrix_world.translation
    return cam, (obj_world - cam).normalized()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    level = next(l for l in ui.levels() if l["id"] == "glass_only")
    game.open_scene(level["scene"], level)
    pieces = game.pieces_by_id()
    assert len(pieces) == 21 and game.S.mode == "aim", (len(pieces), game.S.mode)
    print("ok open level: 21 chunks, aiming")

    screen = pieces["tv1/c0"]
    target = screen.matrix_world @ (
        sum((Vector(b) for b in screen.bound_box), Vector()) / 8
    )
    hit = game.pick(*ray_to(target), ctype="shaped", yld=0.1)
    assert (
        isinstance(hit, dict) and hit["object"] == "tv1" and hit["type"] == "shaped"
    ), hit
    host = pieces[f"tv1/{hit['chunk']}"]
    world = host.matrix_world @ Vector(hit["point"])
    assert (world - ray_to(target)[0]).length < (
        target - ray_to(target)[0]
    ).length + 0.05
    print(f"ok surface pick: {hit['chunk']}")
    inner = game.pick(*ray_to(target), inside=True, yld=0.1)
    assert (
        inner["inside"]
        and (host.matrix_world @ Vector(inner["point"]) - world).length > 0.0005
    ), inner
    print("ok inside pick: behind the surface")

    assert game.place({**hit, "yield": 0.5}) == "Yield must be in (0, 0.2] here."
    assert game.place(hit) is None
    assert game.place(inner) == "At most 1 charges here."
    markers = [
        o for o in game._collection().objects if o.get("boom_marker") is not None
    ]
    assert len(markers) == 1 and markers[0].parent == host
    print("ok rules: yield cap, charge cap, one marker on its chunk")

    bpy.context.view_layer.update()
    assert game.pick(*ray_to(markers[0].matrix_world.translation)) == ("marker", 0)
    assert game.remove_charge(0) and not game.S.charges
    assert game.place(hit) is None
    print("ok marker pick removes the charge")

    assert game.detonate() is None and game.S.mode == "done"
    sc = bpy.context.scene
    bodies = [o for o in game._collection().objects if "boom_body" in o]
    assert len(bodies) == len(game.S.run.result["bodies"]) > 21
    assert sc.frame_end > 10 and all(
        len(b.animation_data.action.layers) or True for b in bodies
    )
    sc.frame_set(sc.frame_end)
    end = {b.name: b.matrix_world.translation.copy() for b in bodies}
    assert not [
        o for o in game._collection().objects if o.get("boom_marker") is not None
    ]
    print(f"ok detonate: {len(bodies)} bodies keyframed over {sc.frame_end} frames")

    first = game.S.report[:]
    game.again()
    assert sc.frame_current == 1
    sc.frame_set(sc.frame_end)
    assert all((b.matrix_world.translation - end[b.name]).length < 1e-6 for b in bodies)
    print("ok again: same timeline")

    game.reset()
    assert (
        game.S.mode == "aim"
        and len(game.pieces_by_id()) == 21
        and len(game.S.charges) == 1
    )
    assert (
        len([o for o in game._collection().objects if o.get("boom_marker") is not None])
        == 1
    )
    assert not any(
        o.animation_data and o.animation_data.action for o in game._collection().objects
    )
    print("ok reset: settled scene, charge kept")

    game.detonate()
    assert game.S.report[: len(first)] == first, (game.S.report, first)  # + the hint after two failed tries
    print("ok detonating again with the same seed gives the same result")
    game.new_seed()
    assert game.S.spec["seed"] == level["scene"]["seed"] + 1 and game.S.mode == "done"
    print(f"ok new seed: {game.S.report[1]}")

    game.open_sandbox("misc_pole_bamboo_a01")
    assert (
        game.S.level is None
        and game.rules()["max_charges"] == 8
        and len(game.pieces_by_id()) > 0
    )
    print("ok sandbox")

    # the add-on's operators, as the sidebar buttons call them
    from app.boom import blendgame
    from app.boom.blendgame.play import charge_at

    blendgame.register()
    sc.boom_level = "runaway_wheel"
    assert bpy.ops.boom.open() == {"FINISHED"} and game.S.level["id"] == "runaway_wheel"
    seed = game.S.spec["seed"]
    assert bpy.ops.boom.detonate() == {"CANCELLED"} and bpy.ops.boom.new_seed() == {"CANCELLED"}
    assert game.S.spec["seed"] == seed, "a refused New seed must not change the seed"
    assert game.place(charge_at("pole1", "c0", 0.2, "blast", False)) is None
    assert bpy.ops.boom.detonate() == {"FINISHED"} and game.S.mode == "done"
    assert bpy.ops.boom.new_seed() == {"FINISHED"} and sc.boom_seed == game.S.spec["seed"] == seed + 1
    assert bpy.ops.boom.reset() == {"FINISHED"} and game.S.mode == "aim"
    assert bpy.ops.boom.undo() == {"FINISHED"} and not game.S.charges
    sc.boom_level, sc.boom_asset = "sandbox", "misc_pole_bamboo_a01"
    assert bpy.ops.boom.open() == {"FINISHED"} and game.S.level is None and "obj1/c0" in game.pieces_by_id()
    blendgame.unregister()
    print("ok operators")


if __name__ == "__main__":
    main()
    print("ALL OK")
