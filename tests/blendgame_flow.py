"""The Blender game's flow in a bpy process (run by tests/test_blendgame.py; bpy and pxr cannot share a process).
Prints "ok <check>" per check and exits non-zero on the first failure. Run: python -m tests.blendgame_flow"""

import bpy
from mathutils import Vector

from app.boom.blendgame import engine, game, library

POLE = "misc_pole_bamboo_a01"


def ray_to(obj_world: Vector):
    cam = bpy.context.scene.camera.matrix_world.translation
    return cam, (obj_world - cam).normalized()


def centre(obj) -> Vector:
    return obj.matrix_world @ (sum((Vector(b) for b in obj.bound_box), Vector()) / 8)


def markers():
    return [o for o in game._collection().objects if o.get("boom_marker") is not None]


def pose(oid):
    return next(o["pose"] for o in game.S.spec["objects"] if o["id"] == oid)


def charges_and_replay():
    game.open_sandbox("monitor_c01")
    pieces = game.pieces_by_id()
    assert len(pieces) == 21 and game.S.mode == "aim" and game.S.tool == "charge", (
        len(pieces),
        game.S.mode,
    )
    assert game.S.selected == "obj1", "the only object is the selected one"
    print("ok open sandbox: 21 chunks, aiming")

    target = centre(pieces["obj1/c0"])
    hit = game.pick(*ray_to(target), ctype="shaped", yld=0.1)
    assert (
        isinstance(hit, dict) and hit["object"] == "obj1" and hit["type"] == "shaped"
    ), hit
    host = pieces[f"obj1/{hit['chunk']}"]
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

    assert game.place({**hit, "yield": 2.5}) == "Yield must be in (0, 2.0] here."
    for _ in range(game.RULES["max_charges"]):
        assert game.place(hit) is None
    assert game.place(inner) == "At most 8 charges here."
    game.clear_charges()
    assert game.place(hit) is None
    assert len(markers()) == 1 and markers()[0].parent == host
    print("ok rules: yield cap, charge cap, one marker on its chunk")

    bpy.context.view_layer.update()
    assert game.pick(*ray_to(markers()[0].matrix_world.translation)) == ("marker", 0)
    assert game.remove_charge(0) and not game.S.charges
    assert game.place({**hit, "yield": 1.0}) is None
    print("ok marker pick removes the charge")

    assert game.detonate() is None and game.S.mode == "done"
    sc = bpy.context.scene
    bodies = [o for o in game._collection().objects if "boom_body" in o]
    assert len(bodies) == len(game.S.run.result["bodies"]) > 21
    assert sc.frame_end > 10 and not markers()
    sc.frame_set(sc.frame_end)
    end = {b.name: b.matrix_world.translation.copy() for b in bodies}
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
    assert len(markers()) == 1
    assert not any(
        o.animation_data and o.animation_data.action for o in game._collection().objects
    )
    print("ok reset: settled scene, charge kept")

    game.detonate()
    assert game.S.report == first, (game.S.report, first)
    print("ok detonating again with the same seed gives the same result")
    seed = game.S.spec["seed"]
    game.new_seed()
    assert game.S.spec["seed"] == seed + 1 and game.S.mode == "done"
    print(f"ok new seed: {game.S.report[0]}")


def move_tool():
    game.open_sandbox("monitor_c01")
    game.set_tool("move")
    c0 = game.pieces_by_id()["obj1/c0"]
    assert c0.select_get(), "the selected object is highlighted with the Move tool"
    hit = game.pick(*ray_to(centre(c0)))
    assert game.place(hit) is None

    yaw = pose("obj1")["yaw"]
    assert game.turn() is None
    assert abs((pose("obj1")["yaw"] - yaw) % 360 - 90) < 1, pose("obj1")
    assert (
        game.S.mode == "aim"
        and len(game.S.charges) == 1
        and markers()[0].parent.name == c0.name
    )
    turned = c0.matrix_world.copy()
    assert game.undo_move() is None and abs(pose("obj1")["yaw"] - yaw) < 1
    assert (
        c0.matrix_world.translation - turned.translation
    ).length > 1e-4 or c0.matrix_world != turned
    assert game.undo_move() == "Nothing to undo."
    print("ok turn moves the object and its charge; undo puts it back")

    assert game.add_object(POLE) is None and game.S.selected == "obj2"
    added = dict(pose("obj2"))
    assert (
        any(k.startswith("obj2/") for k in game.pieces_by_id())
        and len(game.S.spec["objects"]) == 2
    )
    pole = next(o for k, o in game.pieces_by_id().items() if k.startswith("obj2/"))
    assert (
        game.place(game.pick(*ray_to(centre(pole)))) is None
        and len(game.S.charges) == 2
    )
    print("ok add: a second object on free floor, selected")

    # drag the pole 0.5 m along x on the floor: press on it, move the pointer, release
    bpy.context.view_layer.update()
    start, before = centre(pole), Vector(pose("obj2")["pos"])
    cam = bpy.context.scene.camera.matrix_world.translation
    assert game.drag_begin(cam, (start - cam).normalized(), (500, 300))
    goal = start + Vector((0.5, 0, 0))
    game.drag_update(
        cam, (goal - cam).normalized(), (502, 300), False, Vector((1, 0, 0))
    )
    assert not game.S.drag["moved"], "a few pixels are a click, not a drag"
    game.drag_update(
        cam, (goal - cam).normalized(), (580, 300), False, Vector((1, 0, 0))
    )
    bpy.context.view_layer.update()
    assert game.S.drag["previews"] and (centre(pole) - goal).length < 0.1, (
        centre(pole),
        goal,
    )
    assert game.drag_finish(True) is None and game.S.drag is None
    moved = Vector(pose("obj2")["pos"])
    assert abs(moved.x - before.x - 0.5) < 0.1 and abs(moved.z - before.z) < 0.1, (
        before,
        moved,
    )  # Y-up: z is depth
    print(f"ok drag: the pole moved {moved.x - before.x:.2f} m in x and settled there")

    bpy.context.view_layer.update()
    here = centre(pole)
    assert game.drag_begin(cam, (here - cam).normalized(), (500, 300))
    game.drag_update(
        cam,
        (here + Vector((0.8, 0, 0)) - cam).normalized(),
        (600, 300),
        False,
        Vector((1, 0, 0)),
    )
    assert game.drag_finish(False) is None
    bpy.context.view_layer.update()
    assert (centre(pole) - here).length < 1e-5 and Vector(pose("obj2")["pos"]) == moved
    print("ok a cancelled drag changes nothing")

    # the engine dies mid-drag: the bodies go back, the drag ends, and the next change works on the restarted engine
    assert game.drag_begin(cam, (here - cam).normalized(), (500, 300))
    game.drag_update(cam, (here + Vector((0.8, 0, 0)) - cam).normalized(), (600, 300), False, Vector((1, 0, 0)))
    game.S.session.proc.kill()
    game.S.session.proc.wait()
    try:
        game.drag_update(cam, (here + Vector((0.6, 0, 0)) - cam).normalized(), (590, 300), False, Vector((1, 0, 0)))
        raise AssertionError("expected EngineError")
    except engine.EngineError:
        pass
    bpy.context.view_layer.update()
    assert game.S.drag is None and (centre(pole) - here).length < 1e-5, (centre(pole), here)
    assert game.turn("obj2") is None and game.undo_move() is None and Vector(pose("obj2")["pos"]) == moved
    print("ok an engine crash mid-drag puts the bodies back; the restarted engine has the scene")

    assert game.mount("wall") is None
    assert game.S.state["frames"]["obj2"]["wall"] is not None, game.S.state["frames"][
        "obj2"
    ]
    assert (
        game.mount("floor") is None and game.S.state["frames"]["obj2"]["wall"] is None
    )
    assert game.flip(Vector((1, 0, 0))) is None and game.reset_pose() is None
    print("ok mount on the wall and back, flip, reset pose")

    assert game.turn("obj2") is None  # not in the pose it entered with when it is removed
    assert game.remove_object() is None and [
        o["id"] for o in game.S.spec["objects"]
    ] == ["obj1"]
    assert len(game.S.charges) == 1 and not any(
        k.startswith("obj2/") for k in game.pieces_by_id()
    )
    assert game.remove_object("obj1") == "The last object cannot be removed."
    assert (
        game.undo_move() is None
        and len(game.S.spec["objects"]) == 2
        and len(game.S.charges) == 2
    )
    assert game.reset_pose("obj2") is None
    back = pose("obj2")
    assert abs(back["yaw"] - added["yaw"]) < 1 and (Vector(back["pos"]) - Vector(added["pos"])).length < 0.05, (back, added)
    print("ok remove takes the object and its charge; undo brings both back, with the pose it entered with")

    assert game.detonate() is None
    assert {b["object"] for b in game.S.run.result["bodies"]} == {"obj1", "obj2"}
    assert game.turn() is None and game.S.mode == "aim", (
        "a Move tool change resets an exploded scene"
    )
    print("ok detonate both; a move afterwards starts from the settled scene")
    game.set_tool("charge")


def operators():
    """The add-on's operators, as the sidebar buttons call them."""
    from app.boom import blendgame
    from app.boom.blendgame.play import charge_at

    blendgame.register()
    try:
        sc = bpy.context.scene
        sc.boom_asset = "monitor_c01"
        assert (
            bpy.ops.boom.open() == {"FINISHED"}
            and game.S.spec["objects"][0]["asset"] == "monitor_c01"
        )
        seed = game.S.spec["seed"]
        assert bpy.ops.boom.detonate() == {"CANCELLED"} and bpy.ops.boom.new_seed() == {
            "CANCELLED"
        }
        assert game.S.spec["seed"] == seed, (
            "a refused New seed must not change the seed"
        )
        assert game.place(charge_at("obj1", "c0", 0.5, "blast", False)) is None
        assert bpy.ops.boom.detonate() == {"FINISHED"} and game.S.mode == "done"
        assert (
            bpy.ops.boom.new_seed() == {"FINISHED"}
            and sc.boom_seed == game.S.spec["seed"] == seed + 1
        )
        assert bpy.ops.boom.reset() == {"FINISHED"} and game.S.mode == "aim"
        assert bpy.ops.boom.undo() == {"FINISHED"} and not game.S.charges
        print("ok charge operators")

        sc.boom_tool = "move"
        assert game.S.tool == "move"
        assert bpy.ops.boom.turn() == {"FINISHED"} and len(game.S.history) == 1
        assert bpy.ops.boom.undo() == {"FINISHED"} and not game.S.history, (
            "Ctrl+Z undoes the move with the Move tool"
        )
        assert (
            bpy.ops.boom.add_object(name=POLE) == {"FINISHED"}
            and game.S.selected == "obj2"
        )
        assert (
            bpy.ops.boom.mount(to="wall") == {"FINISHED"}
            and game.S.state["frames"]["obj2"]["wall"]
        )
        assert bpy.ops.boom.flip() == {"FINISHED"} and bpy.ops.boom.reset_pose() == {
            "FINISHED"
        }
        assert (
            bpy.ops.boom.remove_object() == {"FINISHED"}
            and len(game.S.spec["objects"]) == 1
        )
        assert bpy.ops.boom.remove_object() == {"CANCELLED"}, "the last object stays"
        assert (
            bpy.ops.boom.undo_move() == {"FINISHED"}
            and len(game.S.spec["objects"]) == 2
        )
        sc.boom_tool = "charge"
        assert game.S.tool == "charge"
        print("ok move operators")

        sc.boom_lib_page = 0
        assert bpy.ops.boom.lib_page(delta=-1) == {"FINISHED"} and sc.boom_lib_page == 0
        catalog = library.query(game.S.root, "", 0, 0)
        if catalog and catalog[0] > library.PAGE:  # needs a synced catalog with more than one page
            assert bpy.ops.boom.lib_page(delta=1) == {"FINISHED"} and sc.boom_lib_page == 1
            sc.boom_lib_query = "pole"
            assert sc.boom_lib_page == 0, "a new search starts on its first page"
        sc.boom_lib_query = "pole"
        for _ in range(3):
            bpy.ops.boom.lib_page(delta=1)
        found = library.query(game.S.root, "pole", 0, 0)
        assert sc.boom_lib_page == max(0, -(-(found[0] if found else 0) // library.PAGE) - 1), "no page past the last"
        sc.boom_lib_query = ""
        assert bpy.ops.boom.lib_delete("EXEC_DEFAULT", name="monitor_c01") == {
            "CANCELLED"
        }, "in the scene"
        assert (game.S.root / "data" / "monitor_c01" / "boom" / "pieces.glb").exists()
        print("ok library operators (no download here)")
    finally:
        blendgame.unregister()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    charges_and_replay()
    move_tool()
    operators()


if __name__ == "__main__":
    main()
    print("ALL OK")
