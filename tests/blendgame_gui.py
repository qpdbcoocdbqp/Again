"""The Blender game in a real Blender window, driven by simulated mouse clicks and keys (run by
tests/test_blendgame.py when a Blender app is found):

    blender --enable-event-simulate --factory-startup -p 0 0 1600 900 \
        --python app/boom/blendgame/start.py --python tests/blendgame_gui.py

Covers both tools (charges; dragging, Shift+drag, select, remove, undo) and the Library panel.
Writes gui_log.txt ("ok"/"FAIL" per check, "DONE" at the end) and screenshots to $BOOM_GUI_OUT, then quits."""
import os
import traceback

import bpy
from bpy_extras import view3d_utils
from mathutils import Vector

from app.boom.blendgame import game, library

OUT = os.environ["BOOM_GUI_OUT"]
LOG = os.path.join(OUT, "gui_log.txt")
open(LOG, "w", encoding="utf-8").close()


def log(*a):
    with open(LOG, "a", encoding="utf-8") as f:
        print(*a, file=f)


def check(cond, what):
    log(("ok   " if cond else "FAIL ") + what)


def ctx():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    main = next(r for r in area.regions if r.type == "WINDOW")
    side = next(r for r in area.regions if r.type == "UI")
    return win, area, main, side


def shot(name):
    win, area, *_ = ctx()
    with bpy.context.temp_override(window=win, area=area):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, f"{name}.png"))


def ev(type, value="PRESS", **kw):
    ctx()[0].event_simulate(type, value, **kw)


def key(k, **mods):
    ev(k, "PRESS", **mods)
    ev(k, "RELEASE", **mods)


def click(x, y):
    ev("MOUSEMOVE", "NOTHING", x=x, y=y)
    ev("LEFTMOUSE", "PRESS", x=x, y=y)
    ev("LEFTMOUSE", "RELEASE", x=x, y=y)


def screen_xy(world: Vector):
    _, area, main, _ = ctx()
    p = view3d_utils.location_3d_to_region_2d(main, area.spaces.active.region_3d, world)
    return int(main.x + p.x), int(main.y + p.y)


def centre(obj) -> Vector:
    return obj.matrix_world @ (sum((Vector(b) for b in obj.bound_box), Vector()) / 8)


def drag(x0, y0, x1, y1, shift=False, n=6):
    """Press at (x0, y0), move to (x1, y1) in n steps, release (a generator: yield between events)."""
    ev("MOUSEMOVE", "NOTHING", x=x0, y=y0)
    ev("LEFTMOUSE", "PRESS", x=x0, y=y0, shift=shift)
    yield 0.2
    for i in range(1, n + 1):
        ev("MOUSEMOVE", "NOTHING", x=x0 + (x1 - x0) * i // n, y=y0 + (y1 - y0) * i // n, shift=shift)
        yield 0.1
    ev("LEFTMOUSE", "RELEASE", x=x1, y=y1, shift=shift)
    yield 1.0


def pose(oid):
    return next(o["pose"] for o in game.S.spec["objects"] if o["id"] == oid)


def steps():
    win, area, _, side = ctx()
    sp = area.spaces.active
    # start.py alone must have shown the game: the sidebar open on the Boom tab
    check(sp.show_region_ui and side.active_panel_category == "Boom" and side.width > 1,
          f"start.py opened the Boom sidebar (shown {sp.show_region_ui}, tab {side.active_panel_category!r}, width {side.width})")
    sp.show_region_ui = True
    sp.shading.type = "SOLID"
    side.active_panel_category = "Boom"
    sc = bpy.context.scene
    sc.boom_asset = "monitor_c01"
    with bpy.context.temp_override(window=win, area=area, region=side):
        r = bpy.ops.boom.open()
    check(r == {"FINISHED"} and [o["asset"] for o in game.S.spec["objects"]] == ["monitor_c01"], f"New scene: {r}")
    yield 1.5
    shot("1_open")
    check(not (sp.overlay.show_relationship_lines or sp.show_object_viewport_empty or sp.show_object_viewport_camera
               or sp.show_object_viewport_light),
          "the view shows only the game: no parent lines, empties, camera or sun")

    with bpy.context.temp_override(window=win, area=area, region=side):
        r = bpy.ops.boom.play("INVOKE_DEFAULT")
    check(r == {"RUNNING_MODAL"}, f"Play started from the sidebar: {r}")
    yield 0.5

    # ---- Charge tool: click the screen chunk in the viewport
    scr = game.pieces_by_id()["obj1/c0"]
    x, y = screen_xy(centre(scr))
    win, area, _, side = ctx()
    click(x, y)
    yield 0.5
    check(len(game.S.charges) == 1, f"viewport click placed a charge: {game.S.charges[:1]}")
    shot("2_charge")

    # a click on the sidebar must not place or remove anything
    click(side.x + side.width // 2, side.y + 40)
    yield 0.3
    check(len(game.S.charges) == 1, f"sidebar click left the charges alone ({len(game.S.charges)})")

    # click the marker: removes it; then place a shaped one with T
    bpy.context.view_layer.update()
    mk = next(o for o in game._collection().objects if o.get("boom_marker") is not None)
    click(*screen_xy(mk.matrix_world.translation))
    yield 0.3
    check(len(game.S.charges) == 0, "clicking the marker removed the charge")
    key("T")
    yield 0.2
    check(sc.boom_type == "shaped", "T switched to shaped")
    click(x, y)
    yield 0.3
    check(len(game.S.charges) == 1 and game.S.charges[0]["type"] == "shaped", "shaped charge placed")
    key("Z", ctrl=True)
    yield 0.3
    check(len(game.S.charges) == 0, "Ctrl+Z undid it")
    key("T")
    click(x, y)
    yield 0.3
    key("I")
    yield 0.2
    check(sc.boom_inside, "I switched to inside")
    key("I")
    sc.boom_yield = 1.0
    key("RIGHT_BRACKET")
    yield 0.2
    check(abs(sc.boom_yield - 1.05) < 1e-6, f"] raised the yield to 1.05 ({sc.boom_yield:.2f})")
    for _ in range(4):
        key("RIGHT_BRACKET", shift=True)
    yield 0.2
    check(abs(sc.boom_yield - 2.0) < 1e-6, f"Shift+] stops at the sandbox cap 2.0 ({sc.boom_yield:.2f})")

    key("SPACE")
    yield 1.0
    check(game.S.mode == "done", f"Space detonated: {game.S.report[:1]}")
    check(bpy.context.screen.is_animation_playing, "the explosion plays")
    shot("3_live")
    yield 2.5
    shot("4_after")
    log("     result: " + " | ".join(game.S.report))
    end_frame = sc.frame_end
    key("R")
    yield 0.3
    check(bpy.context.screen.is_animation_playing and sc.frame_current < end_frame, f"R replays (frame {sc.frame_current})")
    yield 0.5
    seed = game.S.spec["seed"]
    key("N")
    yield 1.0
    check(game.S.spec["seed"] == seed + 1 and sc.boom_seed == seed + 1 and game.S.mode == "done", f"N: new seed {game.S.spec['seed']}")
    key("BACK_SPACE")
    yield 0.5
    check(game.S.mode == "aim" and len(game.S.charges) == 1 and len(game.pieces_by_id()) == 21, "Backspace reset, charge kept")

    # ---- Move tool
    key("M")
    yield 0.3
    check(game.S.tool == "move" and sc.boom_tool == "move", "M switched to the Move tool")
    with bpy.context.temp_override(window=win, area=area, region=side):
        r = bpy.ops.boom.add_object(name="misc_pole_bamboo_a01")
    yield 1.0
    check(r == {"FINISHED"} and game.S.selected == "obj2", f"Add put a pole in the scene: {r}")
    shot("5_added")

    pole = next(o for k, o in game.pieces_by_id().items() if k.startswith("obj2/"))
    x0, y0 = screen_xy(centre(pole))
    before = Vector(pose("obj2")["pos"])
    yield from drag(x0, y0, x0 + 150, y0)
    moved = Vector(pose("obj2")["pos"])
    bpy.context.view_layer.update()
    x1, y1 = screen_xy(centre(pole))
    check((moved - before).length > 0.1 and abs(x1 - (x0 + 150)) < 50 and abs(y1 - y0) < 50,
          f"dragging the pole moved it {(moved - before).length:.2f} m, to ({x1}, {y1}) for the pointer at ({x0 + 150}, {y0})")
    shot("6_dragged")

    mon = game.pieces_by_id()["obj1/c0"]
    rot = pose("obj1").get("rot")
    yaw = pose("obj1")["yaw"]
    xm, ym = screen_xy(centre(mon))
    yield from drag(xm, ym, xm + 160, ym, shift=True)
    check(game.S.selected == "obj1" and (pose("obj1")["yaw"] != yaw or pose("obj1").get("rot") != rot),
          f"Shift+drag turned the monitor: yaw {yaw:.1f} -> {pose('obj1')['yaw']:.1f}")
    shot("7_turned")

    sx, sy = screen_xy(centre(pole))
    click(sx, sy)
    yield 0.5
    check(game.S.selected == "obj2", f"a click selects the pole ({game.S.selected})")
    key("DEL")
    yield 0.8
    check([o["id"] for o in game.S.spec["objects"]] == ["obj1"], "Del removed the selected object")
    key("Z", ctrl=True)
    yield 0.8
    check(len(game.S.spec["objects"]) == 2, "Ctrl+Z brought it back")
    key("ESC")
    yield 0.3
    check(game.S.selected is None, "Esc deselected")
    key("C")
    yield 0.2
    check(game.S.tool == "charge", "C switched back to the Charge tool")
    key("ESC")
    yield 0.3

    # ---- Library panel (open by default, under the game panel)
    sc.boom_lib_query = "pole"
    ctx()[1].tag_redraw()  # a property set from a script does not redraw the sidebar
    yield 0.5
    shot("8_library")
    found = library.query(game.S.root, "pole")
    check(found is None or all("pole" in r["name"].lower() for r in found[1]), f"Library search: {found and found[0]} matches")


gen = steps()


def tick():
    try:
        return next(gen)
    except StopIteration:
        log("DONE")
    except Exception:  # noqa: BLE001  any error: log it and quit, else the window stays open until the timeout
        log("ERROR " + traceback.format_exc())
    bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(tick, first_interval=3.0)
