"""The Blender game in a real Blender window, driven by simulated mouse clicks and keys (run by
tests/test_blendgame.py when a Blender app is found):

    blender --enable-event-simulate --factory-startup -p 0 0 1600 900 \
        --python app/boom/blendgame/start.py --python tests/blendgame_gui.py

Writes gui_log.txt ("ok"/"FAIL" per check, "DONE" at the end) and screenshots to $BOOM_GUI_OUT, then quits."""
import os
import traceback

import bpy
from bpy_extras import view3d_utils
from mathutils import Vector

from app.boom.blendgame import game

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


def steps():
    win, area, _, side = ctx()
    sp = area.spaces.active
    sp.show_region_ui = True
    sp.shading.type = "SOLID"
    side.active_panel_category = "Boom"
    sc = bpy.context.scene
    sc.boom_level = "glass_only"
    with bpy.context.temp_override(window=win, area=area, region=side):
        r = bpy.ops.boom.open()
    check(r == {"FINISHED"} and game.S.level["id"] == "glass_only", f"Open level glass_only: {r}")
    yield 1.5
    shot("1_open")

    with bpy.context.temp_override(window=win, area=area, region=side):
        r = bpy.ops.boom.aim("INVOKE_DEFAULT")
    check(r == {"RUNNING_MODAL"}, f"Aim tool started from the sidebar: {r}")
    yield 0.5

    # click the screen chunk in the viewport
    bpy.context.view_layer.update()
    scr = game.pieces_by_id()["tv1/c0"]
    centre = scr.matrix_world @ (sum((Vector(b) for b in scr.bound_box), Vector()) / 8)
    x, y = screen_xy(centre)
    win, area, _, side = ctx()
    sc.boom_yield = 0.1
    click(x, y)
    yield 0.5
    check(len(game.S.charges) == 1, f"viewport click placed a charge: {game.S.charges[:1]}")
    shot("2_charge")

    # a click on the sidebar must not place or remove anything
    click(side.x + side.width // 2, side.y + 40)
    yield 0.3
    check(len(game.S.charges) == 1, f"sidebar click left the charges alone ({len(game.S.charges)})")

    # a second viewport click, away from the marker: the level allows one charge -> refused, still 1
    click(x, y - 30)
    yield 0.3
    check(len(game.S.charges) == 1, "second charge refused (max 1)")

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
    click(x, y)
    yield 0.3
    key("I")
    yield 0.2
    check(sc.boom_inside, "I switched to inside")
    key("I")
    key("RIGHT_BRACKET")
    yield 0.2
    check(abs(sc.boom_yield - 0.15) < 1e-6, f"] raised the yield to 0.15 ({sc.boom_yield:.2f})")
    key("RIGHT_BRACKET", shift=True)
    yield 0.2
    check(abs(sc.boom_yield - 0.2) < 1e-6, f"Shift+] stops at the level cap 0.2 ({sc.boom_yield:.2f})")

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
    key("DEL")
    yield 0.3
    check(not game.S.charges, "Del cleared the charges")
    key("ESC")
    yield 0.3
    shot("5_end")

    # sandbox through the sidebar operators
    sc.boom_level = "sandbox"
    sc.boom_asset = "misc_pole_bamboo_a01"
    with bpy.context.temp_override(window=win, area=area, region=side):
        r = bpy.ops.boom.open()
    yield 1.0
    check(game.S.level is None and "obj1/c0" in game.pieces_by_id(), f"sandbox opened: {r}")
    shot("6_sandbox")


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
