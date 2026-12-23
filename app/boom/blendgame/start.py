"""Run the game in the Blender app straight from the repository (no add-on install):

    blender --python app/boom/blendgame/start.py

Registers the add-on from this checkout, opens the sandbox with the first prepared asset and shows the Boom sidebar.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# imported after the sys.path change: the add-on comes from this checkout
import bpy

from app.boom import blendgame
from app.boom.blendgame import engine, game, ui

_tries = 0


def show_game():
    """Open the Boom tab of every 3D view's sidebar and point the view at the scene. A timer that runs until the tab
    reads back as Boom: while Blender runs --python scripts the window is not up, and until the sidebar has drawn its
    tab is "UNSUPPORTED" and cannot be set."""
    global _tries
    _tries += 1
    done = True
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            if not space.show_region_ui:
                space.show_region_ui = True
                space.shading.type = "MATERIAL"
                ui.frame_views(win.screen)
            for region in area.regions:
                if region.type != "UI" or region.active_panel_category == "Boom":
                    continue
                done = False
                if region.active_panel_category != "UNSUPPORTED":  # read-only until the sidebar has drawn
                    region.active_panel_category = "Boom"
            area.tag_redraw()
    if not bpy.context.window_manager.windows:
        done = False
    return None if done or _tries > 50 else 0.2  # retry for up to 10 s


def main():
    try:
        blendgame.unregister()
    except (RuntimeError, AttributeError, ValueError):
        pass  # not registered yet
    blendgame.register()
    for o in list(bpy.data.objects):  # the default cube, camera and light
        if o.name in ("Cube", "Camera", "Light"):
            bpy.data.objects.remove(o)
    assets = engine.ready_assets(game.S.root)
    if assets:
        asset = "monitor_c01" if "monitor_c01" in assets else assets[0]
        bpy.context.scene.boom_asset = asset
        game.open_sandbox(asset)
    bpy.app.timers.register(show_game, first_interval=0.5)


main()
