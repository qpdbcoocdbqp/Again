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
        game.open_sandbox("monitor_c01" if "monitor_c01" in assets else assets[0])
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type == "VIEW_3D":
            area.spaces.active.show_region_ui = True
            area.spaces.active.shading.type = "MATERIAL"
    ui.frame_views(bpy.context.screen)


main()
