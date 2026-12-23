"""Again, the explosion game, as a Blender add-on: open a level or the sandbox, click to place charges, detonate,
replay. The physics is the native engine (native/boom-sim, see engine.py); Blender builds, animates and renders.

    blender --python app/boom/blendgame/start.py                 # from the repository: register and open the sandbox
    python -m app.boom.blendgame.play --level clear_out ...      # headless (bpy module): play scripted, render

Only stdlib, numpy and bpy are imported (Blender's bundled Python has nothing else), and nothing from app.* outside
this package: bpy and usd-core cannot share a process.
"""
bl_info = {
    "name": "Boom (Again explosion game)",
    "author": "again",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "3D View > Sidebar > Boom",
    "description": "Place charges on SimReady assets, detonate, replay",
    "category": "Game",
}


def register():
    from . import ui
    ui.register()


def unregister():
    from . import ui
    ui.unregister()
