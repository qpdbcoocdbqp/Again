"""Again, the explosion game, as a Blender add-on: a sandbox scene to arrange with the Move tool (drag, stack, turn,
mount, add and remove objects), click to place charges, detonate, replay; a Library panel downloads more assets. The
physics is the native engine (native/boom-sim serve, see engine.py); Blender builds, animates and renders.

    blender --python app/boom/blendgame/start.py                 # from the repository: register and open the sandbox
    python -m app.boom.blendgame.play --charge obj1/c0:2.0 ...  # headless (bpy module): play scripted, render

Only stdlib, numpy and bpy are imported (Blender's bundled Python has nothing else), and nothing from app.* outside
this package: bpy and usd-core cannot share a process.
"""
bl_info = {
    "name": "Boom (Again explosion game)",
    "author": "again",
    "version": (0, 2, 0),
    "blender": (4, 2, 0),
    "location": "3D View > Sidebar > Boom",
    "description": "Arrange SimReady assets, place charges, detonate, replay",
    "category": "Game",
}


def register():
    from . import ui
    ui.register()


def unregister():
    from . import ui
    ui.unregister()
