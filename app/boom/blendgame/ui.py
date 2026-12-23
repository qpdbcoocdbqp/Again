"""Blender UI of the game: a "Boom" tab in the 3D view's sidebar (scene, charges, Move tool, results, library), its
operators, and the Play tool (a modal operator: with the Charge tool a click places a charge, with the Move tool a
drag moves an object; the game's keys work while it runs). Everything it does goes through game.py / library.py."""

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy_extras import view3d_utils
from mathutils import Vector

from . import engine, game, library

_items: dict[
    str, list
] = {}  # EnumProperty item callbacks must keep their lists alive (Blender reads raw strings)
_jobs: library.Jobs | None = None
_seen: set[int] = set()  # finished jobs already handled
YIELD_STEP = 0.05
KEYS = {
    "charge": "Click: place / remove charge · C/M tool · Space detonate · R again · N new seed · Backspace reset · "
    "Ctrl+Z undo · Del clear · I inside · T blast/shaped · [ ] yield · Esc stop",
    "move": "Click: select · Drag: move (onto another object: stack) · Shift+drag: turn / tip · C/M tool · "
    "Del remove · Ctrl+Z undo · Space detonate · Esc deselect / stop",
}


def jobs() -> library.Jobs:
    global _jobs
    if _jobs is None or _jobs.root != game.S.root:
        _jobs = library.Jobs(game.S.root)
        _seen.clear()  # job ids start again at 1
    return _jobs


def _asset_items(self, context):
    _items["assets"] = [(a, a, "") for a in engine.ready_assets(game.S.root)] or [
        ("", "(no playable asset)", "")
    ]
    return _items["assets"]


def _set_tool(self, context):
    if game.S.tool != self.boom_tool:
        game.set_tool(self.boom_tool)


PROPS = {
    "boom_asset": EnumProperty(
        name="Object",
        items=_asset_items,
        description="Asset of a new scene, or to add to it",
    ),
    "boom_tool": EnumProperty(
        name="Tool",
        update=_set_tool,
        items=[
            ("charge", "Charge", "Click the object to place charges (C)"),
            ("move", "Move", "Drag objects; Shift+drag turns / tips them (M)"),
        ],
    ),
    "boom_type": EnumProperty(
        name="Charge",
        items=[
            ("blast", "Blast", "Pushes in every direction"),
            ("shaped", "Shaped", "Drives the blast along a 30° cone into the surface"),
        ],
    ),
    "boom_yield": FloatProperty(
        name="Yield",
        default=1.0,
        min=YIELD_STEP,
        max=game.RULES["max_yield"],
        step=5,
        precision=2,
    ),
    "boom_inside": BoolProperty(
        name="Inside", description="Place the charge inside the object (I)"
    ),
    "boom_seed": IntProperty(name="Seed", default=game.DEFAULT_SEED, min=0),
    "boom_inner": BoolProperty(
        name="Inner colliders",
        default=True,
        description="Colliders hidden inside their body take part in contacts (slower, K in the web game)",
    ),
    "boom_lib_query": StringProperty(
        name="Search",
        description="Part of an asset name",
        options={"TEXTEDIT_UPDATE"},
        update=lambda self, _ctx: setattr(
            self, "boom_lib_page", 0
        ),  # a new search starts on its first page
    ),
    "boom_lib_page": IntProperty(name="Page", default=0, min=0),
}


def _report(op, msg, kind="WARNING"):
    if msg:
        op.report({kind}, msg)


def _play(context):
    if context.screen and not context.screen.is_animation_playing:
        bpy.ops.screen.animation_play()


def _stop(context):
    if context.screen and context.screen.is_animation_playing:
        bpy.ops.screen.animation_cancel(restore_frame=False)


def _redraw(context=None):
    screen = (context or bpy.context).screen
    for area in screen.areas if screen else []:
        area.tag_redraw()


def camera_right(context) -> Vector:
    """The 3D view's right axis (Blender world); the scene camera's without a 3D view (headless)."""
    for area in context.screen.areas if context.screen else []:
        if area.type == "VIEW_3D":
            return area.spaces.active.region_3d.view_rotation @ Vector((1, 0, 0))
    cam = context.scene.camera
    return cam.matrix_world.to_3x3().col[0] if cam else Vector((1, 0, 0))


def frame_views(screen):
    """Point every 3D view of `screen` at the scene from the game camera's angle (the default view is a speck), and
    show only the game: every piece hangs from a body empty under the root, so Blender would draw an empty (a cross)
    and a dashed parent line for each of them, and the camera and the sun on top."""
    if screen is None or game.S.view is None:
        return
    target, eye = game.S.view
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_relationship_lines = False
            space.show_object_viewport_empty = False
            space.show_object_viewport_camera = False
            space.show_object_viewport_light = False
            rv3d = space.region_3d
            rv3d.view_perspective = "PERSP"
            rv3d.view_location = target
            rv3d.view_rotation = (target - eye).to_track_quat("-Z", "Y")
            rv3d.view_distance = (eye - target).length
            area.tag_redraw()


# ---------------------------------------------------------------- operators
GAME = ("aim", "done")
ANY = ("empty", "aim", "done")


def _op(idname, label, fn, description, needs=GAME, props=None, stops=True):
    """An operator class running fn(op, context) -> error message or None (then CANCELLED)."""

    def execute(self, context):
        if game.S.mode not in needs:
            self.report({"WARNING"}, "Open a scene first.")
            return {"CANCELLED"}
        if stops:
            _stop(context)
        try:
            msg = fn(self, context)
        except (engine.EngineError, library.LibraryError) as e:
            _report(self, str(e), "ERROR")
            return {"CANCELLED"}
        _report(self, msg)
        _redraw(context)
        return {"CANCELLED"} if msg else {"FINISHED"}

    ns = {
        "bl_idname": f"boom.{idname}",
        "bl_label": label,
        "bl_description": description,
        "execute": execute,
        "__annotations__": props or {},
    }
    return type(f"BOOM_OT_{idname}", (bpy.types.Operator,), ns)


def _open(op, context):
    sc = context.scene
    if not sc.boom_asset:
        return "No playable asset: download one in the Library."
    game.open_sandbox(sc.boom_asset, sc.boom_seed, not sc.boom_inner)
    sc.boom_tool = game.S.tool
    frame_views(context.screen)
    return None


def _detonate(op, context):
    if game.S.mode == "aim":
        game.set_seed(context.scene.boom_seed)  # the Seed field as it is now
    err = game.detonate()
    if not err:
        _play(context)
    return err


def _again(op, context):
    game.again()
    _play(context)


def _new_seed(op, context):
    err = game.new_seed()
    context.scene.boom_seed = game.S.spec["seed"]
    if not err:
        _play(context)
    return err


def _reset(op, context):
    game.set_seed(context.scene.boom_seed)
    game.reset()


def _undo(op, context):
    """Ctrl+Z: the last move with the Move tool, the last charge with the Charge tool."""
    if game.S.tool == "move":
        return game.undo_move()
    if game.S.mode != "aim":
        game.reset()
    if game.S.charges:
        game.remove_charge(len(game.S.charges) - 1)
    return None


def _add(op, context):
    return game.add_object(op.name or context.scene.boom_asset)


def _download(op, context):
    jobs().submit("download", op.name)
    _watch_jobs()


def _sync(op, context):
    jobs().submit("sync")
    _watch_jobs()


def _delete(op, context):
    if game.S.spec and any(o["asset"] == op.name for o in game.S.spec["objects"]):
        return f"{op.name} is in the scene: remove it first."
    library.delete_asset(game.S.root, op.name)
    game.S.meshes.pop(op.name, None)
    return None


def _page(op, context):
    sc = context.scene
    found = library.query(
        game.S.root, sc.boom_lib_query, 0, 0
    )  # just the number of matches
    last = max(0, -(-found[0] // library.PAGE) - 1) if found else 0
    sc.boom_lib_page = min(last, max(0, sc.boom_lib_page + op.delta))


def _name():
    return {"name": StringProperty(options={"SKIP_SAVE"})}


OPS = [
    _op(
        "open",
        "New scene",
        _open,
        "A new sandbox scene with the selected object, settled",
        ANY,
    ),
    _op("detonate", "Detonate", _detonate, "Fire every charge (Space)"),
    _op("again", "Again", _again, "Replay the same explosion (R)", ("done",)),
    _op(
        "new_seed",
        "New seed",
        _new_seed,
        "Same charges, the next seed: a different break (N)",
    ),
    _op(
        "reset", "Reset", _reset, "Back to the settled scene, charges kept (Backspace)"
    ),
    _op(
        "undo",
        "Undo",
        _undo,
        "Charge tool: remove the last charge; Move tool: undo the last move (Ctrl+Z)",
    ),
    _op(
        "clear",
        "Clear charges",
        lambda op, c: game.clear_charges(),
        "Remove every charge (Del)",
    ),
    _op(
        "flip",
        "Flip",
        lambda op, c: game.flip(camera_right(c)),
        "Tip the selected object 90° over its side as seen from the view (on a wall: turn its back to the room)",
    ),
    _op(
        "turn",
        "Turn",
        lambda op, c: game.turn(),
        "Turn the selected object 90° about the vertical (on a wall: in the wall's plane)",
    ),
    _op(
        "reset_pose",
        "Reset pose",
        lambda op, c: game.reset_pose(),
        "Back to the pose it entered the scene with",
    ),
    _op(
        "mount",
        "Mount",
        lambda op, c: game.mount(op.to),
        "Put the selected object on the floor, hang it from the ceiling or on the nearest wall",
        props={
            "to": EnumProperty(
                items=[
                    ("floor", "Floor", ""),
                    ("ceiling", "Ceiling", ""),
                    ("wall", "Wall", ""),
                ]
            )
        },
    ),
    _op(
        "remove_object",
        "Remove",
        lambda op, c: game.remove_object(),
        "Take the selected object (and its charges) out of the scene (Del)",
    ),
    _op(
        "undo_move",
        "Undo move",
        lambda op, c: game.undo_move(),
        "Objects and charges as before the last move (Ctrl+Z)",
    ),
    _op(
        "add_object",
        "Add",
        _add,
        f"Add the object on free floor (at most {game.MAX_OBJECTS})",
        props=_name(),
    ),
    _op(
        "lib_download",
        "Download",
        _download,
        "Download the asset and build its game data (in the background)",
        ANY,
        _name(),
        stops=False,
    ),
    _op(
        "lib_sync",
        "Sync catalog",
        _sync,
        "Refresh the list of SimReady assets from Hugging Face (1-2 min)",
        ANY,
        stops=False,
    ),
    _op(
        "lib_delete",
        "Delete",
        _delete,
        "Delete the downloaded asset from data/",
        ANY,
        _name(),
        stops=False,
    ),
    _op(
        "lib_page",
        "Page",
        _page,
        "Previous / next page",
        ANY,
        {"delta": IntProperty(default=1)},
        stops=False,
    ),
]


def _delete_invoke(self, context, event):
    return context.window_manager.invoke_confirm(
        self, event, title=f"Delete {self.name}?", confirm_text="Delete"
    )


next(c for c in OPS if c.bl_idname == "boom.lib_delete").invoke = _delete_invoke


def _watch_jobs():
    if not bpy.app.timers.is_registered(_poll_jobs):
        bpy.app.timers.register(_poll_jobs, first_interval=0.5)


def _poll_jobs():
    """Redraw while jobs run; a finished download drops the asset's cached meshes (it may have been rebuilt)."""
    for j in jobs().jobs():
        if j["state"] in library.ENDED and j["id"] not in _seen:
            _seen.add(j["id"])
            if j["kind"] == "download":
                game.S.meshes.pop(j["name"], None)
            print(
                f"boom: {j['kind']} {j['name'] or ''}: {j['state']} {j['message'] or ''}"
            )
    _redraw()
    return 0.5 if jobs().busy() else None


# ---------------------------------------------------------------- the Play tool
class BOOM_OT_play(bpy.types.Operator):
    """Clicks and keys go to the game (Charge tool: place charges, Move tool: drag objects) until Esc"""

    bl_idname, bl_label = "boom.play", "Play"

    def invoke(self, context, event):
        if game.S.mode == "empty":
            self.report({"WARNING"}, "Open a scene first.")
            return {"CANCELLED"}
        self.dragging = False
        context.window_manager.modal_handler_add(self)
        self._status(context)
        return {"RUNNING_MODAL"}

    @staticmethod
    def _status(context):
        context.workspace.status_text_set(KEYS[game.S.tool])

    def finish(self, context):
        if self.dragging:
            game.drag_finish(False)
        context.workspace.status_text_set(None)
        return {"FINISHED"}

    @staticmethod
    def ray(context, event, anywhere=False):
        """(origin, direction, mouse xy) of the world ray under the mouse in the 3D view's main region (the operator
        may start from the sidebar). With region overlap the main region also lies under the sidebar and the toolbar:
        clicks there are theirs, except while dragging (`anywhere`)."""

        def under(r):
            return (
                r.x <= event.mouse_x < r.x + r.width
                and r.y <= event.mouse_y < r.y + r.height
            )

        for area in context.screen.areas:
            if area.type != "VIEW_3D":
                continue
            if not anywhere and any(
                r.type in {"UI", "TOOLS", "HEADER", "TOOL_HEADER"} and under(r)
                for r in area.regions
            ):
                return None
            for region in area.regions:
                if region.type == "WINDOW" and (anywhere or under(region)):
                    xy = (event.mouse_x - region.x, event.mouse_y - region.y)
                    rv3d = area.spaces.active.region_3d
                    o = view3d_utils.region_2d_to_origin_3d(region, rv3d, xy)
                    d = view3d_utils.region_2d_to_vector_3d(region, rv3d, xy)
                    return o, d, (event.mouse_x, event.mouse_y)
        return None

    def modal(self, context, event):
        try:
            if self.dragging:
                return self._drag(context, event)
            if event.value != "PRESS":
                return {"PASS_THROUGH"}
            if event.type == "ESC":
                if game.S.tool == "move" and game.S.selected:
                    game.S.selected = None
                    game.set_tool("move")  # redraws the highlight
                    return {"RUNNING_MODAL"}
                return self.finish(context)
            shift_ok = game.S.tool == "move"  # Shift+drag turns / tips the object
            if event.type == "LEFTMOUSE" and not (
                event.alt or event.ctrl or (event.shift and not shift_ok)
            ):
                return self._click(context, event)
            return self._key(context, event)
        except engine.EngineError as e:
            self.report({"ERROR"}, str(e))
            if self.dragging:
                self.dragging = False
                game.drag_abort()
            return {"RUNNING_MODAL"}
        finally:
            _redraw(context)

    def _click(self, context, event):
        sc = context.scene
        ray = self.ray(context, event)
        if ray is None:
            return {"PASS_THROUGH"}  # a click on the sidebar or another editor
        _stop(context)
        if game.S.tool == "move":
            self.dragging = game.drag_begin(*ray)
            return {"RUNNING_MODAL"}
        if game.S.mode != "aim":
            game.set_seed(sc.boom_seed)
            game.reset()
        hit = game.pick(
            ray[0], ray[1], inside=sc.boom_inside, ctype=sc.boom_type, yld=sc.boom_yield
        )
        if isinstance(hit, tuple):
            game.remove_charge(hit[1])
        elif hit:
            _report(self, game.place(hit))
        return {"RUNNING_MODAL"}

    def _drag(self, context, event):
        if event.type == "MOUSEMOVE":
            ray = self.ray(context, event, anywhere=True)
            if ray:
                game.drag_update(*ray, event.shift, camera_right(context))
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.dragging = False
            _report(self, game.drag_finish(True))
        elif event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.dragging = False
            game.drag_finish(False)
        return {"RUNNING_MODAL"}  # nothing else while an object hangs on the pointer

    def _key(self, context, event):
        sc = context.scene

        def call(fn):
            _stop(context)
            return fn(self, context)

        move = game.S.tool == "move"
        keys = {
            "SPACE": lambda: call(_detonate) if game.S.mode == "aim" else call(_again),
            "R": lambda: call(_again) if game.S.mode == "done" else None,
            "N": lambda: call(_new_seed),
            "BACK_SPACE": lambda: call(_reset),
            "DEL": lambda: game.remove_object() if move else game.clear_charges(),
            "C": lambda: self._tool(context, "charge"),
            "M": lambda: self._tool(context, "move"),
        }
        if not move:
            keys |= {
                "I": lambda: setattr(sc, "boom_inside", not sc.boom_inside),
                "T": lambda: setattr(
                    sc, "boom_type", "shaped" if sc.boom_type == "blast" else "blast"
                ),
                "LEFT_BRACKET": lambda: self._yield(sc, -1, event.shift),
                "RIGHT_BRACKET": lambda: self._yield(sc, 1, event.shift),
            }
        if event.type == "Z" and event.ctrl and not event.shift:
            _report(self, call(_undo))
        elif event.type in keys and not event.ctrl and not event.alt:
            _report(self, keys[event.type]())
        else:
            return {"PASS_THROUGH"}  # navigation and everything else stays Blender's
        return {"RUNNING_MODAL"}

    def _tool(self, context, tool):
        context.scene.boom_tool = tool  # its update calls game.set_tool
        self._status(context)

    @staticmethod
    def _yield(sc, sign, big):
        top = game.RULES["max_yield"]
        sc.boom_yield = min(
            top,
            max(
                YIELD_STEP,
                round(sc.boom_yield + sign * YIELD_STEP * (5 if big else 1), 2),
            ),
        )


# ---------------------------------------------------------------- panels
class BOOM_PT_panel(bpy.types.Panel):
    bl_label, bl_idname = "Boom", "BOOM_PT_panel"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "Boom"

    def draw(self, context):
        sc, S, lay = context.scene, game.S, self.layout
        col = lay.column(align=True)
        col.prop(sc, "boom_asset")
        col.prop(sc, "boom_inner")
        col.operator("boom.open", icon="FILE_NEW")
        if S.mode == "empty":
            return
        lay.row(align=True).prop(sc, "boom_tool", expand=True)
        lay.operator("boom.play", icon="PLAY")
        box = lay.box()
        if S.tool == "charge":
            self._charges(sc, S, box)
        else:
            self._move(sc, S, box)
        col = lay.column(align=True)
        col.prop(sc, "boom_seed")
        row = col.row(align=True)
        row.scale_y = 1.4
        row.operator("boom.detonate", icon="LIGHT_SUN")
        row = col.row(align=True)
        row.operator("boom.again", icon="FILE_REFRESH")
        row.operator("boom.new_seed", icon="MOD_NOISE")
        row.operator("boom.reset", icon="CANCEL")
        if S.report:
            box = lay.box()
            for line in S.report:
                box.label(text=line)

    @staticmethod
    def _charges(sc, S, box):
        box.label(
            text=f"Charges {len(S.charges)} / {game.RULES['max_charges']}  ·  yield ≤ {game.RULES['max_yield']}"
        )
        box.row(align=True).prop(sc, "boom_type", expand=True)
        box.prop(sc, "boom_yield")
        box.prop(sc, "boom_inside")
        for i, c in enumerate(S.charges):
            where = " (inside)" if c.get("inside") else ""
            box.label(
                text=f"{i + 1}. {c['type']} {c['yield']:.2f} on {c['object']}/{c['chunk']}{where}"
            )
        row = box.row(align=True)
        row.operator("boom.undo", text="Undo charge", icon="LOOP_BACK")
        row.operator("boom.clear", icon="TRASH")

    @staticmethod
    def _move(sc, S, box):
        n = len(S.spec["objects"])
        box.label(
            text=f"Selected: {S.selected or '(click an object)'}  ·  objects {n} / {game.MAX_OBJECTS}"
        )
        row = box.row(align=True)
        row.operator("boom.flip")
        row.operator("boom.turn")
        row.operator("boom.reset_pose")
        row = box.row(align=True)
        for to in ("floor", "ceiling", "wall"):
            row.operator("boom.mount", text=to.capitalize()).to = to
        row = box.row(align=True)
        row.operator("boom.remove_object", icon="X")
        row.operator("boom.undo_move", icon="LOOP_BACK")
        row = box.row(align=True)
        row.prop(sc, "boom_asset", text="")
        row.operator("boom.add_object", icon="ADD")


class BOOM_PT_library(bpy.types.Panel):
    bl_label, bl_idname = "Library", "BOOM_PT_library"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "Boom"

    def draw(self, context):
        sc, lay = context.scene, self.layout
        lay.prop(sc, "boom_lib_query", icon="VIEWZOOM")
        found = library.query(
            game.S.root,
            sc.boom_lib_query,
            library.PAGE,
            sc.boom_lib_page * library.PAGE,
        )
        if (
            found and found[0] and not found[1]
        ):  # past the end (the catalog shrank): show the last page
            last = -(-found[0] // library.PAGE) - 1
            found = library.query(
                game.S.root, sc.boom_lib_query, library.PAGE, last * library.PAGE
            )
        if found is None:
            lay.label(text="The catalog was never synced.")
        else:
            self._rows(lay, sc, *found)
        lay.operator("boom.lib_sync", icon="FILE_REFRESH")
        for j in jobs().jobs()[-4:]:
            pct = (
                f" {j['percent']}%"
                if j["percent"] is not None and j["state"] not in library.ENDED
                else ""
            )
            what = f"{j['kind']} {j['name'] or ''}".strip()
            icon = {"error": "ERROR", "done": "CHECKMARK"}.get(j["state"], "SORTTIME")
            lay.label(
                text=f"{what}: {j['state']}{pct} {j['message'] or ''}".strip(),
                icon=icon,
            )

    @staticmethod
    def _rows(lay, sc, total, rows):
        pages = max(1, -(-total // library.PAGE))
        for r in rows:
            ready = r["local"] == library.READY
            split = lay.split(
                factor=0.66, align=True
            )  # the name gets the room: they are long
            split.label(text=r["name"], icon="CHECKMARK" if ready else "BLANK1")
            row = split.row(align=True)
            row.label(text=library.human(r["download_bytes"]))
            if ready:
                sub = row.row(align=True)
                sub.enabled = game.S.mode != "empty"
                sub.operator("boom.add_object", text="", icon="ADD").name = r["name"]
            else:
                row.operator("boom.lib_download", text="", icon="IMPORT").name = r[
                    "name"
                ]
            if r["local"] != library.ABSENT:
                row.operator("boom.lib_delete", text="", icon="TRASH").name = r["name"]
        row = lay.row(align=True)
        row.operator("boom.lib_page", text="", icon="TRIA_LEFT").delta = -1
        row.label(
            text=f"{total} assets · page {min(sc.boom_lib_page, pages - 1) + 1} / {pages}"
        )
        row.operator("boom.lib_page", text="", icon="TRIA_RIGHT").delta = 1


CLASSES = [*OPS, BOOM_OT_play, BOOM_PT_panel, BOOM_PT_library]


def register():
    for name, prop in PROPS.items():
        setattr(bpy.types.Scene, name, prop)
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    if bpy.app.timers.is_registered(_poll_jobs):
        bpy.app.timers.unregister(_poll_jobs)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    for name in PROPS:
        delattr(bpy.types.Scene, name)
    if game.S.session:
        game.S.session.close()
