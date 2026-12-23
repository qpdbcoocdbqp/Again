"""Blender UI of the game: a "Boom" tab in the 3D view's sidebar, its operators, and the Aim tool (a modal operator:
left click places a charge, the game's keys work while it runs). Everything it does goes through game.py."""

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty
from bpy_extras import view3d_utils

from . import engine, game

_items: dict[
    str, list
] = {}  # EnumProperty item callbacks must keep their lists alive (Blender reads raw strings)
_levels: list[dict] | None = None
YIELD_STEP = 0.05
SANDBOX_ID = "sandbox"  # Blender refuses an empty enum identifier
KEYS = (
    "Click: place / remove charge · Space detonate · R again · N new seed · Backspace reset · Ctrl+Z undo · "
    "Del clear · I inside · T blast/shaped · [ ] yield · Esc stop"
)


def levels() -> list[dict]:
    global _levels
    if _levels is None:
        _levels = engine.levels(game.S.root)
    return _levels


def _asset_items(self, context):
    _items["assets"] = [(a, a, "") for a in engine.ready_assets(game.S.root)] or [
        ("", "(no prepared asset)", "")
    ]
    return _items["assets"]


def _level_items(self, context):
    try:
        lv = levels()
    except engine.EngineError as e:
        lv = []
        print(f"boom: {e}")
    _items["levels"] = [(SANDBOX_ID, "Sandbox", "Free play with one object")] + [
        (l["id"], f"{i + 1}. {l['title']}", l["text"]) for i, l in enumerate(lv)
    ]
    return _items["levels"]


PROPS = {
    "boom_asset": EnumProperty(
        name="Object",
        items=_asset_items,
        description="Asset for the sandbox (data/<asset>/boom)",
    ),
    "boom_level": EnumProperty(name="Level", items=_level_items),
    "boom_type": EnumProperty(
        name="Charge",
        items=[
            ("blast", "Blast", "Pushes in every direction"),
            ("shaped", "Shaped", "Drives the blast along a 30° cone into the surface"),
        ],
    ),
    "boom_yield": FloatProperty(
        name="Yield", default=1.0, min=YIELD_STEP, max=5.0, step=5, precision=2
    ),
    "boom_inside": BoolProperty(
        name="Inside", description="Place the charge inside the object (I)"
    ),
    "boom_seed": IntProperty(name="Seed", default=42, min=0),
    "boom_inner": BoolProperty(
        name="Inner colliders",
        default=True,
        description="Colliders hidden inside their body take part in contacts (slower, K in the web game)",
    ),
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


class BOOM_OT_open(bpy.types.Operator):
    bl_idname, bl_label = "boom.open", "Open"
    bl_description = "Build the level (or the sandbox object) and let it settle"

    def execute(self, context):
        sc = context.scene
        _stop(context)
        try:
            lv = next((l for l in levels() if l["id"] == sc.boom_level), None)
            if lv:
                spec = {**lv["scene"], "skip_covered": not sc.boom_inner}
                game.open_scene(spec, lv)
                sc.boom_seed = lv["scene"]["seed"]
                sc.boom_yield = min(sc.boom_yield, lv["max_yield"])
            else:
                if not sc.boom_asset:
                    raise engine.EngineError(
                        "no prepared asset: run python -m app.boom.prepare <asset>"
                    )
                game.open_scene(
                    {
                        "seed": sc.boom_seed,
                        "skip_covered": not sc.boom_inner,
                        "objects": [
                            {
                                "id": "obj1",
                                "asset": sc.boom_asset,
                                "pose": {"pos": [0, 0, 0], "yaw": 0},
                            }
                        ],
                    }
                )
        except engine.EngineError as e:
            _report(self, str(e), "ERROR")
            return {"CANCELLED"}
        frame_views(context.screen)
        return {"FINISHED"}


def frame_views(screen):
    """Point every 3D view of `screen` at the scene from the game camera's angle (the default view is a speck)."""
    if screen is None or game.S.view is None:
        return
    target, eye = game.S.view
    for area in screen.areas:
        if area.type == "VIEW_3D":
            rv3d = area.spaces.active.region_3d
            rv3d.view_perspective = "PERSP"
            rv3d.view_location = target
            rv3d.view_rotation = (target - eye).to_track_quat("-Z", "Y")
            rv3d.view_distance = (eye - target).length
            area.tag_redraw()


def _simple(idname, label, fn, description, needs=("aim", "done")):
    def execute(self, context):
        if game.S.mode not in needs:
            self.report({"WARNING"}, "Open a level or the sandbox first.")
            return {"CANCELLED"}
        try:
            msg = fn(context)
        except engine.EngineError as e:
            _report(self, str(e), "ERROR")
            return {"CANCELLED"}
        _report(self, msg)
        return {"CANCELLED"} if msg else {"FINISHED"}

    return type(
        f"BOOM_OT_{idname}",
        (bpy.types.Operator,),
        {
            "bl_idname": f"boom.{idname}",
            "bl_label": label,
            "bl_description": description,
            "execute": execute,
        },
    )


def _detonate(context):
    _stop(context)
    if game.S.mode == "aim":
        game.set_seed(context.scene.boom_seed)  # the Seed field as it is now
    err = game.detonate()
    if not err:
        _play(context)
    return err


def _again(context):
    _stop(context)
    game.again()
    _play(context)


def _new_seed(context):
    _stop(context)
    err = game.new_seed()
    context.scene.boom_seed = game.S.spec["seed"]
    if not err:
        _play(context)
    return err


def _reset(context):
    _stop(context)
    game.set_seed(context.scene.boom_seed)
    game.reset()


def _undo(context):
    if game.S.mode == "aim" and game.S.charges:
        game.remove_charge(len(game.S.charges) - 1)


OPS = [
    _simple("detonate", "Detonate", _detonate, "Fire every charge (Space)"),
    _simple("again", "Again", _again, "Replay the same explosion (R)", ("done",)),
    _simple(
        "new_seed",
        "New seed",
        _new_seed,
        "Same charges, the next seed: a different break (N)",
    ),
    _simple(
        "reset", "Reset", _reset, "Back to the settled scene, charges kept (Backspace)"
    ),
    _simple("undo", "Undo charge", _undo, "Remove the last charge (Ctrl+Z)"),
    _simple(
        "clear",
        "Clear charges",
        lambda c: game.clear_charges(),
        "Remove every charge (Del)",
    ),
]


class BOOM_OT_aim(bpy.types.Operator):
    """Place charges by clicking the object; the game's keys work until Esc"""

    bl_idname, bl_label = "boom.aim", "Aim"

    def invoke(self, context, event):
        if game.S.mode == "empty":
            self.report({"WARNING"}, "Open a level or the sandbox first.")
            return {"CANCELLED"}
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set(KEYS)
        return {"RUNNING_MODAL"}

    def finish(self, context):
        context.workspace.status_text_set(None)
        return {"FINISHED"}

    def ray(self, context, event):
        """World ray under the mouse in the 3D view's main region (the operator may start from the sidebar)."""
        def under(r):
            return r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height

        for area in context.screen.areas:
            if area.type != "VIEW_3D":
                continue
            # with region overlap the main region also spans the sidebar and the toolbar: clicks there are theirs
            if any(r.type in {"UI", "TOOLS", "HEADER", "TOOL_HEADER"} and under(r) for r in area.regions):
                return None
            for region in area.regions:
                if region.type == "WINDOW" and under(region):
                    xy = (event.mouse_x - region.x, event.mouse_y - region.y)
                    rv3d = area.spaces.active.region_3d
                    return (
                        view3d_utils.region_2d_to_origin_3d(region, rv3d, xy),
                        view3d_utils.region_2d_to_vector_3d(region, rv3d, xy),
                    )
        return None

    def modal(self, context, event):
        sc, ev = context.scene, event
        if ev.value != "PRESS":
            return {"PASS_THROUGH"}
        if ev.type == "ESC":
            return self.finish(context)
        if ev.type == "LEFTMOUSE" and not (ev.alt or ev.ctrl or ev.shift):
            ray = self.ray(context, ev)
            if ray is None:
                return {"PASS_THROUGH"}  # a click on the sidebar or another editor
            if game.S.mode != "aim":
                _reset(context)
            hit = game.pick(
                *ray, inside=sc.boom_inside, ctype=sc.boom_type, yld=sc.boom_yield
            )
            if isinstance(hit, tuple):
                game.remove_charge(hit[1])
            elif hit:
                _report(self, game.place(hit))
            self._redraw(context)
            return {"RUNNING_MODAL"}
        keys = {
            "SPACE": lambda: (
                _detonate(context) if game.S.mode == "aim" else _again(context)
            ),
            "R": lambda: _again(context),
            "N": lambda: _new_seed(context),
            "BACK_SPACE": lambda: _reset(context),
            "DEL": lambda: game.clear_charges(),
            "I": lambda: setattr(sc, "boom_inside", not sc.boom_inside),
            "T": lambda: setattr(
                sc, "boom_type", "shaped" if sc.boom_type == "blast" else "blast"
            ),
            "LEFT_BRACKET": lambda: self._yield(sc, -1, ev.shift),
            "RIGHT_BRACKET": lambda: self._yield(sc, 1, ev.shift),
        }
        if ev.type == "Z" and ev.ctrl:
            _undo(context)
        elif ev.type in keys and not ev.ctrl and not ev.alt:
            try:
                _report(self, keys[ev.type]())
            except engine.EngineError as e:
                _report(self, str(e), "ERROR")
        else:
            return {"PASS_THROUGH"}  # navigation and everything else stays Blender's
        self._redraw(context)
        return {"RUNNING_MODAL"}

    @staticmethod
    def _yield(sc, sign, big):
        top = game.rules()["max_yield"]
        sc.boom_yield = min(
            top,
            max(
                YIELD_STEP,
                round(sc.boom_yield + sign * YIELD_STEP * (5 if big else 1), 2),
            ),
        )

    @staticmethod
    def _redraw(context):
        for area in context.screen.areas:
            area.tag_redraw()


class BOOM_PT_panel(bpy.types.Panel):
    bl_label, bl_idname = "Boom", "BOOM_PT_panel"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "Boom"

    def draw(self, context):
        sc, S, lay = context.scene, game.S, self.layout
        col = lay.column(align=True)
        col.prop(sc, "boom_level")
        if sc.boom_level == SANDBOX_ID:
            col.prop(sc, "boom_asset")
        col.prop(sc, "boom_inner")
        col.operator("boom.open", icon="FILE_REFRESH")
        if S.mode == "empty":
            return
        box = lay.box()
        r = game.rules()
        box.label(
            text=f"Charges {len(S.charges)} / {r['max_charges']}  ·  yield ≤ {r['max_yield']}"
        )
        row = box.row(align=True)
        row.prop(sc, "boom_type", expand=True)
        box.prop(sc, "boom_yield")
        box.prop(sc, "boom_inside")
        box.operator("boom.aim", icon="RESTRICT_SELECT_OFF", depress=False)
        for i, c in enumerate(S.charges):
            box.label(
                text=f"{i + 1}. {c['type']} {c['yield']:.2f} on {c['object']}/{c['chunk']}{' (inside)' if c.get('inside') else ''}"
            )
        row = box.row(align=True)
        row.operator("boom.undo", icon="LOOP_BACK")
        row.operator("boom.clear", icon="TRASH")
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


CLASSES = [BOOM_OT_open, BOOM_OT_aim, *OPS, BOOM_PT_panel]


def register():
    for name, prop in PROPS.items():
        setattr(bpy.types.Scene, name, prop)
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    for name in PROPS:
        delattr(bpy.types.Scene, name)
