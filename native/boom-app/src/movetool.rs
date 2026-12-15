//! The Move tool (move.js, floor only): select an object, drag it over the floor (onto another object to stack it),
//! Shift+drag to turn / tip it, and the Flip, Turn, Reset pose, Remove and Add actions. Dragging only previews (the
//! bodies are drawn moved); on release the new pose goes into the scene and the scene is rebuilt, so the object settles
//! again from there. `Mover::plan` decides where a move puts things, and the preview shows exactly its result.
use super::{Game, Mode, Tool, CLICK_PX};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use boom_core::asset::Asset;
use boom_core::moves::{stable_orientation, Move, Wall, centre_of, half_of, next_id, orientation, Frame, Mover, MAX_OBJECTS};
use boom_core::sim::{Charge, Mount, Object, Pose3, Sim};
use boom_core::{Rotation, Vector};

const ROT_RAD_PER_PX: f32 = 0.01;
const HISTORY: usize = 30;
const HOVER_EVERY: f64 = 0.1; // seconds between "is the pointer over an object" picks

/// Work that takes long enough to freeze the window (settling the scene, loading one): it is queued, the window shows
/// `label` for a frame or two, and then it runs (`Game::flush`).
pub struct Pending {
    pub label: &'static str,
    shown: bool,
    work: Work,
}

enum Work {
    /// Rebuild the scene; `undo` puts the scene back if that fails.
    Rebuild(Box<dyn FnOnce(&mut Game) + Send + Sync>, bool),
    Open(std::path::PathBuf),
}

/// The scene's objects and charges before a change (Undo in the Move tool).
#[derive(Clone)]
pub struct Snapshot {
    objects: Vec<Object>,
    charges: Vec<Charge>,
}

/// A drag in progress.
pub struct Drag {
    object: String,
    from: Vec2,
    moved: bool,
    plane_y: f32,
    start: Option<Vec3>,
    frame: Frame,
    plan: Option<Move>,
    /// A wall-hung object: its wall and where it was grabbed, in the wall's own axes (across, up).
    wall: Option<(Wall, f32, f32)>,
}

impl Drag {
    pub fn moved(&self) -> bool {
        self.moved
    }
}

/// How to draw the dragged object: every body turned by `dt` about `old_centre` and moved to `new_centre`.
#[derive(Clone, Copy)]
pub struct Preview {
    pub object: usize,
    pub dt: Quat,
    pub old_centre: Vec3,
    pub new_centre: Vec3,
    /// Half extents of the box it will occupy, and whether it lands on another object.
    pub half: Vec3,
    pub stacking: bool,
}

fn v3(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

impl Game {
    fn mover(&self) -> Mover<'_> {
        Mover { sim: &self.sim, scene: &self.scene, assets: &self.assets }
    }

    pub fn object_index(&self, id: &str) -> Option<usize> {
        self.sim.objects.iter().position(|o| o.0 == id)
    }

    /// Rebuild the world from `self.scene` (poses, objects), keeping the seed and the charges that still have an object.
    /// On failure nothing changes.
    pub fn rebuild_scene(&mut self) -> Result<(), String> {
        let mut assets = std::mem::take(&mut self.assets);
        let loaded: Result<(), String> = self.scene.objects.iter().try_for_each(|o| {
            if !assets.contains_key(&o.asset) {
                assets.insert(o.asset.clone(), Asset::load(&self.data.join(&o.asset))?);
            }
            Ok(())
        });
        self.assets = assets;
        loaded?;
        self.scene.seed = self.sim.seed();
        let t = std::time::Instant::now();
        let at_rest = self.at_rest();
        self.needs_settle = false;
        let settled = if at_rest { Sim::new_at_rest(&self.scene, &self.assets) } else { Sim::new(&self.scene, &self.assets) };
        info!("rebuilt: settled in {} steps, {:.0} ms", settled.settle_steps, t.elapsed().as_secs_f64() * 1e3);
        self.sim = settled.snapshot();
        self.settled = settled;
        self.normalise();
        let ids: Vec<String> = self.scene.objects.iter().map(|o| o.id.clone()).collect();
        self.charges.retain(|c| ids.contains(&c.object));
        self.mode = Mode::Aim;
        self.replay = None;
        self.rebuild = true;
        self.drag = None;
        self.preview.clear();
        self.hover = None;
        if self.selected.as_ref().is_none_or(|s| !ids.contains(s)) {
            self.selected = (ids.len() == 1).then(|| ids[0].clone());
        }
        Ok(())
    }

    /// Switch the colliders hidden inside their body on or off, and rebuild the scene as it rests.
    pub fn toggle_inner_colliders(&mut self) {
        self.scene.skip_covered = !self.scene.skip_covered;
        match self.rebuild_scene() {
            Ok(()) => {
                self.note = if self.scene.skip_covered {
                    format!("Inner colliders off: {} hidden colliders skipped (faster; explosions come out slightly differently).", self.sim.covered_colliders())
                } else {
                    "Inner colliders on: every collider takes part in contacts.".into()
                };
            }
            Err(e) => {
                self.scene.skip_covered = !self.scene.skip_covered;
                self.note = e;
            }
        }
    }

    /// Whether a rebuild can skip settling: the scene holds the poses its objects rest in, and nothing is dropped.
    fn at_rest(&self) -> bool {
        !self.needs_settle
    }

    /// Write the poses the objects rest in into the scene, so that rebuilding it later needs no settling.
    pub fn normalise(&mut self) {
        let poses = self.mover().rest_poses();
        for (o, p) in self.scene.objects.iter_mut().zip(poses) {
            o.pose = p;
        }
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot { objects: self.scene.objects.clone(), charges: self.charges.clone() }
    }

    fn restore(&mut self, s: Snapshot) {
        self.scene.objects = s.objects;
        self.charges = s.charges;
    }

    /// Queue a rebuild of the scene from `self.scene`; `undo` runs if it fails (the old world is still shown).
    /// `pushed`: a history entry was pushed for this change (it goes again on failure).
    fn request_rebuild(&mut self, label: &'static str, undo: Snapshot, pushed: bool) {
        self.dirty = true;
        self.pending = Some(Pending { label, shown: false, work: Work::Rebuild(Box::new(move |g| { g.restore(undo); }), pushed) });
        if self.at_rest() {
            self.flush(); // everything stands on the floor where it rests: no settling to wait for
        }
    }

    /// Queue loading another scene file.
    pub fn request_open(&mut self, path: std::path::PathBuf) {
        self.pending = Some(Pending { label: "Loading the scene...", shown: false, work: Work::Open(path) });
    }

    /// Whether queued work has been on screen for a frame (so it may run now).
    pub fn pending_ready(&mut self) -> bool {
        match &mut self.pending {
            Some(p) if !p.shown => { p.shown = true; false }
            Some(_) => true,
            None => false,
        }
    }

    /// Run the queued work now.
    pub fn flush(&mut self) {
        let Some(p) = self.pending.take() else { return };
        match p.work {
            Work::Open(path) => *self = Game::open(self.data.clone(), path),
            Work::Rebuild(undo, pushed) => match self.rebuild_scene() {
                Ok(()) => self.note.clear(),
                Err(e) => { undo(self); if pushed { self.history.pop(); } self.note = e; }
            },
        }
    }

    fn push_history(&mut self) {
        let s = self.snapshot();
        self.history.push(s);
        if self.history.len() > HISTORY {
            self.history.remove(0);
        }
    }

    /// Put object `id` at `pose` (the others as `Mover::apply` says) and let everything settle.
    fn commit(&mut self, id: &str, mv: Move) {
        self.commit_with(id, mv, false);
    }

    /// `commit`; `settle`: the object may fall (it is put down upright), so the rebuild must settle.
    fn commit_with(&mut self, id: &str, mv: Move, settle: bool) {
        if self.object_index(id).is_none() {
            return;
        }
        let poses = self.mover().apply_move(&mv);
        self.needs_settle = settle || mv.drops;
        let before = self.snapshot();
        self.push_history();
        for (o, p) in self.scene.objects.iter_mut().zip(poses) {
            o.pose = p;
        }
        self.selected = Some(id.to_string());
        self.request_rebuild("Settling...", before, true);
    }

    /// Undo the last Move tool change (move, turn, flip, reset, add, remove).
    pub fn undo_move(&mut self) {
        let Some(prev) = self.history.pop() else { return };
        let now = self.snapshot();
        self.restore(prev);
        self.request_rebuild("Settling...", now, false);
    }

    /// Bounding-box centre of object `oi` as it rests (the self-test reads it).
    pub fn mover_centre(&self, oi: usize) -> [f32; 3] {
        let c = self.mover().frame_of(oi).centre;
        [c.x, c.y, c.z]
    }

    /// Selected object index (the only object counts as selected).
    pub fn selection(&self) -> Option<(String, usize)> {
        let id = self.selected.clone().or_else(|| (self.scene.objects.len() == 1).then(|| self.scene.objects[0].id.clone()))?;
        let oi = self.object_index(&id)?;
        Some((id, oi))
    }

    /// Turn the selected object by `d` about its centre.
    pub fn turn_by(&mut self, d: Rotation) {
        let Some((id, oi)) = self.selection() else { return };
        let mv = { let m = self.mover(); m.plan_stack(oi, d, m.frame_of(oi).centre, None) };
        self.commit(&id, mv);
    }

    pub fn flip(&mut self) {
        let Some((_, oi)) = self.selection() else { return };
        if self.scene.objects[oi].pose.mount == Some(Mount::Wall) {
            self.turn_by(Rotation::from_axis_angle(Vector::Y, std::f32::consts::PI)); // the other side faces the room
            return;
        }
        let r = self.cam_right;
        self.turn_by(Rotation::from_axis_angle(Vector::new(r.x, 0.0, r.z).normalize_or(Vector::X), std::f32::consts::FRAC_PI_2));
    }

    pub fn turn(&mut self) {
        let Some((_, oi)) = self.selection() else { return };
        let axis = self.mover().turn_axis(oi);
        self.turn_by(Rotation::from_axis_angle(axis, std::f32::consts::FRAC_PI_2));
    }

    /// Slide the selected object by (dx, dz) metres.
    pub fn move_by(&mut self, dx: f32, dz: f32) {
        let Some((id, oi)) = self.selection() else { return };
        let mv = { let m = self.mover(); m.plan_stack(oi, Rotation::IDENTITY, m.frame_of(oi).centre + Vector::new(dx, 0.0, dz), None) };
        self.commit(&id, mv);
    }

    pub fn reset_pose(&mut self) {
        let Some((id, oi)) = self.selection() else { return };
        let Some(initial) = self.initial.get(&id).cloned() else { return };
        let pose = if initial.mount.is_some() {
            self.mover().landed(oi, initial)
        } else {
            let m = self.mover();
            let q = stable_orientation(&self.assets[&self.sim.objects[oi].1].physics.bbox, orientation(&initial));
            m.landed(oi, boom_core::moves::pose_at(initial.pos, q))
        };
        let settle = (pose.mount.is_none() && pose.pos[1] > 0.0) || !self.mover().riders_of(oi).is_empty();
        self.commit_with(&id, Move { poses: vec![(oi, pose)], drops: false }, settle);
    }

    /// Hang the selected object from the ceiling or on the nearest wall, or put it back on the floor.
    pub fn mount_selected(&mut self, to: Option<Mount>) {
        let Some((id, oi)) = self.selection() else { return };
        if self.scene.objects[oi].pose.mount == to {
            return;
        }
        match self.mover().mounted_pose(oi, to) {
            Ok(pose) => {
                // back on the floor an upright object may fall over; what lay on it stays behind and drops
                let settle = to.is_none() || !self.mover().riders_of(oi).is_empty();
                self.commit_with(&id, Move { poses: vec![(oi, pose)], drops: false }, settle);
            }
            Err(e) => self.note = e,
        }
    }

    /// Take the selected object and its charges out of the scene.
    pub fn remove_selected(&mut self) {
        let Some((id, oi)) = self.selection() else { return };
        self.needs_settle = !self.mover().riders_of(oi).is_empty(); // what lay on it falls
        let before = self.snapshot();
        self.push_history();
        self.scene.objects.retain(|o| o.id != id);
        self.charges.retain(|c| c.object != id);
        self.initial.remove(&id);
        self.selected = None;
        self.request_rebuild("Settling...", before, true);
        self.note = format!("Removed {id} (Ctrl+Z brings it back).");
    }

    /// Add an instance of downloaded asset `asset` on the free floor nearest the room's centre; the rebuild is queued.
    pub fn add_object(&mut self, asset: &str) -> Result<String, String> {
        if self.pending.is_some() || self.mode == Mode::Live {
            return Err("Wait for the explosion (or the current work) to end first.".into());
        }
        if self.mode == Mode::Done {
            self.reset();
        }
        if self.scene.objects.len() >= MAX_OBJECTS {
            return Err(format!("At most {MAX_OBJECTS} objects in a scene."));
        }
        if !self.assets.contains_key(asset) {
            let a = Asset::load(&self.data.join(asset))?;
            self.assets.insert(asset.to_string(), a);
        }
        let pos = self.mover().free_spot(&self.assets[asset].physics.bbox).ok_or_else(|| format!("No free floor space left in the room for {asset}."))?;
        let id = next_id(&self.scene);
        let pose = Pose3 { pos, mount: None, yaw: 0.0, rot: None };
        let before = self.snapshot();
        self.push_history();
        self.scene.objects.push(Object { id: id.clone(), asset: asset.to_string(), pose: pose.clone() });
        self.initial.insert(id.clone(), pose);
        self.selected = Some(id.clone());
        self.refocus = true;
        self.needs_settle = true; // the new object drops
        self.request_rebuild("Settling...", before, true);
        Ok(id)
    }

    /// What dragging object `drag.object` does now, for the cursor at `cursor`: the pose and its preview.
    fn drag_plan(&self, d: &Drag, cursor: Vec2, ray: ([f32; 3], [f32; 3]), shift: bool) -> Option<(Move, Vec<Preview>)> {
        let oi = self.object_index(&d.object)?;
        let m = self.mover();
        let delta = cursor - d.from;
        let (mut dq, mut target, mut wall) = (Rotation::IDENTITY, d.frame.centre, d.wall.map(|w| w.0));
        let hung = self.scene.objects[oi].pose.mount.is_some();
        if shift {
            // turn about the vertical axis (a hung object: its wall's normal); on the floor vertical motion also tips
            // about the camera's right axis
            dq = Rotation::from_axis_angle(m.turn_axis(oi), delta.x * ROT_RAD_PER_PX);
            if !hung {
                let r = self.cam_right;
                dq *= Rotation::from_axis_angle(Vector::new(r.x, 0.0, r.z).normalize_or(Vector::X), delta.y * ROT_RAD_PER_PX);
            }
        } else if let Some((w, u, up)) = d.wall {
            // the grabbed point stays under the pointer, in the wall's own axes
            if let Some((hw, p)) = m.wall_hit(Vector::from_array(ray.0), Vector::from_array(ray.1), w) {
                wall = Some(hw);
                target = p + hw.right() * u;
                target.y = p.y + up;
            }
        } else if let Some(p) = plane_point(ray, d.plane_y)
            && let Some(s) = d.start {
                let o = p - s;
                target += Vector::new(o.x, 0.0, o.z);
            }
        let tipping = shift && !hung && delta.y != 0.0;
        let mv = m.plan_stack(oi, dq, target, wall);
        let previews = mv.poses.iter().map(|(k, pose)| {
            let from = m.frame_of(*k);
            let bbox = &self.assets[&self.sim.objects[*k].1].physics.bbox;
            let (mut q, mut centre) = (orientation(pose), v3(centre_of(bbox, pose)));
            if *k == oi && tipping {
                // while dragging, show the tilt as asked; release still snaps to the nearest stable face
                q = (dq * from.q).normalize();
                centre.y = centre.y.max(half_of(bbox, q)[1]);
            }
            let dt = q * from.q.inverse();
            Preview { object: *k, dt: Quat::from_xyzw(dt.x, dt.y, dt.z, dt.w), old_centre: v3(from.centre), new_centre: centre,
                half: Vec3::from_array(half_of(bbox, q)), stacking: pose.pos[1] > 0.0 && pose.mount.is_none() }
        }).collect();
        Some((mv, previews))
    }
}

/// Where the ray crosses the horizontal plane at height `y`.
fn plane_point((o, d): ([f32; 3], [f32; 3]), y: f32) -> Option<Vec3> {
    if d[1].abs() < 1e-6 {
        return None;
    }
    let t = (y - o[1]) / d[1];
    (t > 0.0).then(|| Vec3::from_array(o) + Vec3::from_array(d) * t)
}

/// Mouse handling of the Move tool: press on an object grabs (and selects) it, moving past CLICK_PX starts the drag,
/// release builds the previewed pose; a click on empty floor deselects. The camera leaves a drag that started on an
/// object alone (see `orbit`). Also tells `cursor_icon` whether the pointer is over an object.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
pub fn move_tool(mut game: ResMut<Game>, lib: Res<super::libui::Library>, buttons: Res<ButtonInput<MouseButton>>, keys: Res<ButtonInput<KeyCode>>,
    windows: Query<&Window, With<PrimaryWindow>>, cam: Query<(&Camera, &GlobalTransform), With<Camera3d>>, ui: Query<&Interaction>,
    time: Res<Time>, mut empty_press: Local<Option<Vec2>>, mut hover_at: Local<f64>) {
    let (Ok(window), Ok((camera, t))) = (windows.single(), cam.single()) else { return };
    let cursor = window.cursor_position();
    let ray = |c: Vec2| camera.viewport_to_world(t, c).ok().map(|r| (r.origin.to_array(), r.direction.as_vec3().to_array()));
    if game.tool != Tool::Move || game.mode != Mode::Aim || lib.open || game.pending.is_some() {
        game.drag = None;
        game.preview.clear();
        game.hover_obj = false;
        return;
    }
    if keys.just_pressed(KeyCode::Escape) {
        game.selected = None;
    }
    let over_ui = ui.iter().any(|i| *i != Interaction::None);
    if buttons.just_pressed(MouseButton::Left) && !over_ui && game.drag.is_none()
        && let Some((c, (o, d))) = cursor.zip(cursor.and_then(ray)) {
            if let Some(hit) = game.sim.pick(o, d) {
                if let Some(oi) = game.object_index(&hit.object) {
                    let frame = game.mover().frame_of(oi);
                    let start = plane_point((o, d), hit.world[1]);
                    game.selected = Some(hit.object.clone());
                    let wall = (game.scene.objects[oi].pose.mount == Some(Mount::Wall)).then(|| {
                        let m = game.mover();
                        let w = m.wall_of(frame.centre);
                        let at = m.wall_hit(Vector::from_array(o), Vector::from_array(d), w).map_or(Vector::from_array(hit.world), |h| h.1);
                        let off = frame.centre - at;
                        (w, off.dot(w.right()), off.y)
                    });
                    game.drag = Some(Drag { object: hit.object, from: c, moved: false, plane_y: hit.world[1], start, frame, plan: None, wall });
                }
            } else {
                *empty_press = Some(c);
            }
        }
    // hover: is the pointer over an object (cursor icon)? Raycasting the big assets is slow: look a few times a second
    let now = time.elapsed_secs_f64();
    if game.drag.is_none() && !over_ui && !buttons.pressed(MouseButton::Left) {
        if now - *hover_at >= HOVER_EVERY {
            *hover_at = now;
            game.hover_obj = cursor.and_then(ray).is_some_and(|(o, d)| game.sim.pick(o, d).is_some());
        }
    } else if over_ui {
        game.hover_obj = false;
    }
    let Some(mut d) = game.drag.take() else {
        if !buttons.pressed(MouseButton::Left)
            && let (Some(from), Some(c)) = (empty_press.take(), cursor)
                && from.distance(c) <= CLICK_PX {
                    game.selected = None;
                }
        return;
    };
    if buttons.pressed(MouseButton::Left) {
        if let Some((c, r)) = cursor.zip(cursor.and_then(ray))
            && (d.moved || c.distance(d.from) > CLICK_PX) {
                d.moved = true;
                let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
                if let Some((mv, previews)) = game.drag_plan(&d, c, r, shift) {
                    d.plan = Some(mv);
                    game.preview = previews;
                }
            }
        game.drag = Some(d);
    } else {
        game.preview.clear();
        if let (true, Some(mv)) = (d.moved, d.plan.take()) {
            game.commit(&d.object, mv);
        }
    }
}
