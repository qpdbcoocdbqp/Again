//! Moving objects around (move.js, floor only): where a drag, Turn, Flip or Reset puts an object, and the free spot
//! for a new one. Pure functions of the settled `Sim` and the scene: the preview and the rebuild use the same `plan`.
use crate::asset::Asset;
use crate::sim::{Mount, Pose3, Scene, Sim};
use rapier3d::prelude::*;
use std::collections::HashMap;

const STABLE_RATIO: f32 = 1.25; // a face is stable when the height over it is at most this times its narrower side
const MOUNT_GAP: f32 = 0.002; // between a hung object and its wall / the ceiling
const WALL_HEIGHT: f32 = 1.5; // height of the centre of a newly wall-hung object
const LIFT: f32 = 0.002; // sim.rs builds an object this far above pose.pos[1]
const FLOOR_GAP: f32 = 0.02; // an object on the floor can be pushed this close to a wall
const STACK_GAP: f32 = 0.01; // an object put on another is dropped from this high
const SPOT_GAP: f32 = 0.3; // free space kept between objects and from the walls when adding one
const GRID: f32 = 0.25; // spacing of the candidate spots
pub const MAX_OBJECTS: usize = 8; // with the body budget, more objects leave too little for fragments
const DEFAULT_ROOM: ([f32; 2], f32) = ([12.0, 12.0], 4.0);

type Bbox = [[f32; 3]; 2];

/// The nearest orientation to `q` in which the object rests on a face of its bounding box without tipping over: the
/// face must be wide compared with the object's height there (a TV lies on its back, never on its edge). Tipping
/// an object is therefore a step to the next stable face, and the result needs no settling.
pub fn stable_orientation(bbox: &Bbox, q: Rotation) -> Rotation {
    snap(bbox, q).0
}

/// `stable_orientation` and which face (axis, sign) ends up down.
fn snap(bbox: &Bbox, q: Rotation) -> (Rotation, Option<(usize, i8)>) {
    let q = q.normalize();
    let e = [bbox[1][0] - bbox[0][0], bbox[1][1] - bbox[0][1], bbox[1][2] - bbox[0][2]];
    let mut best: Option<(f32, Vector, (usize, i8))> = None;
    for i in 0..3 {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        if e[i] > STABLE_RATIO * e[a].min(e[b]) {
            continue;
        }
        let mut axis = Vector::ZERO;
        axis[i] = 1.0;
        for s in [1.0, -1.0] {
            let down = q * (axis * s);
            if best.is_none_or(|(y, _, _)| down.y < y) {
                best = Some((down.y, down, (i, s as i8)));
            }
        }
    }
    match best {
        Some((_, down, face)) => ((Rotation::from_rotation_arc(down, -Vector::Y) * q).normalize(), Some(face)),
        None => (q, None), // no stable face (a ball, a thin pole standing up): leave it as asked
    }
}

/// Orientation and bounding-box centre of what the player sees (frame of the object's heaviest body).
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub q: Rotation,
    pub centre: Vector,
}

/// A world box.
#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub lo: Vector,
    pub hi: Vector,
}

impl Aabb {
    pub fn centre(&self) -> Vector {
        (self.lo + self.hi) / 2.0
    }
    fn overlaps_xz(&self, o: &Aabb) -> bool {
        self.lo.x < o.hi.x - 0.01 && o.lo.x < self.hi.x - 0.01 && self.lo.z < o.hi.z - 0.01 && o.lo.z < self.hi.z - 0.01
    }
}

pub fn orientation(p: &Pose3) -> Rotation {
    let q = Rotation::from_axis_angle(Vector::Y, p.yaw.to_radians());
    match p.rot {
        Some(r) => q * Rotation::from_xyzw(r[0], r[1], r[2], r[3]).normalize(),
        None => q,
    }
}

/// Half extents of `bbox` turned by `q`.
pub fn half_of(bbox: &Bbox, q: Rotation) -> [f32; 3] {
    let m = Mat3::from_quat(q);
    let h = [0, 1, 2].map(|k| (bbox[1][k] - bbox[0][k]) / 2.0);
    [0, 1, 2].map(|i| m.x_axis[i].abs() * h[0] + m.y_axis[i].abs() * h[1] + m.z_axis[i].abs() * h[2])
}

/// The twist of `q` about the vertical axis and the tilt that remains, as a pose at `pos`.
pub fn pose_at(pos: [f32; 3], q: Rotation) -> Pose3 {
    let n = q.normalize();
    let mut yaw = 2.0 * n.y.atan2(n.w);
    if yaw > std::f32::consts::PI {
        yaw -= 2.0 * std::f32::consts::PI;
    }
    let mut rot = (Rotation::from_axis_angle(Vector::Y, -yaw) * n).normalize();
    if rot.w < 0.0 {
        rot = Rotation::from_xyzw(-rot.x, -rot.y, -rot.z, -rot.w);
    }
    let tilt = (rot.x * rot.x + rot.y * rot.y + rot.z * rot.z).sqrt() > 1e-6;
    Pose3 { pos, mount: None, yaw: yaw.to_degrees(), rot: tilt.then(|| [rot.x, rot.y, rot.z, rot.w]) }
}

/// Bounding-box centre of an object built at `pose` (sim.rs add_object: pos is the footprint centre and the height of
/// the lowest point).
pub fn centre_of(bbox: &Bbox, pose: &Pose3) -> Vector {
    Vector::new(pose.pos[0], pose.pos[1] + LIFT + half_of(bbox, orientation(pose))[1], pose.pos[2])
}

/// One of the room's four walls: `axis` 0 (x) or 2 (z), `sign` the side of the room it is on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wall {
    pub axis: usize,
    pub sign: f32,
}

impl Wall {
    /// Points into the room.
    pub fn normal(&self) -> Vector {
        let mut n = Vector::ZERO;
        n[self.axis] = self.sign;
        n
    }

    /// To the right of someone in the room facing the wall.
    pub fn right(&self) -> Vector {
        self.normal().cross(Vector::Y)
    }
}

const WALLS: [Wall; 4] = [Wall { axis: 0, sign: 1.0 }, Wall { axis: 0, sign: -1.0 }, Wall { axis: 2, sign: 1.0 }, Wall { axis: 2, sign: -1.0 }];

/// What one move puts where: the moved object first, then the objects lying on it that come along.
#[derive(Debug, Clone)]
pub struct Move {
    pub poses: Vec<(usize, Pose3)>,
    /// Something is dropped (put on top of another object, or what lay on the moved one does not follow rigidly), so
    /// the rebuild has to settle.
    pub drops: bool,
}

/// A ray meeting a wall: distance along the ray, the wall, the point.
type Hit = (f32, Wall, Vector);

fn within(v: f32, m: f32) -> f32 {
    v.clamp(-m, m)
}

pub struct Mover<'a> {
    pub sim: &'a Sim,
    pub scene: &'a Scene,
    pub assets: &'a HashMap<String, Asset>,
}

impl Mover<'_> {
    fn room(&self) -> ([f32; 2], f32) {
        self.scene.room.as_ref().map_or(DEFAULT_ROOM, |r| (r.size_m, r.height_m))
    }

    fn bbox(&self, oi: usize) -> &Bbox {
        &self.assets[&self.sim.objects[oi].1].physics.bbox
    }

    pub fn index(&self, id: &str) -> Option<usize> {
        self.sim.objects.iter().position(|o| o.0 == id)
    }

    /// Frame of object `oi`: the heaviest body stands for it (the first body of the IV pole swivels freely).
    pub fn frame_of(&self, oi: usize) -> Frame {
        let w = self.sim.bodies.iter().filter(|w| w.alive && w.object == oi).max_by(|a, b| a.mass0.total_cmp(&b.mass0)).expect("object has a body");
        let pose = *self.sim.world.bodies[w.rb].position();
        let b = self.bbox(oi);
        let c = Vector::new((b[0][0] + b[1][0]) / 2.0, (b[0][1] + b[1][1]) / 2.0, (b[0][2] + b[1][2]) / 2.0);
        Frame { q: pose.rotation, centre: pose.transform_point(c) }
    }

    /// Box around the collision hulls of object `oi` as it rests now.
    pub fn world_box(&self, oi: usize) -> Aabb {
        let (mut lo, mut hi) = (Vector::splat(f32::INFINITY), Vector::splat(f32::NEG_INFINITY));
        for w in self.sim.bodies.iter().filter(|w| w.alive && w.object == oi) {
            for p in self.sim.hull_world(w) {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        Aabb { lo, hi }
    }

    /// Height object `oi`, put down centred at (x, z) with half footprint (hx, hz), rests at: on top of the highest
    /// other object its footprint overlaps, else the floor.
    pub fn support_at(&self, oi: usize, x: f32, z: f32, hx: f32, hz: f32) -> f32 {
        let foot = Aabb { lo: Vector::new(x - hx, 0.0, z - hz), hi: Vector::new(x + hx, 0.0, z + hz) };
        let riders = self.riders_of(oi); // what lies on it moves with it
        (0..self.sim.objects.len()).filter(|&k| k != oi && !riders.contains(&k) && self.scene.objects[k].pose.mount.is_none()).map(|k| self.world_box(k))
            .filter(|b| foot.overlaps_xz(b)).map(|b| b.hi.y + STACK_GAP).fold(0.0, f32::max)
    }

    /// The pose object `oi` rests in right now (to rebuild it exactly where it is).
    pub fn rest_pose(&self, oi: usize) -> Pose3 {
        if self.scene.objects[oi].pose.mount.is_some() {
            return self.scene.objects[oi].pose.clone(); // fixed where it hangs
        }
        let Frame { q, centre } = self.frame_of(oi);
        let y = self.world_box(oi).lo.y;
        let (s, _) = self.room();
        let m = |h: f32| (h / 2.0 - 0.001).max(0.0);
        pose_at([within(centre.x, m(s[0])), if y > 0.02 { y + 0.002 } else { 0.0 }, within(centre.z, m(s[1]))], q)
    }

    /// Pose after turning object `oi` by the world rotation `d` about its centre and moving its centre to `target`:
    /// it lands on the floor or on what is under it, inside the room.
    pub fn plan(&self, oi: usize, d: Rotation, target: Vector) -> Pose3 {
        self.plan_on(oi, d, target, None)
    }

    /// `plan` with the wall the pointer is on (for a wall-hung object; default the one nearest to `target`). A hung
    /// object stays flush on the ceiling / a wall; on another wall it turns to face the room.
    pub fn plan_on(&self, oi: usize, d: Rotation, target: Vector, wall: Option<Wall>) -> Pose3 {
        let f = self.frame_of(oi);
        let bbox = self.bbox(oi);
        if let Some(mount) = self.scene.objects[oi].pose.mount {
            let mut qn = (d * f.q).normalize();
            let mut pose;
            if mount == Mount::Wall {
                let w = wall.unwrap_or_else(|| self.wall_of(target));
                if w != self.wall_of(f.centre) {
                    qn = self.facing(oi, w);
                }
                pose = pose_at([target.x, target.y - half_of(bbox, qn)[1] - LIFT, target.z], qn);
                pose.mount = Some(mount);
                return self.snap_mount(oi, pose, Some(w));
            }
            pose = pose_at([target.x, 0.0, target.z], qn);
            pose.mount = Some(mount);
            return self.snap_mount(oi, pose, None);
        }
        let (here, mut qn) = (snap(bbox, f.q).1, snap(bbox, (d * f.q).normalize()));
        if here.is_some() && qn.1 == here && d.to_axis_angle().1 > std::f32::consts::FRAC_PI_4 && d.to_axis_angle().0.y.abs() < 0.7 {
            // tipped, yet it falls back on the face it stood on (a TV lies on its back whichever edge you lift): turn it over
            qn = snap(bbox, (d * d * f.q).normalize());
        }
        // sliding or turning about the vertical keeps the way it rests now; only a tip looks for another face
        let qn = if d.x.hypot(d.z) < 1e-4 { (d * f.q).normalize() } else { qn.0 };
        let ([sx, sz], h) = self.room();
        let [ex, ey, ez] = half_of(bbox, qn);
        let x = within(target.x, (sx / 2.0 - ex - FLOOR_GAP).max(0.0));
        let z = within(target.z, (sz / 2.0 - ez - FLOOR_GAP).max(0.0));
        let y = self.support_at(oi, x, z, ex, ez).min(h - 2.0 * ey).max(0.0);
        pose_at([x, y, z], qn)
    }

    /// `pose` (e.g. the one the scene started with) lowered onto what is under it: never below the support.
    pub fn landed(&self, oi: usize, mut pose: Pose3) -> Pose3 {
        if pose.mount.is_some() {
            return self.snap_mount(oi, pose, None);
        }
        let [ex, _, ez] = half_of(self.bbox(oi), orientation(&pose));
        pose.pos[1] = pose.pos[1].max(self.support_at(oi, pose.pos[0], pose.pos[2], ex, ez));
        pose
    }

    /// The poses of the whole scene after object `oi` takes `moved`: the others are rebuilt as they rest now, so
    /// nothing topples again from its start pose (and the rebuild needs no settling).
    pub fn apply(&self, oi: usize, moved: Pose3) -> Vec<Pose3> {
        (0..self.scene.objects.len()).map(|k| if k == oi { moved.clone() } else { self.rest_pose(k) }).collect()
    }

    /// Every object's pose as it rests now.
    pub fn rest_poses(&self) -> Vec<Pose3> {
        (0..self.scene.objects.len()).map(|k| self.rest_pose(k)).collect()
    }

    /// The objects lying on object `oi`, directly or on top of each other.
    pub fn riders_of(&self, oi: usize) -> Vec<usize> {
        let mut riders = vec![];
        if self.scene.objects[oi].pose.mount.is_some() {
            return riders;
        }
        let others: Vec<(usize, Aabb)> = (0..self.sim.objects.len())
            .filter(|&k| k != oi && self.scene.objects[k].pose.mount.is_none())
            .map(|k| (k, self.world_box(k)))
            .collect();
        let mut below = vec![self.world_box(oi)];
        while let Some(a) = below.pop() {
            for &(k, b) in &others {
                if !riders.contains(&k) && a.overlaps_xz(&b) && b.lo.y >= a.hi.y - 0.05 {
                    riders.push(k);
                    below.push(b);
                }
            }
        }
        riders
    }

    /// `plan_on` for the object and whatever lies on it: turned about the vertical (or only moved) the stack goes along
    /// rigidly; tipped, what lay on it stays as it was, moves along and is dropped from above the object's new top. If
    /// a rider would end up inside another object or the ceiling, the riders stay where they are (and drop).
    pub fn plan_stack(&self, oi: usize, d: Rotation, target: Vector, wall: Option<Wall>) -> Move {
        let pose = self.plan_on(oi, d, target, wall);
        let on_something = pose.mount.is_none() && pose.pos[1] > 0.0;
        let riders = self.riders_of(oi);
        if riders.is_empty() {
            return Move { poses: vec![(oi, pose)], drops: on_something };
        }
        let f = self.frame_of(oi);
        let dt = orientation(&pose) * f.q.inverse();
        let upright = dt.x.hypot(dt.z) < 1e-3;
        let c1 = centre_of(self.bbox(oi), &pose);
        let ([sx, sz], h) = self.room();
        let top = pose.pos[1] + 2.0 * half_of(self.bbox(oi), orientation(&pose))[1] + STACK_GAP;
        let lowest = riders.iter().map(|&r| self.world_box(r).lo.y).fold(f32::INFINITY, f32::min);
        let lift = if upright { 0.0 } else { (top - lowest).max(0.0) };
        let mut poses = vec![(oi, pose)];
        for &r in &riders {
            let fr = self.frame_of(r);
            let (q, c) = if upright {
                ((dt * fr.q).normalize(), c1 + dt * (fr.centre - f.centre))
            } else {
                (fr.q, fr.centre + Vector::new(c1.x - f.centre.x, lift, c1.z - f.centre.z))
            };
            let [rx, ry, rz] = half_of(self.bbox(r), q);
            let x = within(c.x, (sx / 2.0 - rx - FLOOR_GAP).max(0.0));
            let z = within(c.z, (sz / 2.0 - rz - FLOOR_GAP).max(0.0));
            poses.push((r, pose_at([x, (c.y - ry - LIFT).max(0.0), z], q)));
        }
        let still: Vec<Aabb> = (0..self.sim.objects.len()).filter(|k| poses.iter().all(|p| p.0 != *k)).map(|k| self.world_box(k)).collect();
        let hits = poses.iter().skip(1).any(|(r, p)| {
            let (c, half) = (centre_of(self.bbox(*r), p), Vector::from_array(half_of(self.bbox(*r), orientation(p))));
            let b = Aabb { lo: c - half, hi: c + half };
            b.hi.y > h || still.iter().any(|s| b.overlaps_xz(s) && b.lo.y < s.hi.y - 0.01 && s.lo.y < b.hi.y - 0.01)
        });
        if hits {
            poses.truncate(1);
        }
        Move { poses, drops: on_something || hits || !upright }
    }

    /// The poses of the whole scene after `mv`: what it does not move is rebuilt as it rests now.
    pub fn apply_move(&self, mv: &Move) -> Vec<Pose3> {
        (0..self.scene.objects.len())
            .map(|k| mv.poses.iter().find(|p| p.0 == k).map_or_else(|| self.rest_pose(k), |p| p.1.clone()))
            .collect()
    }

    /// The wall nearest to world point `p`.
    pub fn wall_of(&self, p: Vector) -> Wall {
        let [sx, sz] = self.room().0;
        let along_x = sx / 2.0 - p.x.abs() < sz / 2.0 - p.z.abs();
        let (axis, v) = if along_x { (0, p.x) } else { (2, p.z) };
        Wall { axis, sign: if v > 0.0 { 1.0 } else { -1.0 } }
    }

    /// Upright orientation on wall `w`, thinnest side against it, the front (+x of a flat-in-x asset such as the TV,
    /// else +z) towards the room.
    pub fn facing(&self, oi: usize, w: Wall) -> Rotation {
        let [lo, hi] = *self.bbox(oi);
        let thin_x = hi[0] - lo[0] < hi[2] - lo[2];
        let along_x = w.axis == 0;
        let back = if thin_x && !along_x { w.sign < 0.0 } else { w.sign > 0.0 };
        let deg = (if along_x == thin_x { 0.0 } else { 90.0 }) + if back { 180.0 } else { 0.0 };
        Rotation::from_axis_angle(Vector::Y, f32::to_radians(deg))
    }

    /// `pose` (with its `mount` set) moved flush against what it hangs on (the ceiling, or wall `wall`: default the
    /// nearest), wholly inside the room.
    pub fn snap_mount(&self, oi: usize, mut pose: Pose3, wall: Option<Wall>) -> Pose3 {
        let ([sx, sz], h) = self.room();
        let [ex, ey, ez] = half_of(self.bbox(oi), orientation(&pose));
        let (mx, mz) = ((sx / 2.0 - ex - MOUNT_GAP).max(0.0), (sz / 2.0 - ez - MOUNT_GAP).max(0.0));
        let top = (h - 2.0 * ey - MOUNT_GAP).max(0.0);
        pose.pos = [within(pose.pos[0], mx), pose.pos[1].min(top).max(0.0), within(pose.pos[2], mz)];
        if pose.mount == Some(Mount::Ceiling) {
            pose.pos[1] = top;
        } else {
            let w = wall.unwrap_or_else(|| self.wall_of(Vector::from_array(pose.pos)));
            if w.axis == 0 {
                pose.pos[0] = w.sign * mx;
            } else {
                pose.pos[2] = w.sign * mz;
            }
        }
        pose
    }

    /// Where the pointer ray meets the walls: the farthest wall hit inside the room (the one seen from inside it),
    /// else the plane of wall `fallback`.
    pub fn wall_hit(&self, origin: Vector, dir: Vector, fallback: Wall) -> Option<(Wall, Vector)> {
        let ([sx, sz], h) = self.room();
        let mut best: Option<Hit> = None;
        let mut alt: Option<Hit> = None;
        for w in WALLS {
            let (o, lim, olim) = if w.axis == 0 { (2, sx / 2.0, sz / 2.0) } else { (0, sz / 2.0, sx / 2.0) };
            if dir[w.axis].abs() < 1e-9 {
                continue;
            }
            let t = (w.sign * lim - origin[w.axis]) / dir[w.axis];
            if t <= 0.0 {
                continue;
            }
            let point = origin + dir * t;
            if point[o].abs() <= olim && point.y >= 0.0 && point.y <= h && best.is_none_or(|(bt, _, _)| t > bt) {
                best = Some((t, w, point));
            }
            if w == fallback {
                alt = Some((t, w, point));
            }
        }
        best.or(alt).map(|(_, w, p)| (w, p))
    }

    /// Axis of Turn / Shift+drag for object `oi`: the wall's normal for a wall-hung one, else the vertical.
    pub fn turn_axis(&self, oi: usize) -> Vector {
        match self.scene.objects[oi].pose.mount {
            Some(Mount::Wall) => self.wall_of(self.frame_of(oi).centre).normal(),
            _ => Vector::Y,
        }
    }

    /// The pose of object `oi` hung from the ceiling or on the nearest wall (upright), or put back on the floor
    /// (`None`; on the nearest free spot if something stands where it is).
    pub fn mounted_pose(&self, oi: usize, to: Option<Mount>) -> Result<Pose3, String> {
        let c = self.frame_of(oi).centre;
        let yaw = self.scene.objects[oi].pose.yaw;
        let mut pose = Pose3 { pos: [c.x, 0.0, c.z], mount: to, yaw, rot: None };
        match to {
            Some(Mount::Ceiling) => Ok(self.snap_mount(oi, pose, None)),
            Some(Mount::Wall) => {
                let w = self.wall_of(c);
                pose = pose_at(pose.pos, self.facing(oi, w));
                pose.pos[1] = (WALL_HEIGHT - half_of(self.bbox(oi), orientation(&pose))[1]).max(0.0);
                pose.mount = Some(Mount::Wall);
                Ok(self.snap_mount(oi, pose, Some(w)))
            }
            None => {
                let [ex, _, ez] = half_of(self.bbox(oi), orientation(&pose));
                if self.support_at(oi, c.x, c.z, ex, ez) > 0.0 {
                    pose.pos = self.free_spot_for(self.bbox(oi), Some(oi)).ok_or("No free floor space left in the room.")?;
                }
                Ok(pose)
            }
        }
    }

    /// Where a new object with `bbox` goes: the free floor spot nearest the room's centre that is `SPOT_GAP` clear of the
    /// others and the walls, however it falls (ties by angle: deterministic); None if there is none.
    pub fn free_spot(&self, bbox: &Bbox) -> Option<[f32; 3]> {
        self.free_spot_for(bbox, None)
    }

    /// `free_spot`, not counting object `skip` or the objects hung on walls and the ceiling.
    pub fn free_spot_for(&self, bbox: &Bbox, skip: Option<usize>) -> Option<[f32; 3]> {
        let taken: Vec<(f32, f32, f32)> = (0..self.sim.objects.len()).filter(|&k| Some(k) != skip && self.scene.objects[k].pose.mount.is_none()).map(|k| {
            let b = self.world_box(k);
            (b.centre().x, b.centre().z, ((b.hi.x - b.lo.x).hypot(b.hi.z - b.lo.z)) / 2.0)
        }).collect();
        free_spot(bbox, &taken, self.room().0)
    }
}

/// `taken`: circles (x, z, r) already used.
pub fn free_spot(bbox: &Bbox, taken: &[(f32, f32, f32)], [sx, sz]: [f32; 2]) -> Option<[f32; 3]> {
    let d = [0, 1, 2].map(|k| bbox[1][k] - bbox[0][k]);
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / 2.0; // footprint radius whichever way it tips over
    let (mx, mz) = (sx / 2.0 - r - SPOT_GAP, sz / 2.0 - r - SPOT_GAP);
    if mx < 0.0 || mz < 0.0 {
        return None;
    }
    let (nx, nz) = ((mx / GRID).floor() as i32, (mz / GRID).floor() as i32);
    let mut spots: Vec<(f32, f32)> = (-nx..=nx).flat_map(|i| (-nz..=nz).map(move |j| (i as f32 * GRID, j as f32 * GRID))).collect();
    spots.sort_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)).then(a.1.atan2(a.0).total_cmp(&b.1.atan2(b.0))));
    spots.into_iter().find(|&(x, z)| taken.iter().all(|&(tx, tz, tr)| (x - tx).hypot(z - tz) >= r + tr + SPOT_GAP)).map(|(x, z)| [x, 0.0, z])
}

/// An unused object id (`obj<n>`).
pub fn next_id(scene: &Scene) -> String {
    let mut n = scene.objects.len() + 1;
    while scene.objects.iter().any(|o| o.id == format!("obj{n}")) {
        n += 1;
    }
    format!("obj{n}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn setup(scene: &str) -> (Scene, HashMap<String, Asset>, Sim) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(root.join("scenes").join(scene)).unwrap();
        let scene: Scene = serde_json::from_str(&text).unwrap();
        let mut assets = HashMap::new();
        for o in &scene.objects {
            assets.entry(o.asset.clone()).or_insert_with(|| Asset::load(&root.join("../../data").join(&o.asset)).unwrap());
        }
        let sim = Sim::new(&scene, &assets);
        (scene, assets, sim)
    }

    #[test]
    fn pose_round_trips_through_orientation() {
        for (yaw, rot) in [(0.0, None), (37.0, None), (-120.0, Some([0.3, 0.1, -0.2, 0.9])), (170.0, Some([0.0, 0.0, 0.7071, 0.7071]))] {
            let rot = rot.map(|r: [f32; 4]| { let n = Rotation::from_xyzw(r[0], r[1], r[2], r[3]).normalize(); [n.x, n.y, n.z, n.w] });
            let p = Pose3 { pos: [1.0, 0.0, 2.0], mount: None, yaw, rot };
            let q = orientation(&p);
            let back = orientation(&pose_at(p.pos, q));
            assert!(q.dot(back).abs() > 0.99999, "yaw {yaw}: {q:?} vs {back:?}");
        }
    }

    #[test]
    fn dragging_moves_the_object_to_the_target() {
        let (scene, assets, sim) = setup("apart4.json");
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let f = m.frame_of(0);
        let target = f.centre + Vector::new(0.4, 0.0, -0.3);
        let pose = m.plan(0, Rotation::IDENTITY, target);
        let mut s2 = scene.clone();
        s2.objects[0].pose = pose;
        let sim2 = Sim::new(&s2, &assets);
        let c = Mover { sim: &sim2, scene: &s2, assets: &assets }.frame_of(0).centre;
        assert!((c.x - target.x).abs() < 0.1 && (c.z - target.z).abs() < 0.1, "{c:?} vs {target:?}");
    }

    #[test]
    fn walls_stop_the_object() {
        let (scene, assets, sim) = setup("apart4.json");
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let pose = m.plan(0, Rotation::IDENTITY, Vector::new(100.0, 0.0, -100.0));
        let [ex, _, ez] = half_of(m.bbox(0), orientation(&pose));
        assert!((pose.pos[0] - (6.0 - ex - FLOOR_GAP)).abs() < 1e-4 && (pose.pos[2] + (6.0 - ez - FLOOR_GAP)).abs() < 1e-4, "{pose:?}");
    }

    #[test]
    fn flip_turns_a_tv_over_onto_a_stable_face_and_needs_no_settling() {
        let (scene, assets, sim) = setup("apart4.json");
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let f = m.frame_of(0);
        let d = Rotation::from_axis_angle(Vector::X, std::f32::consts::FRAC_PI_2);
        let pose = m.plan(0, d, f.centre);
        assert!(orientation(&pose).dot(f.q).abs() < 0.99, "the TV is turned over, not left as it was");
        let mut s2 = scene.clone();
        for (o, p) in s2.objects.iter_mut().zip(m.apply(0, pose)) {
            o.pose = p;
        }
        let (settled, rested) = (Sim::new(&s2, &assets), Sim::new_at_rest(&s2, &assets));
        let (a, b) = (Mover { sim: &settled, scene: &s2, assets: &assets }, Mover { sim: &rested, scene: &s2, assets: &assets });
        let gap = (a.frame_of(0).centre - b.frame_of(0).centre).length();
        assert!(gap < 0.02, "settling moves the turned-over TV by {gap} m");
        assert!(a.frame_of(0).q.dot(b.frame_of(0).q).abs() > 0.999);
    }

    #[test]
    fn building_at_rest_matches_settling_for_a_landed_pose() {
        let (scene, assets, sim) = setup("apart4.json");
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let f = m.frame_of(0);
        for d in [Rotation::IDENTITY, Rotation::from_axis_angle(Vector::Y, std::f32::consts::FRAC_PI_2)] {
            let mut s2 = scene.clone();
            let poses = m.apply(0, m.plan(0, d, f.centre + Vector::new(0.4, 0.0, 0.2)));
            for (o, p) in s2.objects.iter_mut().zip(poses) {
                o.pose = p;
            }
            let (settled, rested) = (Sim::new(&s2, &assets), Sim::new_at_rest(&s2, &assets));
            assert!(rested.settle_steps < 5, "settled in {} steps vs {}", rested.settle_steps, settled.settle_steps);
            let (a, b) = (Mover { sim: &settled, scene: &s2, assets: &assets }, Mover { sim: &rested, scene: &s2, assets: &assets });
            for k in 0..s2.objects.len() {
                let gap = (a.frame_of(k).centre - b.frame_of(k).centre).length();
                assert!(gap < 0.02, "object {k} is {gap} m off when built at rest (turn {d:?}): {:?} vs {:?}", a.frame_of(k).centre, b.frame_of(k).centre);
            }
        }
    }

    /// The scene with object 0 hung (or put back) as `to` says, and its simulation.
    fn hung(to: Option<Mount>) -> (Scene, HashMap<String, Asset>, Sim) {
        let (mut scene, assets, sim) = setup("apart4.json");
        let pose = Mover { sim: &sim, scene: &scene, assets: &assets }.mounted_pose(0, to).unwrap();
        scene.objects[0].pose = pose;
        let sim = Sim::new(&scene, &assets);
        (scene, assets, sim)
    }

    #[test]
    fn a_ceiling_object_hangs_flush_and_stays_there() {
        let (scene, assets, mut sim) = hung(Some(Mount::Ceiling));
        let top = |sim: &Sim| Mover { sim, scene: &scene, assets: &assets }.world_box(0).hi.y;
        assert!((top(&sim) - 4.0).abs() < 0.02, "touches the ceiling: {}", top(&sim));
        for _ in 0..120 {
            sim.tick();
        }
        assert!((top(&sim) - 4.0).abs() < 0.02, "still hangs after 120 steps: {}", top(&sim));
    }

    #[test]
    fn a_wall_object_hangs_flush_on_the_nearest_wall() {
        let (scene, assets, mut sim) = hung(Some(Mount::Wall));
        for _ in 0..60 {
            sim.tick();
        }
        let b = Mover { sim: &sim, scene: &scene, assets: &assets }.world_box(0);
        assert!((b.lo.x + 6.0).abs() < 0.02, "against the wall at x = -6: {}", b.lo.x);
        assert!((b.centre().y - 1.5).abs() < 0.05, "at wall height: {}", b.centre().y);
    }

    #[test]
    fn a_strong_blast_tears_a_hung_object_off() {
        let (scene, assets, mut sim) = hung(Some(Mount::Ceiling));
        let charge = sim.charge_at("tv0", "c0", "blast", 2.0);
        sim.detonate(&[charge]);
        for _ in 0..240 {
            sim.tick();
        }
        let b = Mover { sim: &sim, scene: &scene, assets: &assets }.world_box(0);
        assert!(b.hi.y < 3.5, "it fell: {}", b.hi.y);
    }

    #[test]
    fn putting_a_hung_object_back_lands_it_on_the_floor() {
        let (scene, assets, sim) = hung(Some(Mount::Ceiling));
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let pose = m.mounted_pose(0, None).unwrap();
        assert!(pose.mount.is_none() && pose.pos[1] == 0.0);
    }

    /// The stacked TVs, and the object at the bottom of the pile.
    fn pile() -> (Scene, HashMap<String, Asset>, Sim, usize) {
        let (mut scene, assets, sim) = setup("stack4.json");
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let bottom = (0..scene.objects.len()).min_by(|&a, &b| m.world_box(a).lo.y.total_cmp(&m.world_box(b).lo.y)).unwrap();
        let poses = m.rest_poses();
        for (o, p) in scene.objects.iter_mut().zip(poses) {
            o.pose = p;
        }
        (scene, assets, sim, bottom)
    }

    #[test]
    fn what_lies_on_an_object_moves_with_it() {
        let (scene, assets, sim, bottom) = pile();
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let riders = m.riders_of(bottom);
        assert_eq!(riders.len(), scene.objects.len() - 1, "the three TVs above ride on the bottom one: {riders:?}");
        for turn in [0.0, std::f32::consts::FRAC_PI_2] {
            let d = Rotation::from_axis_angle(Vector::Y, turn);
            let (c0, to) = (m.frame_of(bottom).centre, Vector::new(1.5, 0.0, 1.0));
            let mv = m.plan_stack(bottom, d, c0 + to, None);
            assert!(!mv.drops, "a rigid slide / turn needs no settling");
            assert_eq!(mv.poses.len(), scene.objects.len());
            let mut s2 = scene.clone();
            for (o, p) in s2.objects.iter_mut().zip(m.apply_move(&mv)) {
                o.pose = p;
            }
            // each rider keeps its place relative to the bottom one, in the rebuilt world and after letting it settle
            for sim2 in [Sim::new_at_rest(&s2, &assets), Sim::new(&s2, &assets)] {
                let m2 = Mover { sim: &sim2, scene: &s2, assets: &assets };
                for &r in &riders {
                    let want = c0 + to + d * (m.frame_of(r).centre - c0);
                    let gap = (m2.frame_of(r).centre - want).length();
                    assert!(gap < 0.05, "turn {turn}: rider {r} ends {gap} m from where it should ({} steps)", sim2.settle_steps);
                }
            }
        }
    }

    #[test]
    fn tipping_the_support_drops_what_lay_on_it() {
        let (scene, assets, sim, bottom) = pile();
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let d = Rotation::from_axis_angle(Vector::X, std::f32::consts::FRAC_PI_2);
        let mv = m.plan_stack(bottom, d, m.frame_of(bottom).centre + Vector::new(2.0, 0.0, 0.0), None);
        assert!(mv.drops);
    }

    #[test]
    fn inner_colliders_can_be_skipped_and_come_back_when_bared() {
        let (mut scene, assets, with) = setup("apart4.json");
        assert_eq!(with.covered_colliders(), 0);
        scene.skip_covered = true;
        let mut sim = Sim::new(&scene, &assets);
        let skipped = sim.covered_colliders();
        assert!(skipped > 20, "the TV shells hide many colliders: {skipped}");
        // a strong blast breaks bodies up: what it bares takes part in contacts again, and nothing falls through the floor
        let charge = sim.charge_at("tv0", "c0", "blast", 2.0);
        sim.detonate(&[charge]);
        assert!(sim.covered_colliders() < skipped);
        for _ in 0..360 {
            sim.tick();
        }
        let lowest = sim.object_min_y().iter().map(|o| o.1).fold(f32::INFINITY, f32::min);
        assert!(lowest > -0.1, "something fell through the floor: {lowest}");
    }

    #[test]
    fn dropping_on_another_object_lands_on_top_of_it() {
        let (scene, assets, sim) = setup("apart4.json");
        let m = Mover { sim: &sim, scene: &scene, assets: &assets };
        let top = m.world_box(1);
        let c = top.centre();
        let pose = m.plan(0, Rotation::IDENTITY, Vector::new(c.x, 0.0, c.z));
        assert!(pose.pos[1] >= top.hi.y, "{pose:?} vs top {}", top.hi.y);
        let poses = m.apply(0, pose);
        assert_eq!(poses.len(), scene.objects.len());
        assert!((poses[1].pos[1] - m.rest_pose(1).pos[1]).abs() < 1e-6, "stacking rebuilds the others where they rest");
    }

    #[test]
    fn free_spot_is_deterministic_and_clear() {
        let bbox = [[-0.5, 0.0, -0.1], [0.5, 0.8, 0.1]];
        let r = (1.0f32 * 1.0 + 0.8 * 0.8 + 0.2 * 0.2).sqrt() / 2.0;
        let a = free_spot(&bbox, &[], [12.0, 12.0]).unwrap();
        assert_eq!(a, [0.0, 0.0, 0.0]);
        let taken = [(0.0, 0.0, 0.7)];
        let b = free_spot(&bbox, &taken, [12.0, 12.0]).unwrap();
        assert_eq!(Some(b), free_spot(&bbox, &taken, [12.0, 12.0]));
        assert!((b[0].hypot(b[2])) >= r + 0.7 + SPOT_GAP - 1e-4);
        assert!(free_spot(&bbox, &[], [1.0, 1.0]).is_none());
    }
}
