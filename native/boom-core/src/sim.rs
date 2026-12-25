//! Port of app/boom/web/physics.js: room, objects, contact filter, settling, detonation and the live step.
//! Same constants and rules as the web version (not bit-identical to it: a different Rapier and float code).
use crate::cover;
use crate::asset::Asset;
use crate::fracture::{fracture, rng_for, Rng};
use crate::geom::{Geom, Measure, MIN_COLLIDER_THICKNESS};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

pub const DT: f32 = 1.0 / 120.0;
pub const MAX_SETTLE_STEPS: u64 = 600;
const SETTLE_PGS_ITERATIONS: usize = 4;
const SETTLE_JOINT_DAMPING: f32 = 3.0;
const REST_SPEED: f32 = 0.05;
const REST_SPIN: f32 = 0.5;
const REST_STEPS: u32 = 30;
pub const MAX_BODIES: usize = 300;
pub const MAX_LIVE_STEPS: usize = 12 * 120;
const QUIET_ENERGY: f32 = 1e-3;
const QUIET_STEPS: u32 = 60;
const K_BLAST: f32 = 20.0;
const R0: f32 = 0.1;
const V_MAX: f32 = 20.0;
const AIR_DRAG: f32 = 0.1;
const MIN_MASS: f32 = 0.02;
const SOLVER_ITERATIONS: usize = 8;
const MAX_SPIN: f32 = 40.0;
const V_DETACH: f32 = 1.5;
const V_JOINT_BREAK: f32 = 3.0;
const V_UNMOUNT: f32 = 1.5; // m/s: a kick this strong tears a hung object off its wall / the ceiling
const JOINT_KEEP_MASS: f32 = 0.9;
const FLOOR_SINK: f32 = 0.05;
const WALL: f32 = 0.5;
const SAFE_SPEED: f32 = 40.0;
const SAFE_SPIN: f32 = 120.0;
const LIFT: f32 = 0.002;

fn v_fracture(kind: &str) -> f32 {
    match kind { "glass" => 3.0, "plastic" => 8.0, "metal" => 25.0, "fabric" => 30.0, "rubber" => 40.0, _ => 12.0 }
}
/// Kilograms per square metre of surface of a glass pane (the monitor's screen: mass / area of its glass chunk).
const GLASS_AREAL: f32 = 4.0;

/// How far a charge of yield `yld` still breaks a glass pane: the blast's push on a piece (K yld / 2 / (d² + R0²) per
/// areal density) reaches glass's breaking speed. A shaped charge reaches this far inside its cone (`shaped`).
/// Drawn while aiming, as the charge's reach.
pub fn reach(yld: f32, shaped: bool) -> f32 {
    let boost = if shaped { SHAPED_IN } else { 1.0 };
    ((K_BLAST * yld * boost * 0.5) / (GLASS_AREAL * v_fracture("glass")) - R0 * R0).max(0.0004).sqrt()
}

/// The results of an explosion, for the whole scene or one object: how far the mass went and in how many pieces.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub bodies: usize,
    pub pieces: usize,
    pub mass: f32,
    /// Mass-weighted piece count, M² / Σm²: dust does not inflate it.
    pub effective_pieces: f32,
    /// Root mean square, mass weighted, of how far each body's centre of mass lies from its object's start (on the floor).
    pub spread_rms_m: f32,
    pub max_distance_m: f32,
    /// round(100 · spread · log2(1 + effective pieces)).
    pub score: i64,
}

impl Summary {
    /// The summary of bodies given as (mass, pieces, distance).
    pub fn of(rows: &[(f32, usize, f32)]) -> Summary {
        let m: f32 = rows.iter().map(|r| r.0).sum();
        let m2: f32 = rows.iter().map(|r| r.0 * r.0).sum();
        let eff = if m2 > 0.0 { m * m / m2 } else { 0.0 };
        let rms = if m > 0.0 { (rows.iter().map(|r| r.0 * r.2 * r.2).sum::<f32>() / m).sqrt() } else { 0.0 };
        Summary {
            bodies: rows.len(),
            pieces: rows.iter().map(|r| r.1).sum(),
            mass: m,
            effective_pieces: eff,
            spread_rms_m: rms,
            max_distance_m: rows.iter().map(|r| r.2).fold(0.0, f32::max),
            score: (100.0 * rms * (1.0 + eff).log2() + 0.5).floor() as i64,
        }
    }
}

/// `Summary` of the whole scene and of each object (in scene order), with the explosion's peak kinetic energy and length.
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    pub all: Summary,
    pub objects: Vec<(String, Summary)>,
    pub peak_kinetic_j: f32,
    pub seconds: f32,
}

fn max_split(kind: &str) -> usize {
    if kind == "glass" { 24 } else { 10 }
}
fn spin_damping(r: f32) -> f32 {
    if r < 0.03 { 1.0 } else if r < 0.1 { 0.3 } else { 0.05 }
}
const fn v(a: [f32; 3]) -> Vector {
    Vector::new(a[0], a[1], a[2])
}

// ---------------------------------------------------------------- scene (scene.js)
/// Where an object hangs when it is not on the floor: its heaviest body is held fixed until a blast tears it off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mount {
    Ceiling,
    Wall,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Pose3 {
    pub pos: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount: Option<Mount>,
    #[serde(default)]
    pub yaw: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rot: Option<[f32; 4]>,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Object {
    pub id: String,
    pub asset: String,
    pub pose: Pose3,
}
#[derive(Debug, Clone, Deserialize)]
pub struct Charge {
    pub object: String,
    pub chunk: String,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(rename = "yield")]
    pub yld: f32,
    /// Placed inside the object (drawn on top of the shell); the physics treats it like any other charge.
    #[serde(default)]
    pub inside: bool,
}
#[derive(Debug, Clone, Deserialize)]
pub struct Room {
    pub size_m: [f32; 2],
    pub height_m: f32,
}
/// What the air is doing besides the wind: drawn (and heard) only, it does not touch the physics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Sky {
    #[default]
    Clear,
    Rain,
    Snow,
    /// Heavy rain with lightning.
    Storm,
    Hail,
    Fog,
    /// Dust and sand carried by the wind.
    Sand,
    /// Heat haze: warm light, shimmering air.
    Heat,
}

impl Sky {
    pub const ALL: [Sky; 8] = [Sky::Clear, Sky::Rain, Sky::Snow, Sky::Storm, Sky::Hail, Sky::Fog, Sky::Sand, Sky::Heat];
}

/// The scene's weather. The wind blows along the floor towards `wind_dir_deg` (0 = +x, 90 = +z) at `wind_mps`, with
/// gusts; during the explosion it drags every moving body (see `Sim::blow`), so light debris drifts and heavy things
/// barely notice. Before the detonation it does nothing: the scene stands as it was set up.
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize, Serialize)]
pub struct Weather {
    #[serde(default)]
    pub sky: Sky,
    #[serde(default)]
    pub wind_mps: f32,
    #[serde(default)]
    pub wind_dir_deg: f32,
}

impl Weather {
    /// The wind velocity (m/s) `t` seconds into the explosion: the mean wind with slow gusts of up to +-35 %.
    pub fn wind_at(&self, t: f32) -> [f32; 3] {
        if self.wind_mps <= 0.0 {
            return [0.0; 3];
        }
        let gust = 1.0 + 0.25 * (t * 1.3).sin() + 0.1 * (t * 3.7 + 1.0).sin();
        let a = self.wind_dir_deg.to_radians();
        let s = self.wind_mps * gust;
        [s * a.cos(), 0.0, s * a.sin()]
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Scene {
    pub seed: u32,
    #[serde(default)]
    pub charges: Vec<Charge>,
    pub objects: Vec<Object>,
    #[serde(default)]
    pub room: Option<Room>,
    /// Leave the colliders hidden inside their body out of contacts (see `cover`): faster, with slightly different
    /// results.
    #[serde(default)]
    pub skip_covered: bool,
    #[serde(default)]
    pub weather: Weather,
}

// ---------------------------------------------------------------- bookkeeping
#[derive(Clone)]
pub struct Piece {
    pub id: String,
    pub object: usize,
    pub chunk: String,
    pub kind: String,
    pub part: usize,
    pub mass: f32,
    pub closed: bool,
    pub m: Measure,
    pub hull: Arc<Vec<[f32; 3]>>,
    pub geom: Arc<Geom>,
    pub shell: f32,
    pub friction: f32,
    pub restitution: f32,
    pub body: usize, // index into Sim::bodies
}

#[derive(Clone)]
pub struct Wrap {
    pub rb: RigidBodyHandle,
    pub object: usize,
    pub pieces: Vec<ColliderHandle>,
    pub mass0: f32,
    pub radius: f32,
    pub key: String,
    pub alive: bool,
    /// Held fixed on a wall or the ceiling until a kick tears it off.
    pub mounted: bool,
}

#[derive(Clone)]
struct JointWrap {
    handle: ImpulseJointHandle,
    a: usize,
    b: usize,
    axis: Option<JointAxis>, // free axis (None: fixed joint)
    damping: f32,
}

/// Contact filter (filterPair in physics.js): pieces of one object on different bodies that overlapped right when
/// they were created never collide. Only colliders built with FILTER_CONTACT_PAIRS reach it.
struct Filter {
    info: HashMap<ColliderHandle, (usize, u64)>, // object, step created
    statics: HashSet<ColliderHandle>,
    ignored: Mutex<HashSet<(ColliderHandle, ColliderHandle)>>,
    steps: u64,
}

impl PhysicsHooks for Filter {
    fn filter_contact_pair(&self, ctx: &PairFilterContext) -> Option<SolverFlags> {
        let ok = Some(SolverFlags::COMPUTE_RIGID_IMPULSES);
        let (c1, c2) = (ctx.collider1, ctx.collider2);
        if self.statics.contains(&c1) || self.statics.contains(&c2) {
            return ok;
        }
        let (i1, i2) = (self.info.get(&c1), self.info.get(&c2));
        if i1.map(|x| x.0) != i2.map(|x| x.0) {
            return ok;
        }
        let key = if c1.into_raw_parts() < c2.into_raw_parts() { (c1, c2) } else { (c2, c1) };
        let mut ignored = self.ignored.lock().unwrap();
        if ignored.contains(&key) {
            return None;
        }
        let born = i1.map_or(0, |x| x.1).max(i2.map_or(0, |x| x.1));
        if self.steps <= born + 1 {
            ignored.insert(key);
            return None;
        }
        ok
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Aim,
    Live,
    Done,
}

pub struct Sim {
    pub world: PhysicsWorld,
    pub steps: u64,
    pub phase: Phase,
    pub bodies: Vec<Wrap>,
    pub pieces: HashMap<ColliderHandle, Piece>,
    joints: Vec<JointWrap>,
    filter: Filter,
    skip_covered: bool,
    pub objects: Vec<(String, String, [f32; 3])>, // id, asset, origin
    room: (f32, f32, f32),
    pub order: Vec<usize>,
    pub peak_ke: f32,
    quiet: u32,
    rng: Vec<Rng>,
    pub live_frames: usize,
    pub settle_steps: u64,
    /// After detonation: the pose (x, y, z, qx, qy, qz, qw) of every body in `order`, one entry per step.
    pub frames: Vec<Vec<[f32; 7]>>,
    seed: u32,
    /// The weather; its wind acts during the explosion.
    pub weather: Weather,
}

impl Sim {
    pub fn new(scene: &Scene, assets: &HashMap<String, Asset>) -> Sim {
        Sim::build(scene, assets, true)
    }

    /// Like `new`, but for a scene whose objects already stand where they rest (the Move tool's landed poses): one step
    /// to set the world up, then everything sleeps, with no settling to wait for.
    pub fn new_at_rest(scene: &Scene, assets: &HashMap<String, Asset>) -> Sim {
        Sim::build(scene, assets, false)
    }

    fn build(scene: &Scene, assets: &HashMap<String, Asset>, settle: bool) -> Sim {
        let mut world = PhysicsWorld::new();
        world.integration_parameters.dt = DT;
        world.integration_parameters.num_solver_iterations = SOLVER_ITERATIONS;
        let mut sim = Sim {
            world,
            steps: 0,
            phase: Phase::Aim,
            bodies: vec![],
            pieces: HashMap::new(),
            joints: vec![],
            filter: Filter { info: HashMap::new(), statics: HashSet::new(), ignored: Mutex::new(HashSet::new()), steps: 0 },
            skip_covered: scene.skip_covered,
            objects: vec![],
            room: (6.0, 6.0, 4.0),
            order: vec![],
            peak_ke: 0.0,
            quiet: 0,
            rng: scene.objects.iter().map(|o| rng_for(scene.seed, &o.id)).collect(),
            live_frames: 0,
            settle_steps: 0,
            frames: vec![],
            seed: scene.seed,
            weather: scene.weather,
        };
        let room = scene.room.clone().unwrap_or(Room { size_m: [12.0, 12.0], height_m: 4.0 });
        sim.build_room(&room);
        for (i, o) in scene.objects.iter().enumerate() {
            sim.add_object(i, o, &assets[&o.asset]);
        }
        sim.order = (0..sim.bodies.len()).collect();
        if settle {
            sim.settle();
        } else {
            sim.tick();
            for w in &sim.bodies {
                if sim.world.bodies[w.rb].is_dynamic() {
                    sim.world.bodies[w.rb].sleep();
                }
            }
        }
        sim.settle_steps = sim.steps;
        sim
    }

    fn build_room(&mut self, room: &Room) {
        let (hx, hz, h) = (room.size_m[0] / 2.0, room.size_m[1] / 2.0, room.height_m);
        self.room = (hx, hz, h);
        let mut boxed = |p: [f32; 3], e: [f32; 3], friction: f32| {
            let rb = self.world.insert_body(RigidBodyBuilder::fixed().translation(v(p)));
            let c = self.world.insert_collider(ColliderBuilder::cuboid(e[0], e[1], e[2]).friction(friction).restitution(0.1), Some(rb));
            self.filter.statics.insert(c);
        };
        boxed([0.0, -WALL, 0.0], [1000.0, WALL, 1000.0], 0.8);
        boxed([0.0, h + WALL, 0.0], [hx + 2.0 * WALL, WALL, hz + 2.0 * WALL], 0.5);
        boxed([hx + WALL, h / 2.0, 0.0], [WALL, h / 2.0 + 2.0 * WALL, hz + 2.0 * WALL], 0.5);
        boxed([-hx - WALL, h / 2.0, 0.0], [WALL, h / 2.0 + 2.0 * WALL, hz + 2.0 * WALL], 0.5);
        boxed([0.0, h / 2.0, hz + WALL], [hx + 2.0 * WALL, h / 2.0 + 2.0 * WALL, WALL], 0.5);
        boxed([0.0, h / 2.0, -hz - WALL], [hx + 2.0 * WALL, h / 2.0 + 2.0 * WALL, WALL], 0.5);
    }

    fn add_object(&mut self, oi: usize, o: &Object, a: &Asset) {
        let yaw = o.pose.yaw.to_radians();
        let mut q = Rotation::from_axis_angle(Vector::Y, yaw);
        if let Some(r) = o.pose.rot {
            q = q * Rotation::from_xyzw(r[0], r[1], r[2], r[3]).normalize();
        }
        let [lo, hi] = a.physics.bbox;
        let c = q * Vector::new((lo[0] + hi[0]) / 2.0, if o.pose.rot.is_some() { (lo[1] + hi[1]) / 2.0 } else { 0.0 }, (lo[2] + hi[2]) / 2.0);
        let mut min_y = lo[1];
        if o.pose.rot.is_some() {
            min_y = f32::INFINITY;
            for x in [lo[0], hi[0]] {
                for y in [lo[1], hi[1]] {
                    for z in [lo[2], hi[2]] {
                        min_y = min_y.min((q * Vector::new(x, y, z)).y);
                    }
                }
            }
        }
        let t = Vector::new(o.pose.pos[0] - c.x, o.pose.pos[1] - min_y + LIFT, o.pose.pos[2] - c.z);
        self.objects.push((o.id.clone(), o.asset.clone(), o.pose.pos));
        let filtered = a.physics.bodies.len() > 1;
        let first = self.bodies.len();
        for (bi, b) in a.physics.bodies.iter().enumerate() {
            let rb = self.world.insert_body(RigidBodyBuilder::dynamic().pose(Pose::from_parts(t, q)).angular_damping(0.05));
            let wi = self.bodies.len();
            self.bodies.push(Wrap { rb, object: oi, pieces: vec![], mass0: 0.0, radius: 0.0, key: String::new(), alive: true, mounted: false });
            for node in &b.chunks {
                let ch = &a.chunks[node];
                let part = &a.physics.parts[ch.rec.part];
                let piece = Piece {
                    id: format!("{}/{}", o.id, node), object: oi, chunk: node.clone(), kind: part.kind.clone(), part: ch.rec.part, mass: ch.rec.mass,
                    closed: ch.rec.closed, m: ch.m.clone(), hull: Arc::new(ch.hull.clone()), geom: Arc::new(ch.geom.clone()),
                    shell: part.shell_m, friction: part.friction, restitution: part.restitution, body: wi,
                };
                self.attach(piece, filtered);
            }
            if self.skip_covered {
                let handles = self.bodies[wi].pieces.clone();
                let flags = a.covered.lock().unwrap().entry(bi).or_insert_with(|| cover::covered(&self.solids(&handles), None)).clone();
                for (h, _) in handles.iter().zip(flags).filter(|x| x.1) {
                    self.world.colliders[*h].set_collision_groups(InteractionGroups::none());
                }
            }
            let w = &mut self.bodies[wi];
            w.mass0 = w.pieces.iter().map(|h| self.pieces[h].mass).sum();
            w.radius = w.pieces.iter().map(|h| self.pieces[h].m.radius).fold(0.0, f32::max);
        }
        if o.pose.mount.is_some()
            && let Some(wi) = (first..self.bodies.len()).max_by(|&x, &y| self.bodies[x].mass0.total_cmp(&self.bodies[y].mass0))
        {
            self.bodies[wi].mounted = true;
            self.world.bodies[self.bodies[wi].rb].set_body_type(RigidBodyType::Fixed, true);
        }
        for j in &a.physics.joints {
            if j.body0 < 0 || j.body1 < 0 {
                continue;
            }
            let an = v(j.anchor);
            let (b0, b1) = (first + j.body0 as usize, first + j.body1 as usize);
            let damping = j.drive.as_ref().map_or(0.0, |d| d.damping.max(0.0));
            let (data, axis): (GenericJoint, Option<JointAxis>) = match j.kind.as_str() {
                "revolute" => {
                    let mut b = RevoluteJointBuilder::new(v(j.axis.unwrap_or([0.0, 1.0, 0.0])).normalize()).local_anchor1(an).local_anchor2(an).contacts_enabled(false);
                    if let Some(l) = j.limits { b = b.limits(l); }
                    if damping > 0.0 { b = b.motor_velocity(0.0, damping); }
                    (b.build().into(), Some(JointAxis::AngX))
                }
                "prismatic" => {
                    let mut b = PrismaticJointBuilder::new(v(j.axis.unwrap_or([0.0, 1.0, 0.0])).normalize()).local_anchor1(an).local_anchor2(an).contacts_enabled(false);
                    if let Some(l) = j.limits { b = b.limits(l); }
                    if damping > 0.0 { b = b.motor_velocity(0.0, damping); }
                    (b.build().into(), Some(JointAxis::LinX))
                }
                _ => (FixedJointBuilder::new().local_anchor1(an).local_anchor2(an).contacts_enabled(false).build().into(), None),
            };
            let handle = self.world.insert_impulse_joint(self.bodies[b0].rb, self.bodies[b1].rb, data);
            self.joints.push(JointWrap { handle, a: b0, b: b1, axis, damping });
        }
    }

    fn solids(&self, handles: &[ColliderHandle]) -> Vec<Option<cover::Solid>> {
        handles.iter().map(|h| cover::solid(self.world.colliders[*h].shape())).collect()
    }

    /// Number of colliders left out of contacts because their body hides them.
    pub fn covered_colliders(&self) -> usize {
        self.pieces.keys().filter(|h| self.world.colliders[**h].collision_groups() == InteractionGroups::none()).count()
    }

    fn attach(&mut self, piece: Piece, filtered: bool) -> ColliderHandle {
        let pts: Vec<Vector> = piece.hull.iter().map(|p| v(*p)).collect();
        let builder = ColliderBuilder::convex_hull(&pts).unwrap_or_else(|| {
            let (lo, hi) = (piece.m.lo, piece.m.hi);
            let h = |k: usize| ((hi[k] - lo[k]) / 2.0).max(piece.shell / 2.0);
            ColliderBuilder::cuboid(h(0), h(1), h(2)).translation(Vector::new((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0))
        });
        let mut builder = builder.mass(piece.mass.max(MIN_MASS)).friction(piece.friction).restitution(piece.restitution);
        if filtered {
            builder = builder.active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS);
        }
        let rb = self.bodies[piece.body].rb;
        let col = self.world.insert_collider(builder, Some(rb));
        self.filter.info.insert(col, (piece.object, self.steps));
        self.bodies[piece.body].pieces.push(col);
        self.pieces.insert(col, piece);
        col
    }

    fn detach(&mut self, col: ColliderHandle) -> Piece {
        let piece = self.pieces.remove(&col).unwrap();
        self.world.remove_collider(col);
        self.bodies[piece.body].pieces.retain(|&h| h != col);
        piece
    }

    fn settle(&mut self) {
        let pgs = self.world.integration_parameters.num_internal_pgs_iterations;
        self.world.integration_parameters.num_internal_pgs_iterations = SETTLE_PGS_ITERATIONS;
        self.set_joint_damping(true);
        let mut objects: Vec<(usize, Vec<RigidBodyHandle>)> = vec![];
        for w in &self.bodies {
            if !self.world.bodies[w.rb].is_dynamic() {
                continue;
            }
            match objects.iter_mut().find(|(o, _)| *o == w.object) {
                Some((_, v)) => v.push(w.rb),
                None => objects.push((w.object, vec![w.rb])),
            }
        }
        let mut still = vec![0u32; objects.len()];
        let mut quiet = 0;
        while self.steps < MAX_SETTLE_STEPS && quiet < QUIET_STEPS {
            self.tick();
            let (mut moving, mut ready) = (false, false);
            for (i, (_, ws)) in objects.iter().enumerate() {
                if ws.iter().all(|h| self.world.bodies[*h].is_sleeping()) {
                    still[i] = 0; // woken later: counts again from 0
                    continue;
                }
                let at_rest = ws.iter().all(|h| {
                    let b = &self.world.bodies[*h];
                    b.linvel().length() < REST_SPEED && b.angvel().length() < REST_SPIN
                });
                still[i] = if at_rest { still[i] + 1 } else { 0 };
                if still[i] < REST_STEPS {
                    moving = true;
                } else {
                    ready = true;
                }
            }
            if ready {
                // the groups only when one may fall asleep (finding them costs about as much as a step)
                for group in self.touching_groups(&objects) {
                    let asleep = |i: usize| objects[i].1.iter().all(|h| self.world.bodies[*h].is_sleeping()); // counts as at rest
                    if group.iter().all(|&i| asleep(i)) || group.iter().any(|&i| !asleep(i) && still[i] < REST_STEPS) {
                        continue;
                    }
                    for h in group.iter().flat_map(|&i| &objects[i].1) {
                        let b = &mut self.world.bodies[*h];
                        b.set_linvel(Vector::ZERO, false);
                        b.set_angvel(Vector::ZERO, false);
                        b.sleep();
                    }
                }
                moving |= objects.iter().any(|(_, ws)| !ws.iter().all(|h| self.world.bodies[*h].is_sleeping()));
            }
            if !moving {
                break;
            }
            quiet = if self.kinetic_energy() < 1e-4 { quiet + 1 } else { 0 };
        }
        self.world.integration_parameters.num_internal_pgs_iterations = pgs;
        self.set_joint_damping(false);
    }

    /// The objects (indices into `objects`: object index -> dynamic bodies) in groups that touch each other, directly or
    /// through others (contacts with points between their colliders; the room does not join them). A group only falls
    /// asleep as a whole: an object asleep under an awake one keeps stale contact impulses, which blow up later.
    fn touching_groups(&self, objects: &[(usize, Vec<RigidBodyHandle>)]) -> Vec<Vec<usize>> {
        fn find(root: &[usize], mut i: usize) -> usize {
            while root[i] != i {
                i = root[i];
            }
            i
        }
        let index: HashMap<usize, usize> = objects.iter().enumerate().map(|(i, (o, _))| (*o, i)).collect();
        let mut root: Vec<usize> = (0..objects.len()).collect();
        for pair in self.world.narrow_phase.contact_pairs() {
            if !pair.manifolds().iter().any(|m| !m.points.is_empty()) {
                continue;
            }
            let (Some(a), Some(b)) = (self.pieces.get(&pair.collider1), self.pieces.get(&pair.collider2)) else { continue };
            let (Some(&a), Some(&b)) = (index.get(&a.object), index.get(&b.object)) else { continue };
            let (a, b) = (find(&root, a), find(&root, b));
            if a != b {
                root[a.max(b)] = a.min(b);
            }
        }
        let mut groups = vec![vec![]; objects.len()];
        for i in 0..objects.len() {
            groups[find(&root, i)].push(i);
        }
        groups.retain(|g| !g.is_empty());
        groups
    }

    fn set_joint_damping(&mut self, settle: bool) {
        for j in &self.joints {
            let Some(axis) = j.axis else { continue };
            if j.damping >= SETTLE_JOINT_DAMPING {
                continue;
            }
            let joint = self.world.impulse_joints.get_mut(j.handle, false).unwrap();
            if settle {
                joint.data.set_motor_velocity(axis, 0.0, SETTLE_JOINT_DAMPING);
            } else if j.damping > 0.0 {
                joint.data.set_motor_velocity(axis, 0.0, j.damping);
            } else {
                joint.data.set_motor_max_force(axis, 0.0);
            }
        }
    }

    pub fn tick(&mut self) {
        if self.phase == Phase::Live {
            self.blow();
        }
        self.filter.steps = self.steps;
        self.world.step_with_events(&self.filter, &());
        self.steps += 1;
        self.lift_from_floor();
        self.keep_in_room();
        if self.phase == Phase::Live {
            for &i in &self.order {
                let b = &mut self.world.bodies[self.bodies[i].rb];
                let (lv, av) = (b.linvel(), b.angvel());
                if lv.length() > SAFE_SPEED { b.set_linvel(lv * (SAFE_SPEED / lv.length()), true); }
                if av.length() > SAFE_SPIN { b.set_angvel(av * (SAFE_SPIN / av.length()), true); }
            }
            let ke = self.kinetic_energy();
            self.peak_ke = self.peak_ke.max(ke);
            self.live_frames += 1;
            self.record();
            self.quiet = if ke < (QUIET_ENERGY * self.peak_ke).max(0.01) { self.quiet + 1 } else { 0 };
            if self.live_frames > MAX_LIVE_STEPS || self.quiet >= QUIET_STEPS {
                self.phase = Phase::Done;
            }
        }
    }

    /// The wind's drag on every awake dynamic body: F = 1/2 rho Cd A |w - v| (w - v), with A a quarter of the body's
    /// outer surface (the mean silhouette of a convex body). Sleeping bodies are left asleep: the wind alone does not
    /// wake what lies still, so a scene settles as before. Set as the body's user force, which lasts until reset.
    fn blow(&mut self) {
        const RHO_CD: f32 = 0.5 * 1.2 * 1.0; // 1/2 * air density (kg/m3) * drag coefficient
        let w = v(self.weather.wind_at(self.live_frames as f32 * DT));
        let calm = w.length_squared() == 0.0;
        for wi in 0..self.bodies.len() {
            let wr = &self.bodies[wi];
            if !wr.alive || wr.mounted {
                continue;
            }
            let area: f32 = wr.pieces.iter().map(|h| self.pieces[h].m.area).sum::<f32>() * 0.25;
            let b = &mut self.world.bodies[wr.rb];
            if !b.is_dynamic() {
                continue;
            }
            b.reset_forces(false);
            if calm || b.is_sleeping() {
                continue;
            }
            let rel = w - b.linvel();
            let f = rel * (RHO_CD * area * rel.length());
            // never more than would bring the body to the wind's speed within one step (stable for tiny chips)
            let cap = b.mass() * rel.length() / DT;
            let f = if f.length() > cap { f * (cap / f.length()) } else { f };
            b.add_force(f, false);
        }
    }

    pub(crate) fn hull_world(&self, w: &Wrap) -> Vec<Vector> {
        let pose = *self.world.bodies[w.rb].position();
        w.pieces.iter().flat_map(|h| self.pieces[h].hull.iter().map(move |p| pose.transform_point(v(*p)))).collect()
    }

    /// Safety net (the JS Sim.liftFromFloor): a body whose lowest point is deeper under the floor than FLOOR_SINK is put
    /// back on it, and so is a body with a piece lying entirely under the floor (too thin to show, so it would vanish).
    /// The test looks at every piece, not at the body's centre: a body with a sunk piece can have its centre above it.
    fn lift_from_floor(&mut self) {
        for wi in 0..self.bodies.len() {
            let w = &self.bodies[wi];
            if !w.alive {
                continue;
            }
            let pose = *self.world.bodies[w.rb].position();
            let (mut low, mut sunk) = (f32::INFINITY, false);
            for h in &w.pieces {
                let hull = &self.pieces[h].hull;
                if hull.is_empty() {
                    continue;
                }
                let mut top = f32::NEG_INFINITY;
                for p in hull.iter() {
                    let y = pose.transform_point(v(*p)).y;
                    low = low.min(y);
                    top = top.max(y);
                }
                sunk |= top < 0.0;
            }
            if !sunk && low > -FLOOR_SINK {
                continue;
            }
            let b = &mut self.world.bodies[w.rb];
            let (t, lv) = (b.translation(), b.linvel());
            b.set_translation(Vector::new(t.x, t.y - low, t.z), true);
            if lv.y < 0.0 { b.set_linvel(Vector::new(lv.x, 0.0, lv.z), true); }
        }
    }

    fn keep_in_room(&mut self) {
        let (hx, hz, h) = self.room;
        for wi in 0..self.bodies.len() {
            let w = &self.bodies[wi];
            if !w.alive {
                continue;
            }
            let c = self.world.bodies[w.rb].center_of_mass();
            if c.x.abs() <= hx && c.z.abs() <= hz && c.y <= h {
                continue;
            }
            let pts = self.hull_world(w);
            if pts.is_empty() {
                continue;
            }
            let b = &mut self.world.bodies[w.rb];
            let (mut t, mut lv) = (b.translation(), b.linvel());
            for (k, lim) in [(0usize, hx), (2, hz), (1, h)] {
                for s in if k == 1 { vec![1.0f32] } else { vec![1.0, -1.0] } {
                    if s * c[k] <= lim {
                        continue;
                    }
                    let over = pts.iter().map(|p| s * p[k]).fold(f32::NEG_INFINITY, f32::max) - lim;
                    if over > 0.0 { t[k] -= s * over; }
                    if s * lv[k] > 0.0 { lv[k] *= -0.5; }
                }
            }
            b.set_translation(t, true);
            b.set_linvel(lv, true);
        }
    }

    /// The results as things lie now (see `Stats`).
    pub fn stats(&self) -> Stats {
        let rows: Vec<(usize, (f32, usize, f32))> = self.bodies.iter().filter(|w| w.alive).map(|w| {
            let c = self.world.bodies[w.rb].center_of_mass();
            let o = self.objects[w.object].2;
            let m: f32 = w.pieces.iter().map(|h| self.pieces[h].mass).sum();
            (w.object, (m, w.pieces.len(), (c.x - o[0]).hypot(c.z - o[2])))
        }).collect();
        let of = |oi: Option<usize>| Summary::of(&rows.iter().filter(|r| oi.is_none_or(|i| r.0 == i)).map(|r| r.1).collect::<Vec<_>>());
        Stats {
            all: of(None),
            objects: self.objects.iter().enumerate().map(|(i, (id, _, _))| (id.clone(), of(Some(i)))).collect(),
            peak_kinetic_j: self.peak_ke,
            seconds: self.frames.len() as f32 * DT,
        }
    }

    pub fn kinetic_energy(&self) -> f32 {
        self.order.iter().map(|&i| {
            let w = &self.bodies[i];
            let b = &self.world.bodies[w.rb];
            0.5 * b.mass() * (b.linvel().length_squared() + 0.4 * w.radius * w.radius * b.angvel().length_squared())
        }).sum()
    }

    fn sorted_pieces(&self) -> Vec<ColliderHandle> {
        let mut v: Vec<_> = self.pieces.keys().copied().collect();
        v.sort_by(|a, b| self.pieces[a].id.cmp(&self.pieces[b].id));
        v
    }

    fn to_world(&self, body: usize, p: [f32; 3]) -> Vector {
        self.world.bodies[self.bodies[body].rb].position().transform_point(v(p))
    }

    fn impulse(blasts: &[Blast], pc: &Piece, c: Vector) -> Vector {
        let mut j = Vector::ZERO;
        let aproj = pc.m.area * if pc.closed { 0.25 } else { 0.5 };
        for b in blasts {
            let r = c - b.p;
            let d = r.length();
            let n = if d > 1e-6 { r / d } else { b.dir };
            let de = (d - 0.3 * pc.m.radius).max(0.0);
            let mut mag = K_BLAST * b.yld * aproj / (de * de + R0 * R0);
            if b.shaped { mag *= if n.dot(b.dir) > SHAPED_COS { SHAPED_IN } else { SHAPED_OUT }; }
            j += n * mag;
        }
        let (l, cap) = (j.length(), pc.mass.max(MIN_MASS) * V_MAX);
        if l > cap { j * (cap / l) } else { j }
    }

    fn local_kick(&self, blasts: &[Blast], pc: &Piece) -> f32 {
        let pose = *self.world.bodies[self.bodies[pc.body].rb].position();
        let areal = pc.mass / pc.m.area.max(1e-9);
        let mut dv = 0.0;
        for b in blasts {
            let lb = pose.inverse_transform_point(b.p);
            let d2 = pc.hull.iter().map(|h| (v(*h) - lb).length_squared()).fold(f32::INFINITY, f32::min);
            let mut kick = K_BLAST * b.yld * 0.5 / (d2 + R0 * R0);
            if b.shaped {
                let r = pose.transform_point(v(pc.m.centroid)) - b.p;
                let d = if r.length() > 0.0 { r.length() } else { 1.0 };
                kick *= if (r / d).dot(b.dir) > SHAPED_COS { SHAPED_IN } else { SHAPED_OUT };
            }
            dv += kick / areal;
        }
        dv
    }

    /// Fire every charge at once (detonate() in physics.js).
    pub fn detonate(&mut self, charges: &[Charge]) -> usize {
        assert_eq!(self.phase, Phase::Aim);
        let blasts: Vec<Blast> = charges.iter().map(|ch| {
            let id = format!("{}/{}", ch.object, ch.chunk);
            let pc = self.pieces.values().find(|p| p.id == id).unwrap_or_else(|| panic!("charge on unknown chunk {id}"));
            let pose = *self.world.bodies[self.bodies[pc.body].rb].position();
            let d = pose.rotation * -v(ch.normal);
            Blast { p: pose.transform_point(v(ch.point)), dir: d / d.length().max(1e-9), yld: ch.yld, shaped: ch.kind == "shaped" }
        }).collect();
        // 1. impulse on every piece and the plan
        struct Info { col: ColliderHandle, c: Vector, j: Vector, dv: f32, local: f32, k: usize, detach: bool }
        let mut info: Vec<Info> = self.sorted_pieces().into_iter().map(|col| {
            let pc = &self.pieces[&col];
            let c = self.to_world(pc.body, pc.m.centroid);
            let j = Self::impulse(&blasts, pc, c);
            Info { col, c, j, dv: j.length() / pc.mass.max(MIN_MASS), local: self.local_kick(&blasts, pc) / v_fracture(&pc.kind), k: 0, detach: false }
        }).collect();
        let before: Vec<(Vector, Vector, Vector, Pose)> = self.bodies.iter().map(|w| {
            let b = &self.world.bodies[w.rb];
            (b.linvel(), b.angvel(), b.center_of_mass(), *b.position())
        }).collect();
        let alive = self.bodies.iter().filter(|w| w.alive).count();
        let mut budget = MAX_BODIES as i64 - alive as i64;
        let mut strong: Vec<usize> = (0..info.len()).filter(|&i| info[i].dv > V_DETACH || info[i].local > 1.0).collect();
        let id = |s: &Self, i: &Info| s.pieces[&i.col].id.clone();
        strong.sort_by(|&a, &b| info[b].dv.partial_cmp(&info[a].dv).unwrap().then_with(|| id(self, &info[a]).cmp(&id(self, &info[b]))));
        for &i in &strong {
            if self.bodies[self.pieces[&info[i].col].body].pieces.len() > 1 {
                if budget <= 0 { continue; }
                budget -= 1;
            }
            info[i].detach = true;
        }
        let mut by_local = strong.clone();
        by_local.sort_by(|&a, &b| info[b].local.partial_cmp(&info[a].local).unwrap().then_with(|| id(self, &info[a]).cmp(&id(self, &info[b]))));
        for &i in &by_local {
            if !info[i].detach || info[i].local <= 1.0 || budget <= 0 { continue; }
            let kind = &self.pieces[&info[i].col].kind;
            info[i].k = max_split(kind).min(1 + info[i].local.floor() as usize).min(1 + budget as usize);
            budget -= info[i].k as i64 - 1;
        }
        for &i in &strong {
            if info[i].k < 2 && self.bodies[self.pieces[&info[i].col].body].pieces.len() == 1 { info[i].detach = false; }
        }
        // 2. detach and fracture
        let mut damaged: Vec<usize> = info.iter().filter(|it| it.detach).map(|it| self.pieces[&it.col].body).collect();
        damaged.sort_unstable();
        damaged.dedup();
        for it in info.iter().filter(|it| it.detach) {
            let old = self.pieces[&it.col].body;
            let (lv, av, com, pose) = before[old];
            let v_at = lv + av.cross(it.c - com);
            let near = blasts.iter().min_by(|a, b| (a.p - it.c).length().partial_cmp(&(b.p - it.c).length()).unwrap()).unwrap();
            let local_blast = pose.inverse_transform_point(near.p);
            let pc = self.detach(it.col);
            let object = pc.object;
            let parts: Vec<Piece> = if it.k >= 2 {
                // a closed chunk breaks into closed solids (cap faces where it was cut), and so does a fragment of one
                let closed = pc.closed || pc.geom.inner.iter().any(|&b| b);
                let frags = fracture(&pc.geom, [local_blast.x, local_blast.y, local_blast.z], it.k, closed, &mut self.rng[object]);
                if frags.len() < 2 { vec![pc] } else {
                    // The collider is the hull of the whole fragment, cap faces included, so a solid piece collides
                    // as it is drawn. Mass goes by outer surface area (`m.area` leaves the caps out), as before: the
                    // fragments' masses still add up to the chunk's.
                    frags.into_iter().enumerate().map(|(i, (g, m))| {
                        let hull = crate::geom::hull_points(&g, &m, pc.shell.max(MIN_COLLIDER_THICKNESS));
                        Piece { id: format!("{}.{}", pc.id, i), object, chunk: pc.chunk.clone(), kind: pc.kind.clone(), part: pc.part, mass: pc.mass * m.area / pc.m.area,
                            closed: false, hull: Arc::new(hull), geom: Arc::new(g), m, shell: pc.shell, friction: pc.friction, restitution: pc.restitution, body: 0 }
                    }).collect()
                }
            } else { vec![pc] };
            let whole = parts.len() == 1;
            for mut np in parts {
                let rb = self.world.insert_body(RigidBodyBuilder::dynamic().pose(pose).linvel(v_at).angvel(av).ccd_enabled(true)
                    .linear_damping(AIR_DRAG).angular_damping(spin_damping(np.m.radius)));
                let wi = self.bodies.len();
                self.bodies.push(Wrap { rb, object, pieces: vec![], mass0: np.mass, radius: np.m.radius, key: String::new(), alive: true, mounted: false });
                np.body = wi;
                let (mass, radius, centroid) = (np.mass, np.m.radius, np.m.centroid);
                let j = if whole { it.j } else { Self::impulse(&blasts, &np, pose.transform_point(v(centroid))) };
                self.attach(np, true);
                let cn = self.to_world(wi, centroid);
                let b = &mut self.world.bodies[rb];
                b.apply_impulse_at_point(j, cn, true);
                let spin = (0.5 * j.length() / mass.max(MIN_MASS) / radius.max(0.01)).min(MAX_SPIN);
                let rng = &mut self.rng[object];
                let r: [f32; 3] = std::array::from_fn(|_| (rng.next() as f32 - 0.5) * spin);
                b.set_angvel(av + v(r), true);
            }
        }
        // a body that lost chunks may have bared colliders that were inside it: they take part in contacts again, as if
        // created now (so the filter ignores the ones overlapping a fragment of the same object)
        if self.skip_covered {
            for wi in damaged {
                let handles = self.bodies[wi].pieces.clone();
                let active: Vec<bool> = handles.iter().map(|h| self.world.colliders[*h].collision_groups() != InteractionGroups::none()).collect();
                let flags = cover::covered(&self.solids(&handles), Some(&active));
                for ((h, covered), active) in handles.iter().zip(flags).zip(active) {
                    if covered || active {
                        continue;
                    }
                    self.world.colliders[*h].set_collision_groups(InteractionGroups::all());
                    self.world.colliders[*h].set_active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS);
                    if let Some(born) = self.filter.info.get_mut(h) {
                        born.1 = self.steps;
                    }
                }
            }
        }
        // 3. pieces that stay push their body; joints snap
        let mut kick: HashMap<usize, Vector> = HashMap::new();
        let stay: Vec<&Info> = info.iter().filter(|it| !it.detach && it.dv != 0.0 && self.pieces.contains_key(&it.col)).collect();
        for it in &stay { *kick.entry(self.pieces[&it.col].body).or_insert(Vector::ZERO) += it.j; }
        let mass_of = |s: &Self, w: usize| s.bodies[w].pieces.iter().map(|h| s.pieces[h].mass).sum::<f32>();
        // hung bodies hold unless the kick is strong or their mount was blown off; then they fall like any other
        for wi in 0..self.bodies.len() {
            if !self.bodies[wi].mounted || self.bodies[wi].pieces.is_empty() {
                continue;
            }
            let dv = kick.get(&wi).copied().unwrap_or(Vector::ZERO) / mass_of(self, wi).max(1e-6);
            if mass_of(self, wi) >= JOINT_KEEP_MASS * self.bodies[wi].mass0 && dv.length() <= V_UNMOUNT {
                kick.remove(&wi);
                continue;
            }
            self.bodies[wi].mounted = false;
            let rb = self.bodies[wi].rb;
            self.world.bodies[rb].set_body_type(RigidBodyType::Dynamic, true);
            self.world.bodies[rb].recompute_mass_properties_from_colliders(&self.world.colliders);
        }
        for it in &stay {
            let rb = self.bodies[self.pieces[&it.col].body].rb;
            self.world.bodies[rb].apply_impulse_at_point(it.j, it.c, true);
        }
        let dv_of = |s: &Self, w: usize| kick.get(&w).copied().unwrap_or(Vector::ZERO) / mass_of(s, w).max(1e-6);
        let intact = |s: &Self, w: usize| mass_of(s, w) >= JOINT_KEEP_MASS * s.bodies[w].mass0;
        let joints = std::mem::take(&mut self.joints);
        for j in joints {
            if self.bodies[j.a].pieces.is_empty() || self.bodies[j.b].pieces.is_empty() {
                continue;
            }
            if intact(self, j.a) && intact(self, j.b) && (dv_of(self, j.a) - dv_of(self, j.b)).length() <= V_JOINT_BREAK {
                self.joints.push(j);
            } else {
                self.world.remove_impulse_joint(j.handle);
            }
        }
        for wi in 0..self.bodies.len() {
            if self.bodies[wi].alive && self.bodies[wi].pieces.is_empty() {
                self.world.remove_body(self.bodies[wi].rb);
                self.bodies[wi].alive = false;
            }
        }
        // 4. start recording
        for w in self.bodies.iter_mut().filter(|w| w.alive) {
            let mut ids: Vec<&String> = w.pieces.iter().map(|h| &self.pieces[h].id).collect();
            ids.sort();
            w.key = ids[0].clone();
            w.radius = w.pieces.iter().map(|h| self.pieces[h].m.radius).fold(0.0, f32::max);
        }
        let mut order: Vec<usize> = (0..self.bodies.len()).filter(|&i| self.bodies[i].alive).collect();
        order.sort_by(|&a, &b| self.bodies[a].key.cmp(&self.bodies[b].key));
        self.order = order;
        self.phase = Phase::Live;
        let ke = self.kinetic_energy();
        self.peak_ke = ke;
        self.record();
        blasts.len()
    }

    fn record(&mut self) {
        let f = self.order.iter().map(|&i| {
            let b = &self.world.bodies[self.bodies[i].rb];
            let (t, q) = (b.translation(), b.rotation());
            [t.x, t.y, t.z, q.x, q.y, q.z, q.w]
        }).collect();
        self.frames.push(f);
    }

    /// Switch to `seed` before detonation: only detonate() draws random numbers, so the run then equals a fresh
    /// build with that seed (reseed in physics.js).
    pub fn reseed(&mut self, seed: u32) {
        assert_eq!(self.phase, Phase::Aim);
        self.seed = seed;
        self.rng = self.objects.iter().map(|(id, _, _)| rng_for(seed, id)).collect();
    }

    pub fn seed(&self) -> u32 {
        self.seed
    }

    /// Settled copy to run again from (the JS version uses a Rapier snapshot). Pipelines and CCD solver hold no
    /// state between steps, so they are created fresh; everything else is cloned.
    pub fn snapshot(&self) -> Sim {
        assert_eq!(self.phase, Phase::Aim);
        let w = &self.world;
        let world = PhysicsWorld {
            gravity: w.gravity,
            integration_parameters: w.integration_parameters,
            physics_pipeline: PhysicsPipeline::new(),
            collision_pipeline: CollisionPipeline::new(),
            islands: w.islands.clone(),
            broad_phase: w.broad_phase.clone(),
            narrow_phase: w.narrow_phase.clone(),
            bodies: w.bodies.clone(),
            colliders: w.colliders.clone(),
            impulse_joints: w.impulse_joints.clone(),
            multibody_joints: w.multibody_joints.clone(),
            soft_bodies: w.soft_bodies.clone(),
            ccd_solver: CCDSolver::new(),
        };
        let f = &self.filter;
        Sim {
            world,
            steps: self.steps,
            phase: self.phase,
            bodies: self.bodies.clone(),
            pieces: self.pieces.clone(),
            joints: self.joints.clone(),
            skip_covered: self.skip_covered,
            filter: Filter { info: f.info.clone(), statics: f.statics.clone(), ignored: Mutex::new(f.ignored.lock().unwrap().clone()), steps: f.steps },
            objects: self.objects.clone(),
            room: self.room,
            order: self.order.clone(),
            peak_ke: self.peak_ke,
            quiet: self.quiet,
            rng: self.objects.iter().map(|(id, _, _)| rng_for(self.seed, id)).collect(),
            live_frames: self.live_frames,
            settle_steps: self.settle_steps,
            frames: vec![],
            seed: self.seed,
            weather: self.weather,
        }
    }

    pub fn alive_bodies(&self) -> usize {
        self.bodies.iter().filter(|w| w.alive).count()
    }

    /// Hash of every body pose (f32 bits), in `order`: compares two runs bit for bit.
    pub fn pose_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut eat = |x: f32| { h ^= x.to_bits() as u64; h = h.wrapping_mul(0x100000001b3); };
        for &i in &self.order {
            let b = &self.world.bodies[self.bodies[i].rb];
            let (t, q) = (b.translation(), b.rotation());
            for x in [t.x, t.y, t.z, q.x, q.y, q.z, q.w] { eat(x); }
        }
        h
    }

    /// Lowest point of the hull of each object's heaviest body (to compare rest poses).
    pub fn object_min_y(&self) -> Vec<(String, f32)> {
        self.objects.iter().enumerate().map(|(oi, (id, _, _))| {
            let y = self.bodies.iter().filter(|w| w.alive && w.object == oi).flat_map(|w| self.hull_world(w)).map(|p| p.y).fold(f32::INFINITY, f32::min);
            (id.clone(), y)
        }).collect()
    }

    /// The charge spec the web tests use: chunk surface vertex nearest its centroid, with its normal.
    pub fn charge_at(&self, object: &str, chunk: &str, kind: &str, yld: f32) -> Charge {
        let id = format!("{object}/{chunk}");
        let pc = self.pieces.values().find(|p| p.id == id).unwrap();
        let c = pc.m.centroid;
        let best = (0..pc.geom.vertex_count()).min_by(|&a, &b| {
            let d = |i: usize| { let p = pc.geom.vertex(i); (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2) };
            d(a).partial_cmp(&d(b)).unwrap()
        }).unwrap();
        Charge { object: object.into(), chunk: chunk.into(), point: pc.geom.vertex(best), normal: pc.geom.normal(best), kind: kind.into(), yld, inside: false }
    }
}

const SHAPED_COS: f32 = 0.866_025_4; // cos 30 degrees
const SHAPED_IN: f32 = 3.0;
const SHAPED_OUT: f32 = 0.15;

struct Blast {
    p: Vector,
    dir: Vector,
    yld: f32,
    shaped: bool,
}
