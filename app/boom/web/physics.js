// Simulation of one scene: Rapier world, pieces, joints, detonation, recording and statistics.
//
// Bodies start in the asset's own frame (glTF Y-up) placed at the object's pose, so a piece's geometry, collider and
// mesh all share one local frame: the rigid body's. Everything is deterministic for a given scene (seed + charges):
// fixed time step, seeded randomness per object, sorted iteration, and Rapier's deterministic build.
import { MIN_COLLIDER_THICKNESS, coveredHulls, flatNormal, fracture, hullPoints, simplifyHull } from "./fracture.js";
import { rngFor } from "./rng.js";
import { pieceId, roomOf } from "./scene.js";

export const DT = 1 / 120;              // s, fixed step
export const MAX_SETTLE_STEPS = 600;    // before the player aims, objects settle on the ground (at most 5 s)
// Settling only (the explosion runs with the normal settings). A resting pile converges with extra internal PGS
// iterations; free joints (a pendulum-like knob swings for ever) get damped; and a group of touching objects whose
// bodies all stay this slow for REST_STEPS is put to sleep as a whole, so a body rocking on a curved edge by a few mm/s
// does not keep the scene settling until MAX_SETTLE_STEPS. Never part of a group: a jointed object put half asleep
// comes apart, and a sleeping TV under an awake one kept the impulses of their contact as a stale velocity, which then
// dragged the TV on top along like a conveyor belt (a stack of four never came to rest).
const SETTLE_PGS_ITERATIONS = 4;
// Stiffer contacts while settling (Rapier's default is 30 Hz): objects placed slightly into each other (the UI stacks
// TVs a few mm too close) are pushed apart before they start rocking, and a tall stack sags less. Only a setter exists,
// so the default is restored by value.
const SETTLE_CONTACT_HZ = 60, CONTACT_HZ = 30;
const SETTLE_JOINT_DAMPING = 3;
const REST_SPEED = 0.05, REST_SPIN = 0.5, REST_STEPS = 30;  // m/s, rad/s, steps
export const MAX_BODIES = 300;          // debris budget for the whole scene
export const MAX_LIVE_STEPS = 12 * 120; // the explosion is over after 12 s even if something still moves
const LIVE_REST_SPEED = 0.1;            // m/s, the explosion: Unity's default sleep threshold (0.5 v^2 = 0.005 J/kg)
const QUIET_STEPS = 60;                 // steps: settling (total energy tiny) and the explosion (every body at rest) are over after this long
// The explosion is over when every dynamic body is at rest for QUIET_STEPS steps: asleep (Rapier's per-body rule, as in
// Unity, PhysX, Roblox ...) or slower than LIVE_REST_SPEED. Judged per body, whatever its mass; the total energy is no test:
// light pieces in flight carry too little of it next to a heavy body or a big blast. The speed alone (not the spin) is
// the second test because 20 g shards lying flat on the floor keep spinning in place for ever (solver jitter) and
// that would keep their whole contact group awake until the time limit. The step window covers the top of a toss.
export const K_BLAST = 20;                   // impulse scale: J = K * yield * projected area / (r^2 + R0^2)
export const R0 = 0.1;                     // m, softens the 1/r^2 peak at the charge
const V_MAX = 20;                       // m/s, cap on the speed a blast can give a piece (keeps debris in view)
const AIR_DRAG = 0.1;
const MIN_MASS = 0.02;                  // kg: lighter pieces are simulated this heavy (huge mass ratios make the solver
                                        // jitter, e.g. a 2 g screw squeezed under a 10 kg panel)
const SOLVER_ITERATIONS = 8;
const MAX_SPIN = 40;                    // rad/s                   // linear damping of flying debris
const V_DETACH = 1.5;                   // m/s, a chunk this fast leaves its rigid body
const V_UNMOUNT = 1.5;                  // m/s, a kick this strong tears a hung object off its wall / the ceiling
const V_JOINT_BREAK = 3;                // m/s, relative speed at which a joint snaps
const JOINT_KEEP_MASS = 0.9;            // a joint also fails when either body keeps less than this share of its mass
const FLOOR_SINK = 0.05;                // m: a body whose lowest point is deeper under the floor than this is lifted out
const WALL = 0.5;                       // m, half thickness of the floor, walls and ceiling (thick: fast debris cannot skip them)
const SAFE_SPEED = 40, SAFE_SPIN = 120; // m/s, rad/s: hard limits that keep a solver blow-up from ruining a run
const MAX_SPLIT = { glass: 24, other: 10 };  // most pieces one chunk breaks into
export const SHAPED_COS = Math.cos(Math.PI / 6), SHAPED_IN = 3, SHAPED_OUT = 0.15;  // shaped charge: 30 degree cone
// Speed (m/s) a blast must give a chunk of each material kind to break it (glass breaks easily, rubber hardly).
export const V_FRACTURE = { glass: 3, plastic: 8, other: 12, metal: 25, fabric: 30, rubber: 40 };

// ---------------------------------------------------------------- small vector helpers ([x, y, z] arrays)
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const arr = (v) => [v.x, v.y, v.z];
const vec = (a) => ({ x: a[0], y: a[1], z: a[2] });
const byKey = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
const spinDamping = (radius) => (radius < 0.03 ? 1.0 : radius < 0.1 ? 0.3 : 0.05);
const streams = (scene) => new Map(scene.objects.map((o) => [o.id, rngFor(scene.seed, o.id)]));  // per object

const NO_CONTACTS = 0, ALL_CONTACTS = 0xffffffff;  // collision groups (memberships << 16 | filter)
/** Collider points of fragment `f` ({geom, m}) of a chunk of part `part`: {points (see hullPoints), hull (vertices of
 *  the simplified hull)}. */
function fragmentHull(f, part) {
  const points = hullPoints(f.geom, f.m, Math.max(part.shell_m, MIN_COLLIDER_THICKNESS));
  return { points, hull: simplifyHull(points, f.m.radius, flatNormal(f.m)).points };
}

/** Hamilton product a * b of quaternions given as {x, y, z, w} or [x, y, z, w]; returns {x, y, z, w}. */
function quatMul(a, b) {
  const [ax, ay, az, aw] = Array.isArray(a) ? a : [a.x, a.y, a.z, a.w], [bx, by, bz, bw] = Array.isArray(b) ? b : [b.x, b.y, b.z, b.w];
  const n = Math.hypot(bx, by, bz, bw);  // rot is normalised here so rounding in stored poses cannot skew the body
  const [x, y, z, w] = [bx / n, by / n, bz / n, bw / n];
  return { x: aw * x + ax * w + ay * z - az * y, y: aw * y - ax * z + ay * w + az * x,
    z: aw * z + ax * y - ay * x + az * w, w: aw * w - ax * x - ay * y - az * z };
}

/** Rotate vector v by quaternion q ({x, y, z, w}). */
function rotate(q, v) {
  const tx = 2 * (q.y * v[2] - q.z * v[1]), ty = 2 * (q.z * v[0] - q.x * v[2]), tz = 2 * (q.x * v[1] - q.y * v[0]);
  return [v[0] + q.w * tx + (q.y * tz - q.z * ty), v[1] + q.w * ty + (q.z * tx - q.x * tz), v[2] + q.w * tz + (q.x * ty - q.y * tx)];
}
const toWorld = (rb, p) => add(rotate(rb.rotation(), p), arr(rb.translation()));
function toLocal(rb, p) {
  const q = rb.rotation();
  return rotate({ x: -q.x, y: -q.y, z: -q.z, w: q.w }, sub(p, arr(rb.translation())));
}
/** World y of the local point (x, y, z) of a body with rotation q and translation t (no allocation: a hot loop). */
function worldY(q, t, x, y, z) {
  const tx = 2 * (q.y * z - q.z * y), ty = 2 * (q.z * x - q.x * z);
  return t.y + y + q.w * ty + (q.z * tx - q.x * (2 * (q.x * y - q.y * x)));
}
/** Largest distance from a body's origin to a point of its hulls. Rotation keeps distances, so no point of the body
 *  lies lower than translation.y - reach. */
function hullReach(w) {
  let r = 0;
  for (const p of w.pieces) for (let i = 2; i < p.hull.length; i += 3) r = Math.max(r, Math.hypot(p.hull[i - 2], p.hull[i - 1], p.hull[i]));
  return r;
}

export class Sim {
  /** scene: see scene.js; assets: asset name -> data from assets.js. Builds the world and lets it settle; or, given
   *  `settled` (snapshot() of a Sim of the same objects and room), restores that settled world instead. Settling uses
   *  neither the seed nor the charges, and a restored world steps exactly like the original. */
  constructor(R, scene, assets, settled = null) {
    this.R = R;
    this.scene = scene;
    this.world = settled ? R.World.restoreSnapshot(settled.world) : new R.World({ x: 0, y: -9.81, z: 0 });
    if (!this.world) throw new Error("could not restore the settled world");
    this.world.timestep = DT;
    this.world.integrationParameters.numSolverIterations = SOLVER_ITERATIONS;
    this.steps = 0;
    this.spawn = new Map();     // collider handle -> step it was created at
    this.ignored = new Set();   // collider pairs that overlapped when created: never collide (see filterPair)
    this.pieceOf = new Map();   // collider handle -> piece
    this.bodies = new Map();    // rigid-body handle -> {rb, objectId, path, pieces}
    this.joints = [];           // {joint, a, b, name}
    this.objects = new Map();   // object id -> {origin, asset}
    this.rng = streams(scene);
    this.quiet = 0;
    this.phase = "settle";      // settle -> aim -> live -> done
    this.frames = [];           // after detonation: Float32Array per step, 7 floats (pos, quat) per body in `order`
    this.order = [];
    this.peakKE = 0;
    this.events = new R.EventQueue(true);  // Rapier only runs the hooks when step() also gets an event queue
    this.hooks = {
      filterContactPair: (c1, c2) => this.filterPair(c1, c2),
      filterIntersectionPair: () => true,
    };
    this.statics = new Set();   // collider handles of the floor, walls and ceiling: they always collide
    if (settled) this.adopt(settled, assets);
    else {
      this.buildRoom(roomOf(scene));
      for (const o of scene.objects) this.addObject(o, assets[o.asset]);
    }
    this.order = [...this.bodies.values()];
    for (const w of this.order) w.radius = Math.max(...w.pieces.map((p) => p.m.radius));
    if (!settled) this.settle();
    this.phase = "aim";
  }

  /** Let the new objects come to rest. Deterministic: the same scene always takes the same steps. */
  settle() {
    const ip = this.world.integrationParameters, pgs = ip.numInternalPgsIterations;
    ip.numInternalPgsIterations = SETTLE_PGS_ITERATIONS;
    ip.contact_natural_frequency = SETTLE_CONTACT_HZ;
    for (const j of this.joints) {
      if (j.damping !== null && j.damping < SETTLE_JOINT_DAMPING) j.joint.configureMotorVelocity(0, SETTLE_JOINT_DAMPING);
    }
    const objects = new Map();  // object id -> its dynamic bodies (a hung object's mount is fixed)
    for (const w of this.order) if (w.rb.isDynamic()) (objects.get(w.objectId) ?? objects.set(w.objectId, []).get(w.objectId)).push(w);
    const still = new Map(), atRest = (w) => len(arr(w.rb.linvel())) < REST_SPEED && len(arr(w.rb.angvel())) < REST_SPIN;
    let quiet = 0;
    while (this.steps < MAX_SETTLE_STEPS && quiet < QUIET_STEPS) {
      this.tick();
      let moving = false, ready = false;
      for (const [id, ws] of objects) {
        if (ws.every((w) => w.rb.isSleeping())) { still.set(id, 0); continue; }  // woken later: counts again from 0
        still.set(id, ws.every(atRest) ? (still.get(id) ?? 0) + 1 : 0);
        if (still.get(id) < REST_STEPS) moving = true;
        else ready = true;
      }
      if (ready) {  // the groups only when one may fall asleep (finding them costs about as much as a step)
        for (const ids of this.touchingGroups(objects)) {
          const ws = ids.flatMap((id) => objects.get(id));
          const asleep = (id) => objects.get(id).every((w) => w.rb.isSleeping());  // a sleeping member counts as at rest
          if (ids.every(asleep) || ids.some((id) => !asleep(id) && still.get(id) < REST_STEPS)) continue;
          for (const w of ws) { w.rb.setLinvel(vec([0, 0, 0]), false); w.rb.setAngvel(vec([0, 0, 0]), false); w.rb.sleep(); }
        }
        moving ||= [...objects.values()].some((ws) => !ws.every((w) => w.rb.isSleeping()));
      }
      if (!moving) break;
      quiet = this.record(false) < 1e-4 ? quiet + 1 : 0;
    }
    ip.numInternalPgsIterations = pgs;
    ip.contact_natural_frequency = CONTACT_HZ;
    for (const j of this.joints) {  // back to the asset's own drive; a joint without one gets a motor that cannot push
      if (j.damping === null || j.damping >= SETTLE_JOINT_DAMPING) continue;
      if (j.damping > 0) j.joint.configureMotorVelocity(0, j.damping);
      else j.joint.setMotorMaxForce(0);
    }
  }

  /** The objects (ids of `objects`: id -> dynamic bodies) in groups that touch each other, directly or through others
   *  (contacts with points between their colliders; the room does not join them), in a fixed order. */
  touchingGroups(objects) {
    const ids = [...objects.keys()].sort(byKey), root = new Map(ids.map((id) => [id, id]));
    const find = (id) => { while (root.get(id) !== id) id = root.get(id); return id; };
    for (const id of ids) {
      for (const w of objects.get(id)) {
        for (const p of w.pieces) {
          if (p.collider.collisionGroups() === NO_CONTACTS) continue;
          this.world.contactPairsWith(p.collider, (o) => {
            const other = this.pieceOf.get(o.handle)?.objectId;
            if (other === undefined || other === id || !root.has(other) || find(id) === find(other)) return;
            let touching = false;
            this.world.contactPair(p.collider, o, (m) => { touching ||= m.numContacts() > 0; });
            if (!touching) return;
            const a = find(id), b = find(other);
            if (a !== b) root.set(a < b ? b : a, a < b ? a : b);
          });
        }
      }
    }
    const groups = new Map();
    for (const id of ids) (groups.get(find(id)) ?? groups.set(find(id), []).get(find(id))).push(id);
    return [...groups.values()];
  }

  free() { this.events.free(); this.world.free(); }

  /** Switch the scene to `seed` before detonation. Only detonate() draws random numbers, so this run then equals a
   *  fresh build with that seed. */
  reseed(seed) {
    if (this.phase !== "aim") throw new Error(`cannot reseed in phase ${this.phase}`);
    this.scene.seed = seed;
    this.rng = streams(this.scene);
  }

  /** The settled world and the bookkeeping that goes with it (handles are kept by Rapier's snapshot). Only before
   *  detonation; pass it to the constructor to skip building and settling the same objects again. */
  snapshot() {
    if (this.phase !== "aim") throw new Error(`cannot snapshot in phase ${this.phase}`);
    const index = new Map(this.order.map((w, i) => [w, i]));
    return {
      world: this.world.takeSnapshot(), steps: this.steps, room: { ...this.room }, ground: this.ground.handle,
      statics: [...this.statics], spawn: [...this.spawn], ignored: [...this.ignored],
      bodies: this.order.map((w) => ({ handle: w.rb.handle, objectId: w.objectId, path: w.path, mass0: w.mass0, mounted: w.mounted,
        pieces: w.pieces.map((p) => [p.collider.handle, p.chunk]) })),
      joints: this.joints.map((j) => ({ handle: j.joint.handle, a: index.get(j.a), b: index.get(j.b), name: j.name })),
    };
  }

  /** Rebuild the bookkeeping of snapshot `s` around the restored world (the counterpart of buildRoom + addObject). */
  adopt(s, assets) {
    const W = this.world;
    Object.assign(this, { steps: s.steps, room: { ...s.room }, ground: W.getCollider(s.ground) });
    this.statics = new Set(s.statics);
    this.spawn = new Map(s.spawn);
    this.ignored = new Set(s.ignored);
    for (const o of this.scene.objects) this.objects.set(o.id, { origin: o.pose.pos, asset: assets[o.asset] });
    const wraps = s.bodies.map((b) => {
      const w = { rb: W.getRigidBody(b.handle), objectId: b.objectId, path: b.path, pieces: [], mass0: b.mass0, mounted: b.mounted };
      this.bodies.set(b.handle, w);
      const A = this.objects.get(b.objectId).asset;
      for (const [handle, node] of b.pieces) this.bind(this.chunkPiece(b.objectId, A, node), W.getCollider(handle), w);
      return w;
    });
    this.joints = s.joints.map((j) => ({ joint: W.getImpulseJoint(j.handle), a: wraps[j.a], b: wraps[j.b], name: j.name }));
  }

  /** Floor, four walls and a ceiling: a closed box that keeps every piece in the room. */
  buildRoom(room) {
    const R = this.R, [sx, sz] = room.size_m, H = room.height_m, hx = sx / 2, hz = sz / 2;
    this.room = { hx, hz, H };
    const box = (x, y, z, ex, ey, ez, friction) => {
      const rb = this.world.createRigidBody(R.RigidBodyDesc.fixed().setTranslation(x, y, z));
      const c = this.world.createCollider(R.ColliderDesc.cuboid(ex, ey, ez).setFriction(friction).setRestitution(0.1), rb);
      this.statics.add(c.handle);
      return c;
    };
    this.ground = box(0, -WALL, 0, 1000, WALL, 1000, 0.8);  // as large as before the room existed: same contacts, same runs
    box(0, H + WALL, 0, hx + 2 * WALL, WALL, hz + 2 * WALL, 0.5);           // ceiling
    box(hx + WALL, H / 2, 0, WALL, H / 2 + 2 * WALL, hz + 2 * WALL, 0.5);   // walls
    box(-hx - WALL, H / 2, 0, WALL, H / 2 + 2 * WALL, hz + 2 * WALL, 0.5);
    box(0, H / 2, hz + WALL, hx + 2 * WALL, H / 2 + 2 * WALL, WALL, 0.5);
    box(0, H / 2, -hz - WALL, hx + 2 * WALL, H / 2 + 2 * WALL, WALL, 0.5);
  }

  // Convex hulls of neighbouring pieces overlap (a back cover's hull contains the electronics behind it). Pairs whose
  // bounding boxes overlap right when a piece is created would be pushed apart violently, so they never collide.
  filterPair(c1, c2) {
    const ok = this.R.SolverFlags.COMPUTE_IMPULSE;
    if (this.statics.has(c1) || this.statics.has(c2)) return ok;
    if (this.pieceOf.get(c1)?.objectId !== this.pieceOf.get(c2)?.objectId) return ok;  // stacked objects touch
    const key = c1 < c2 ? `${c1}:${c2}` : `${c2}:${c1}`;
    if (this.ignored.has(key)) return null;
    const born = Math.max(this.spawn.get(c1) ?? -10, this.spawn.get(c2) ?? -10);
    if (this.steps - born <= 1) { this.ignored.add(key); return null; }
    return ok;
  }

  addObject(o, A) {
    const R = this.R, yaw = ((o.pose.yaw || 0) * Math.PI) / 180;
    let q = { x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) };
    const [lo, hi] = A.physics.bbox, rot = o.pose.rot;
    if (rot) q = quatMul(q, rot);  // orientation = q_yaw(yaw) * rot
    const c = rotate(q, [(lo[0] + hi[0]) / 2, rot ? (lo[1] + hi[1]) / 2 : 0, (lo[2] + hi[2]) / 2]);  // footprint centre -> pose.pos
    let minY = lo[1];
    if (rot) {  // tilted: the lowest point is a corner of the rotated bounding box
      minY = Math.min(...[lo, hi].flatMap((X) => [lo, hi].flatMap((Y) => [lo, hi].map((Z) => rotate(q, [X[0], Y[1], Z[2]])[1]))));
    }
    const t = [o.pose.pos[0] - c[0], o.pose.pos[1] - minY + 0.002, o.pose.pos[2] - c[2]];
    this.objects.set(o.id, { origin: o.pose.pos, asset: A });
    const wraps = A.physics.bodies.map((b) => {
      const rb = this.world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(...t).setRotation(q)
        .setAngularDamping(0.05));
      const w = { rb, objectId: o.id, path: b.path, pieces: [] };
      this.bodies.set(rb.handle, w);
      for (const node of b.chunks) {
        const piece = this.chunkPiece(o.id, A, node);
        this.attach(piece, w, A.physics.bodies.length > 1);
        if (this.scene.skip_covered !== false && A.covered(node)) piece.collider.setCollisionGroups(NO_CONTACTS);  // inside the body: see coveredHulls (scene.skip_covered = false: every collider takes part)
      }
      w.mass0 = w.pieces.reduce((s, p) => s + p.mass, 0);
      return w;
    });
    if (o.pose.mount) {  // hung on a wall / the ceiling: its heaviest body is held rigidly until a blast tears it off
      const w = wraps.reduce((a, b) => (b.mass0 > a.mass0 ? b : a));
      w.mounted = true;
      w.rb.setBodyType(R.RigidBodyType.Fixed, true);
    }
    for (const j of A.physics.joints) {
      if (j.body0 < 0 || j.body1 < 0) continue;  // joints to the world do not occur in the assets used so far
      const a = vec(j.anchor);
      let data;
      if (j.type === "revolute") data = R.JointData.revolute(a, a, vec(j.axis));
      else if (j.type === "prismatic") data = R.JointData.prismatic(a, a, vec(j.axis));
      else data = R.JointData.fixed(a, { x: 0, y: 0, z: 0, w: 1 }, a, { x: 0, y: 0, z: 0, w: 1 });
      if (j.limits) { data.limitsEnabled = true; data.limits = j.limits; }
      const joint = this.world.createImpulseJoint(data, wraps[j.body0].rb, wraps[j.body1].rb, true);
      joint.setContactsEnabled(false);
      const damping = j.type === "fixed" ? null : Math.max(j.drive?.damping ?? 0, 0);  // null: no free axis to damp
      if (damping > 0) joint.configureMotorVelocity(0, damping);
      this.joints.push({ joint, a: wraps[j.body0], b: wraps[j.body1], name: `${o.id}/${j.name}`, damping });
    }
  }

  chunkPiece(objectId, A, node) {
    const ch = A.chunks.get(node);
    return {
      id: pieceId(objectId, node), objectId, chunk: node, part: ch.part, geom: ch.geom, m: ch.m, mass: ch.rec.mass,
      closed: ch.rec.closed, hull: A.hull(node), points: A.points(node), shape: A.collider(node),
      geometry: ch.geometry, material: ch.material, bodyPath: ch.bodyPath,
    };
  }

  /** filtered: run filterPair for this collider's contacts. Only needed where two bodies of one object can touch (an
   *  object of several bodies, and fragments): Rapier calls the hook for a pair when either collider asks for it, from
   *  WASM into JS on every step, which made two stacked TVs (~13 000 overlapping hull pairs) cost 9 ms a step. */
  attach(piece, w, filtered = true) {
    const R = this.R, part = piece.part;
    let desc = R.ColliderDesc.convexHull(piece.hull);
    if (!desc) {  // degenerate point set (a line): use its bounding box, at least as thick as the shell
      const { lo, hi } = piece.m, h = (k) => Math.max((hi[k] - lo[k]) / 2, part.shell_m / 2);
      desc = R.ColliderDesc.cuboid(h(0), h(1), h(2)).setTranslation(...lo.map((v, k) => (v + hi[k]) / 2));
    }
    desc.setMass(Math.max(piece.mass, MIN_MASS)).setFriction(part.friction).setRestitution(part.restitution);
    if (filtered) desc.setActiveHooks(R.ActiveHooks.FILTER_CONTACT_PAIRS);
    const col = this.world.createCollider(desc, w.rb);
    this.bind(piece, col, w);
    this.spawn.set(col.handle, this.steps);
  }

  bind(piece, col, w) {
    piece.collider = col;
    piece.body = w;
    w.pieces.push(piece);
    this.pieceOf.set(col.handle, piece);
  }

  detach(piece) {
    const w = piece.body;
    this.pieceOf.delete(piece.collider.handle);
    this.world.removeCollider(piece.collider, true);
    w.pieces.splice(w.pieces.indexOf(piece), 1);
    piece.collider = null;
    piece.body = null;
  }

  pieces() { return [...this.pieceOf.values()].sort((a, b) => byKey(a.id, b.id)); }
  pieceById(id) { return this.pieces().find((p) => p.id === id) || null; }

  tick() {
    this.world.step(this.events, this.hooks);
    this.steps++;
    this.liftFromFloor();
    this.keepInRoom();
    if (this.phase === "live") {
      for (const w of this.order) this.limitSpeed(w.rb);
      this.record();
      this.quiet = this.order.every((w) => w.rb.isSleeping() || w.rb.isFixed() || len(arr(w.rb.linvel())) < LIVE_REST_SPEED) ? this.quiet + 1 : 0;
      if (this.frames.length > MAX_LIVE_STEPS || this.quiet >= QUIET_STEPS) this.phase = "done";
    }
  }

  /** Safety net: a thin, tilted hull can lose its ground contact (the manifold flips between the plate's ends and the
   *  solver pushes with ~0 impulse) and then falls through the 0.5 m floor. Such a body is put back on the floor and
   *  stops falling. A body is also lifted when one of its pieces lies entirely under the floor: a thin piece sunk that
   *  far is invisible. The early out uses the body's reach, not its centre: a body with a sunk piece can have its
   *  centre well above the floor, and only bodies that can reach below it are checked. */
  liftFromFloor() {
    for (const w of this.bodies.values()) {
      const t = w.rb.translation();
      w.reach ??= hullReach(w);  // pieces only leave a body after detonation, so the cached bound stays valid
      if (t.y - w.reach > 0) continue;
      const q = w.rb.rotation();
      let low = Infinity, sunk = false;
      for (const p of w.pieces) {
        if (!p.hull.length) continue;
        let top = -Infinity;
        for (let i = 2; i < p.hull.length; i += 3) {
          const y = worldY(q, t, p.hull[i - 2], p.hull[i - 1], p.hull[i]);
          low = Math.min(low, y);
          top = Math.max(top, y);
        }
        if (top < 0) sunk = true;
      }
      if (!sunk && low > -FLOOR_SINK) continue;
      const v = w.rb.linvel();
      w.rb.setTranslation({ x: t.x, y: t.y - low, z: t.z }, true);
      if (v.y < 0) w.rb.setLinvel({ x: v.x, y: 0, z: v.z }, true);
    }
  }

  /** Same safety net for the walls and the ceiling: a body whose centre got through one is put back against it, its
   *  speed into the wall reversed and halved. Costs nothing while every centre is inside the room. */
  keepInRoom() {
    const { hx, hz, H } = this.room;
    for (const w of this.bodies.values()) {
      const c = w.rb.worldCom();
      if (Math.abs(c.x) <= hx && Math.abs(c.z) <= hz && c.y <= H) continue;
      const pts = [];
      for (const p of w.pieces) for (let i = 2; i < p.hull.length; i += 3) pts.push(toWorld(w.rb, [p.hull[i - 2], p.hull[i - 1], p.hull[i]]));
      if (!pts.length) continue;
      const t = arr(w.rb.translation()), v = arr(w.rb.linvel());
      // per axis: push back by the deepest point's overshoot (k: axis, lim: wall position, s: side)
      for (const [k, lim] of [[0, hx], [2, hz], [1, H]]) {
        for (const s of k === 1 ? [1] : [1, -1]) {
          if (s * arr(c)[k] <= lim) continue;
          const over = Math.max(...pts.map((p) => s * p[k])) - lim;
          if (over > 0) t[k] -= s * over;
          if (s * v[k] > 0) v[k] *= -0.5;
        }
      }
      w.rb.setTranslation(vec(t), true);
      w.rb.setLinvel(vec(v), true);
    }
  }

  limitSpeed(rb) {
    const v = arr(rb.linvel()), a = arr(rb.angvel()), sv = len(v), sa = len(a);
    if (sv > SAFE_SPEED) rb.setLinvel(vec(scale(v, SAFE_SPEED / sv)), true);
    if (sa > SAFE_SPIN) rb.setAngvel(vec(scale(a, SAFE_SPIN / sa)), true);
  }

  /** Kinetic energy of the bodies in `order`; with keep, also store their poses as a frame. */
  record(keep = true) {
    const f = new Float32Array(this.order.length * 7);
    let ke = 0;
    this.order.forEach((w, i) => {
      const t = w.rb.translation(), q = w.rb.rotation(), v = w.rb.linvel(), a = w.rb.angvel();
      f.set([t.x, t.y, t.z, q.x, q.y, q.z, q.w], i * 7);
      // spin energy approximated with the body treated as a ball of its radius (I ~ 0.4 m r^2)
      ke += 0.5 * w.rb.mass() * (v.x * v.x + v.y * v.y + v.z * v.z + 0.4 * w.radius ** 2 * (a.x * a.x + a.y * a.y + a.z * a.z));
    });
    if (keep) {
      this.frames.push(f);
      this.peakKE = Math.max(this.peakKE, ke);
    }
    return ke;
  }

  /** Blast impulse (N s, world vector) on a piece whose centroid is at world point C. */
  impulse(blasts, piece, C) {
    let J = [0, 0, 0];
    const aproj = piece.m.area * (piece.closed ? 0.25 : 0.5);  // mean projected area of a closed body / a thin shell
    for (const b of blasts) {
      const r = sub(C, b.p), d = len(r);
      const n = d > 1e-6 ? scale(r, 1 / d) : b.dir;
      const de = Math.max(d - 0.3 * piece.m.radius, 0);
      let mag = (K_BLAST * b.yield * aproj) / (de * de + R0 * R0);
      if (b.shaped) mag *= dot(n, b.dir) > SHAPED_COS ? SHAPED_IN : SHAPED_OUT;
      J = add(J, scale(n, mag));
    }
    const L = len(J), cap = Math.max(piece.mass, MIN_MASS) * V_MAX;
    return L > cap ? scale(J, cap / L) : J;
  }

  /** Speed the blast gives the piece's surface closest to it: impulse per area / mass per area. Decides breaking:
   *  a corner charge shatters the glass around it even if the whole panel barely moves. */
  localKick(blasts, piece, rb) {
    const h = piece.points, areal = piece.mass / Math.max(piece.m.area, 1e-9);
    let dv = 0;
    for (const b of blasts) {
      const lb = toLocal(rb, b.p);
      let d2 = Infinity;
      for (let i = 0; i < h.length; i += 3) d2 = Math.min(d2, (h[i] - lb[0]) ** 2 + (h[i + 1] - lb[1]) ** 2 + (h[i + 2] - lb[2]) ** 2);
      let kick = (K_BLAST * b.yield * 0.5) / (d2 + R0 * R0);
      if (b.shaped) {
        const r = sub(toWorld(rb, piece.m.centroid), b.p), d = len(r) || 1;
        kick *= dot(scale(r, 1 / d), b.dir) > SHAPED_COS ? SHAPED_IN : SHAPED_OUT;
      }
      dv += kick / areal;
    }
    return dv;
  }

  /** Fire every charge of the scene at once. */
  detonate() {
    if (this.phase !== "aim") throw new Error(`cannot detonate in phase ${this.phase}`);
    const R = this.R;
    const blasts = (this.scene.charges || []).map((ch) => {
      const piece = this.pieceById(pieceId(ch.object, ch.chunk));
      if (!piece) throw new Error(`charge on unknown chunk ${ch.object}/${ch.chunk}`);
      const rb = piece.body.rb, d = rotate(rb.rotation(), scale(ch.normal, -1));
      return { p: toWorld(rb, ch.point), dir: scale(d, 1 / (len(d) || 1)), yield: ch.yield, shaped: ch.type === "shaped" };
    });
    if (!blasts.length) throw new Error("no charge placed");

    // 1. impulse on every piece, and the plan: which chunks detach, which break into how many pieces
    const info = this.pieces().map((pc) => {
      const C = toWorld(pc.body.rb, pc.m.centroid), J = this.impulse(blasts, pc, C);
      const vf = V_FRACTURE[pc.part.kind] ?? V_FRACTURE.other;
      return { pc, C, J, dv: len(J) / Math.max(pc.mass, MIN_MASS), local: this.localKick(blasts, pc, pc.body.rb) / vf, k: 0, detach: false };
    });
    const before = new Map([...this.bodies.values()].map((w) => [w, {
      v: arr(w.rb.linvel()), av: arr(w.rb.angvel()), com: arr(w.rb.worldCom()), t: w.rb.translation(), q: w.rb.rotation(),
    }]));
    let budget = MAX_BODIES - this.bodies.size;
    // `local` = local kick / breaking speed: above 1 the chunk breaks (and so leaves its body)
    const strong = info.filter((it) => it.dv > V_DETACH || it.local > 1).sort((a, b) => b.dv - a.dv || byKey(a.pc.id, b.pc.id));
    for (const it of strong) {
      if (it.pc.body.pieces.length > 1) { if (budget <= 0) continue; budget--; }
      it.detach = true;
    }
    for (const it of [...strong].sort((a, b) => b.local - a.local || byKey(a.pc.id, b.pc.id))) {
      if (!it.detach || it.local <= 1 || budget <= 0) continue;
      it.k = Math.min(MAX_SPLIT[it.pc.part.kind] ?? MAX_SPLIT.other, 1 + Math.floor(it.local), 1 + budget);
      budget -= it.k - 1;
    }
    // a body's only chunk that does not break just gets pushed with its body: moving it to a new body would drop
    // the body's joints at the detach speed instead of letting the joint rules below decide
    for (const it of strong) if (it.k < 2 && it.pc.body.pieces.length === 1) it.detach = false;

    // 2. detach and fracture
    const damaged = new Set();
    for (const it of info) {
      if (!it.detach) continue;
      const { pc } = it, old = pc.body, st = before.get(old), rng = this.rng.get(pc.objectId);
      damaged.add(old);
      const vAt = add(st.v, cross(st.av, sub(it.C, st.com)));  // velocity of the old body at the chunk
      const near = blasts.reduce((a, b) => (len(sub(b.p, it.C)) < len(sub(a.p, it.C)) ? b : a));
      const localBlast = toLocal(old.rb, near.p);
      this.detach(pc);
      const parts = it.k >= 2 ? this.split(pc, localBlast, it.k, rng) : [pc];
      for (const np of parts) {
        const rb = this.world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(st.t.x, st.t.y, st.t.z)
          .setRotation(st.q).setLinvel(...vAt).setAngvel(vec(st.av)).setCcdEnabled(true)
          .setLinearDamping(AIR_DRAG).setAngularDamping(spinDamping(np.m.radius)));
        const w = { rb, objectId: pc.objectId, path: old.path, pieces: [], mass0: np.mass };
        this.bodies.set(rb.handle, w);
        this.attach(np, w);
        const Cn = toWorld(rb, np.m.centroid), J = np === pc ? it.J : this.impulse(blasts, np, Cn);
        rb.applyImpulseAtPoint(vec(J), vec(Cn), true);
        // tumbling: a random spin whose surface speed is a fraction of the kick (a torque impulse would spin thin
        // slivers absurdly fast around their long axis, where their inertia is tiny)
        const spin = Math.min((0.5 * len(J)) / Math.max(np.mass, MIN_MASS) / Math.max(np.m.radius, 0.01), MAX_SPIN);
        rb.setAngvel(vec(add(st.av, [(rng() - 0.5) * spin, (rng() - 0.5) * spin, (rng() - 0.5) * spin])), true);
      }
    }
    // a body that lost chunks may have bared colliders that were inside it: they take part in contacts again, as if
    // created now (so filterPair ignores the ones overlapping a fragment of the same object)
    for (const w of damaged) {
      const active = w.pieces.map((p) => p.collider.collisionGroups() !== NO_CONTACTS);
      const covered = coveredHulls(w.pieces.map((p) => p.shape), active);
      w.pieces.forEach((p, i) => {
        if (covered[i] || active[i]) return;
        p.collider.setCollisionGroups(ALL_CONTACTS);
        this.spawn.set(p.collider.handle, this.steps);
      });
    }

    // 3. pieces that stay push their body; joints snap when the two sides get very different kicks
    const kick = new Map(), stay = info.filter((it) => !it.detach && it.pc.body && it.dv !== 0);
    for (const it of stay) kick.set(it.pc.body, add(kick.get(it.pc.body) || [0, 0, 0], it.J));
    const massOf = (w) => w.pieces.reduce((s, p) => s + p.mass, 0);
    const dvOf = (w) => scale(kick.get(w) || [0, 0, 0], 1 / Math.max(massOf(w), 1e-6));
    const intact = (w) => massOf(w) >= JOINT_KEEP_MASS * w.mass0;  // its mount was not blown off
    for (const w of this.bodies.values()) {  // hung bodies: torn off by a strong kick or when their mount is blown off
      if (!w.mounted || !w.pieces.length) continue;
      if (intact(w) && len(dvOf(w)) <= V_UNMOUNT) { kick.delete(w); continue; }  // holds: it does not move
      w.mounted = false;
      w.rb.setBodyType(R.RigidBodyType.Dynamic, true);
      w.rb.recomputeMassPropertiesFromColliders();  // else the impulse below acts on the fixed body's infinite mass
    }
    for (const it of stay) it.pc.body.rb.applyImpulseAtPoint(vec(it.J), vec(it.C), true);
    this.joints = this.joints.filter((jw) => {
      if (!jw.a.pieces.length || !jw.b.pieces.length) return false;  // removed with its body below
      if (intact(jw.a) && intact(jw.b) && len(sub(dvOf(jw.a), dvOf(jw.b))) <= V_JOINT_BREAK) return true;
      this.world.removeImpulseJoint(jw.joint, true);
      return false;
    });
    for (const [h, w] of this.bodies) {
      if (!w.pieces.length) { this.world.removeRigidBody(w.rb); this.bodies.delete(h); }
    }

    // 4. start recording
    for (const w of this.bodies.values()) {
      w.key = w.pieces.map((p) => p.id).sort()[0];
      w.radius = Math.max(...w.pieces.map((p) => p.m.radius));
    }
    this.order = [...this.bodies.values()].sort((a, b) => byKey(a.key, b.key));
    this.phase = "live";
    this.blasts = blasts;
    this.record();
    return blasts;
  }

  split(pc, localBlast, k, rng) {
    const parts = fracture(pc.geom, localBlast, k, rng);
    if (parts.length < 2) return [pc];  // nothing to split (e.g. all seeds coincided): keep the original piece
    return parts.map((f, i) => ({
      id: `${pc.id}.${i}`, objectId: pc.objectId, chunk: pc.chunk, part: pc.part, geom: f.geom, m: f.m,
      mass: (pc.mass * f.m.area) / pc.m.area, closed: false, bodyPath: pc.bodyPath, geometry: null, material: pc.material,
      ...fragmentHull(f, pc.part),
    }));
  }

  /** Run to the end of the explosion without rendering. */
  finish() { while (this.phase === "live") this.tick(); }

  // ---------------------------------------------------------------- results
  /** Per object and for the whole scene: piece counts, mass-weighted spread, score. */
  stats() {
    const rows = [...this.bodies.values()].map((w) => {
      const o = this.objects.get(w.objectId), c = w.rb.worldCom();
      return { w, m: w.pieces.reduce((s, p) => s + p.mass, 0), d: Math.hypot(c.x - o.origin[0], c.z - o.origin[2]) };
    });
    const summarize = (rs) => {
      const M = rs.reduce((s, r) => s + r.m, 0), M2 = rs.reduce((s, r) => s + r.m * r.m, 0);
      const eff = M2 > 0 ? (M * M) / M2 : 0;  // mass-weighted piece count: dust does not inflate it
      const rms = M > 0 ? Math.sqrt(rs.reduce((s, r) => s + r.m * r.d * r.d, 0) / M) : 0;
      return {
        bodies: rs.length, pieces: rs.reduce((s, r) => s + r.w.pieces.length, 0), mass: M,
        effective_pieces: eff, spread_rms_m: rms, max_distance_m: Math.max(0, ...rs.map((r) => r.d)),
        score: Math.round(100 * rms * Math.log2(1 + eff)),
        massOutside: (radius) => (M > 0 ? rs.filter((r) => r.d > radius).reduce((s, r) => s + r.m, 0) / M : 0),
      };
    };
    const objects = {};
    for (const id of this.objects.keys()) objects[id] = summarize(rows.filter((r) => r.w.objectId === id));
    const all = summarize(rows);
    return {
      ...all, objects, peak_kinetic_J: this.peakKE, seconds: this.frames.length * DT,
      partPieces: (kind, objectId) => this.pieces().filter((p) => p.part.kind === kind && (!objectId || p.objectId === objectId)).length,
      bodyDistance: (match, objectId) => Math.max(0, ...rows.filter((r) => r.w.path.includes(match) && (!objectId || r.w.objectId === objectId)).map((r) => r.d)),
    };
  }

  /** [key, x, y, z, qx, qy, qz, qw] per body, sorted: compares two runs. */
  poses() {
    return [...this.bodies.values()].map((w) => {
      const t = w.rb.translation(), q = w.rb.rotation();
      return [w.key ?? w.pieces.map((p) => p.id).sort()[0], t.x, t.y, t.z, q.x, q.y, q.z, q.w];
    }).sort((a, b) => byKey(a[0], b[0]));
  }
}
