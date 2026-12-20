// Move tool (game-plan.md section 12, WP-D): drag an object on the ground, Shift+drag to turn / tip it, buttons Flip,
// Turn and Reset pose. Dragging only previews (moves the body groups); on release the new pose is written into the
// scene (pose.pos, pose.yaw, pose.rot) and the scene is rebuilt so the object settles again from there.
// One function, plan(), decides where a move puts things; the preview shows exactly its result.
import * as THREE from "three";
import { freeSpot } from "./objects.js";
import { clampToRoom, roomOf } from "./scene.js";

const UP = new THREE.Vector3(0, 1, 0);
const DRAG_PX = 5;          // below this the gesture is a click (selects the object), not a drag
const ROT_RAD_PER_PX = 0.01;
const FLOOR_GAP = 0.02;     // m: an object on the floor can be pushed this close to a wall
const MOUNT_GAP = 0.002;    // m between a hung object and its wall / the ceiling
const STACK_GAP = 0.01;     // m a stacked object is dropped from
const LIFT = 0.002;         // m: physics.js builds an object this far above pose.pos[1]
const WALL_HEIGHT = 1.5;    // m, height of the centre of a newly wall-hung object
// The four walls: outward normal along world axis `axis` (0: x, 2: z) with sign `sign`.
const WALLS = [{ key: "x+", axis: 0, sign: 1 }, { key: "x-", axis: 0, sign: -1 }, { key: "z+", axis: 2, sign: 1 }, { key: "z-", axis: 2, sign: -1 }];
const normalOf = (w) => new THREE.Vector3(w.axis === 0 ? w.sign : 0, 0, w.axis === 2 ? w.sign : 0);
const rightOf = (w) => normalOf(w).cross(UP);  // to the right of someone in the room facing the wall
const within = (v, m) => Math.min(Math.max(v, -m), m);

export function install(ctx) {
  const { G, view } = ctx;
  const canvas = view.renderer.domElement;
  const ray = new THREE.Raycaster();
  let initial = new Map();  // object id -> pose at scene start (for "Reset pose")
  let initialScene = null;
  let drag = null;
  let history = [];  // Undo (Ctrl+Z, Move tool): objects and charges as they were before each move / removal
  const HISTORY_MAX = 30;
  const remember = () => { history.push(structuredClone({ objects: G.scene.objects, charges: G.scene.charges })); if (history.length > HISTORY_MAX) history.shift(); };

  // ---------------------------------------------------------------- UI
  const slot = document.getElementById("slot-move");
  slot.innerHTML = `<div class="move-tools">
    <button type="button" data-tool="charge" title="Place charges (C)">Charge <kbd>C</kbd></button>
    <button type="button" data-tool="move" title="Drag objects; Shift+drag turns / tips them (M)">Move <kbd>M</kbd></button>
  </div>
  <div class="move-actions">
    <button type="button" data-act="flip" title="Tip the object 90 degrees over its side as seen from the camera (on a wall: turn its back to the room)">Flip</button>
    <button type="button" data-act="turn" title="Turn the object 90 degrees about the vertical axis (on a wall: in the wall's plane)">Turn</button>
    <button type="button" data-act="reset" title="Back to the pose the scene started with">Reset pose</button>
    <button type="button" data-act="remove" title="Take the selected object (and its charges) out of the scene">Remove</button>
    <select data-act="mount" title="Where the selected object is: on the floor (or stacked), hung from the ceiling or on the nearest wall">
      <option value="floor">Floor</option><option value="ceiling">Ceiling</option><option value="wall">Wall</option>
    </select>
  </div>
  <div class="move-info"></div>`;
  const toolBtns = [...slot.querySelectorAll("[data-tool]")], actBtns = [...slot.querySelectorAll("[data-act]")];
  const info = slot.querySelector(".move-info");
  const HINT = {
    floor: "Drag = slide (onto another object = stack), Shift+drag = turn / tip.",
    wall: "Drag = move on the walls, Shift+drag = turn on the wall.",
    ceiling: "Drag = move along the ceiling, Shift+drag = turn.",
  };

  function refresh() {
    document.body.dataset.tool = G.tool;
    for (const b of toolBtns) b.classList.toggle("active", b.dataset.tool === G.tool);
    for (const b of actBtns) b.disabled = G.mode !== "aim";
    slot.querySelector('[data-act="remove"]').disabled = !["aim", "done"].includes(G.mode) || !!G.level || (G.scene?.objects.length ?? 0) < 2;
    const mount = G.scene?.objects.find((o) => o.id === G.selected)?.pose.mount ?? "floor";
    info.textContent = G.tool !== "move" ? "" : G.selected ? `Selected: ${G.selected}. ${HINT[mount]}` : "Click an object to select it.";
    if (G.tool !== "move" || G.mode !== "aim") canvas.style.cursor = "";
    slot.querySelector('[data-act="mount"]').value = mount;
    showSelection();
  }

  /** Blue box around the selected object while the Move tool is active (hidden during a drag). */
  let outline = null;
  function showSelection() {
    if (outline) {
      view.scene.remove(outline);
      outline.geometry.dispose();
      outline.material.dispose();
      outline = null;
    }
    if (G.tool !== "move" || G.mode !== "aim" || drag || !G.sim || !G.selected) return;
    const b = new THREE.Box3();
    for (const w of bodiesOf(G.selected)) { const g = view.groups.get(w); if (g) b.expandByObject(g); }
    if (b.isEmpty()) return;
    outline = new THREE.Box3Helper(b, 0x2f6fed);
    view.scene.add(outline);
  }
  function setTool(tool) { G.tool = tool; refresh(); ctx.toolChanged(); }
  for (const b of toolBtns) b.onclick = () => setTool(b.dataset.tool);
  slot.querySelector('[data-act="flip"]').onclick = () => flip();
  slot.querySelector('[data-act="turn"]').onclick = () => turn();
  slot.querySelector('[data-act="reset"]').onclick = () => resetPose();
  const where = slot.querySelector('[data-act="mount"]');
  where.onchange = () => { where.blur(); if (!mount(undefined, where.value)) refresh(); };
  slot.querySelector('[data-act="remove"]').onclick = () => removeObject();
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.code === "KeyC") setTool("charge");
    else if (e.code === "KeyM") setTool("move");
    else if (G.tool !== "move") return;
    else if (e.code === "Escape" && G.selected) { G.selected = null; refresh(); }
    else if (e.code === "Delete" && G.selected && G.mode === "aim") removeObject();
  });
  // Ctrl+Z belongs to the Move tool while it is in use (charges.js handles it for the Charge tool)
  window.addEventListener("keydown", (e) => {
    if (G.tool !== "move" || !(e.ctrlKey || e.metaKey) || e.shiftKey || e.altKey || e.code !== "KeyZ") return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    e.preventDefault();
    undoMove();
  });

  ctx.on("mode", refresh);
  ctx.on("built", (scene) => {
    if (drag) endDrag(null, false);  // the world was replaced under the drag: drop it (also restores the cursor / camera)
    if (scene !== initialScene) {  // a new scene: remember where its objects start
      initialScene = scene;
      history = [];
      initial = new Map(scene.objects.map((o) => [o.id, structuredClone(o.pose)]));
    }
    // objects added to / removed from this scene (objects.js, Remove): an added one starts where it was put; a removed
    // id is forgotten, so an id reused by a later Add does not reset to the old object's pose
    const ids = new Set(scene.objects.map((o) => o.id));
    for (const id of [...initial.keys()]) if (!ids.has(id)) initial.delete(id);
    for (const o of scene.objects) if (!initial.has(o.id)) initial.set(o.id, structuredClone(o.pose));
    if (!scene.objects.some((o) => o.id === G.selected)) G.selected = scene.objects.length === 1 ? scene.objects[0].id : null;
    refresh();
  });

  // ---------------------------------------------------------------- geometry of the settled object
  const bodiesOf = (id) => [...G.sim.bodies.values()].filter((w) => w.objectId === id);
  const objectOf = (id) => G.scene.objects.find((x) => x.id === id);

  /** Orientation and bounding-box centre of what the player sees, in the frame of the object's heaviest body (the chassis:
   *  the first body of the IV pole is its middle pole, which swivels freely about its own axis, so it cannot stand for the whole). */
  function frameOf(id) {
    const root = bodiesOf(id).reduce((a, b) => (b.mass0 > a.mass0 ? b : a)), A = G.sim.objects.get(id).asset;
    const [lo, hi] = A.physics.bbox, t = root.rb.translation(), r = root.rb.rotation();
    const q = new THREE.Quaternion(r.x, r.y, r.z, r.w);
    const centre = new THREE.Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2).applyQuaternion(q).add(new THREE.Vector3(t.x, t.y, t.z));
    return { q, centre };
  }

  /** Horizontal unit vector to the camera's right. */
  function cameraRight() {
    const r = new THREE.Vector3().setFromMatrixColumn(view.camera.matrixWorld, 0);
    r.y = 0;
    return r.lengthSq() > 1e-8 ? r.normalize() : new THREE.Vector3(1, 0, 0);
  }

  /** Half extents of the asset's bounding box turned by `q`. */
  function halfOf(id, q) {
    const [lo, hi] = G.sim.objects.get(id).asset.physics.bbox, e = new THREE.Matrix4().makeRotationFromQuaternion(q).elements;
    const h = [0, 1, 2].map((k) => (hi[k] - lo[k]) / 2);
    return [0, 1, 2].map((i) => Math.abs(e[i]) * h[0] + Math.abs(e[4 + i]) * h[1] + Math.abs(e[8 + i]) * h[2]);
  }

  const orientation = (pose) => {
    const q = new THREE.Quaternion().setFromAxisAngle(UP, ((pose.yaw || 0) * Math.PI) / 180);
    return pose.rot ? q.multiply(new THREE.Quaternion(...pose.rot).normalize()) : q;
  };

  /** Twist about the vertical axis and the remaining tilt of orientation `q`, as a pose at `pos`. */
  function poseAt(pos, q) {
    const n = q.clone().normalize();
    let yaw = 2 * Math.atan2(n.y, n.w);
    if (yaw > Math.PI) yaw -= 2 * Math.PI;
    const rot = new THREE.Quaternion().setFromAxisAngle(UP, -yaw).multiply(n).normalize();
    if (rot.w < 0) rot.set(-rot.x, -rot.y, -rot.z, -rot.w);
    const pose = { pos, yaw: (yaw * 180) / Math.PI };
    if (Math.hypot(rot.x, rot.y, rot.z) > 1e-6) pose.rot = rot.toArray();
    return pose;
  }

  /** Bounding-box centre of object `id` built at `pose` (physics.js addObject: pos is the box's footprint centre and
   *  the height of its lowest point), and the inverse. */
  const centreOf = (id, pose) => new THREE.Vector3(pose.pos[0], pose.pos[1] + LIFT + halfOf(id, orientation(pose))[1], pose.pos[2]);
  const poseFromFrame = (id, q, c) => poseAt([c.x, Math.max(c.y - halfOf(id, q)[1] - LIFT, 0), c.z], q);

  /** The pose object `id` rests in right now (used to rebuild the others exactly where they are). */
  function restPose(id) {
    const { q, centre } = frameOf(id), y = worldBox(id).min.y;
    return poseAt(clampToRoom(G.scene, [centre.x, y > 0.02 ? y + 0.002 : 0, centre.z], 0.001), q);
  }

  // ---------------------------------------------------------------- walls and ceiling
  /** The wall nearest to world point p. */
  function wallOf(p) {
    const { size_m: [sx, sz] } = roomOf(G.scene);
    const alongX = sx / 2 - Math.abs(p.x) < sz / 2 - Math.abs(p.z);
    return WALLS.find((w) => w.axis === (alongX ? 0 : 2) && w.sign === (((alongX ? p.x : p.z) > 0) ? 1 : -1));
  }

  /** Upright orientation on wall `w`, thinnest side against it, front (+x of a flat-in-x asset such as the TV, else +z)
   *  towards the room. */
  function facing(id, w) {
    const [lo, hi] = G.sim.objects.get(id).asset.physics.bbox, thinX = hi[0] - lo[0] < hi[2] - lo[2], alongX = w.axis === 0;
    const back = thinX && !alongX ? w.sign < 0 : w.sign > 0;
    return new THREE.Quaternion().setFromAxisAngle(UP, (((alongX === thinX ? 0 : 90) + (back ? 180 : 0)) * Math.PI) / 180);
  }

  /** `pose` moved flush against what it hangs on (the ceiling, or wall `wall`: default the one nearest to it), wholly
   *  inside the room. */
  function snap(id, pose, wall = wallOf(new THREE.Vector3(...pose.pos))) {
    const { size_m: [sx, sz], height_m: H } = roomOf(G.scene), [ex, ey, ez] = halfOf(id, orientation(pose));
    const mx = Math.max(sx / 2 - ex - MOUNT_GAP, 0), mz = Math.max(sz / 2 - ez - MOUNT_GAP, 0);
    const top = Math.max(H - 2 * ey - MOUNT_GAP, 0);
    const pos = [within(pose.pos[0], mx), Math.max(Math.min(pose.pos[1], top), 0), within(pose.pos[2], mz)];
    if (pose.mount === "ceiling") pos[1] = top;
    else if (wall.axis === 0) pos[0] = wall.sign * mx;
    else pos[2] = wall.sign * mz;
    return { ...pose, pos };
  }

  /** Where the pointer ray meets the walls: the farthest wall hit inside the room (the one seen from inside it), else
   *  the plane of wall `fallback`. {wall, point} or null. */
  function wallHit(e, fallback) {
    const { size_m: [sx, sz], height_m: H } = roomOf(G.scene);
    pointerRay(e);
    let best = null, alt = null;
    for (const w of WALLS) {
      const o = w.axis === 0 ? 2 : 0, lim = (w.axis === 0 ? sx : sz) / 2, olim = (o === 0 ? sx : sz) / 2;
      const dk = ray.ray.direction.getComponent(w.axis);
      if (Math.abs(dk) < 1e-9) continue;
      const t = (w.sign * lim - ray.ray.origin.getComponent(w.axis)) / dk;
      if (t <= 0) continue;
      const point = ray.ray.at(t, new THREE.Vector3());
      if (Math.abs(point.getComponent(o)) <= olim && point.y >= 0 && point.y <= H && (!best || t > best.t)) best = { t, wall: w, point };
      if (w === fallback) alt = { t, wall: w, point };
    }
    return best ?? alt;
  }

  // ---------------------------------------------------------------- stacking
  const worldBox = (id) => {
    const b = new THREE.Box3();
    for (const w of bodiesOf(id)) { const g = view.groups.get(w); if (g) b.expandByObject(g); }
    return b;
  };

  const overlaps = (a, b) => a.min.x < b.max.x - 0.01 && b.min.x < a.max.x - 0.01 && a.min.z < b.max.z - 0.01 && b.min.z < a.max.z - 0.01;

  /** Ids of the objects lying on `id`, directly or on top of each other. */
  function ridersOf(id) {
    if (objectOf(id).pose.mount) return [];
    const others = G.scene.objects.filter((o) => o.id !== id && !o.pose.mount).map((o) => [o.id, worldBox(o.id)]);
    const riders = new Map(), below = [worldBox(id)];
    while (below.length) {
      const a = below.pop();
      for (const [oid, b] of others) if (!riders.has(oid) && overlaps(a, b) && b.min.y >= a.max.y - 0.05) { riders.set(oid, b); below.push(b); }
    }
    return [...riders.keys()];
  }

  /** Height object `id`, put down centred at (x, z) with half footprint (hx, hz), rests at: on top of the highest object
   *  its footprint overlaps, else the floor (0). Objects lying on `id` move with it and do not count. */
  function supportAt(id, x, z, hx, hz) {
    const skip = new Set([id, ...ridersOf(id)]);
    const foot = { min: { x: x - hx, z: z - hz }, max: { x: x + hx, z: z + hz } };
    const tops = G.scene.objects.filter((o) => !skip.has(o.id) && !o.pose.mount).map((o) => worldBox(o.id))
      .filter((b) => overlaps(foot, b)).map((b) => b.max.y + STACK_GAP);
    return Math.max(0, ...tops);
  }

  // ---------------------------------------------------------------- where a move puts things
  /** Poses (Map id -> pose) after turning object `id` by world rotation `D` about its centre and moving its centre to
   *  `target`. A hung object stays flush on the ceiling / a wall (`wall`: the one the pointer is on, default the one
   *  nearest to `target`; on another wall it turns to face the room); any other lands on the floor or on what is under
   *  it, kept inside the room, and what lies on it comes along unless that would push it into something. */
  function plan(id, D, target, wall = wallOf(target)) {
    const { q, centre } = frameOf(id), mounted = objectOf(id).pose.mount, out = new Map();
    let qn = D.clone().multiply(q).normalize();
    if (mounted === "wall") {
      if (wall !== wallOf(centre)) qn = facing(id, wall);
      out.set(id, snap(id, { ...poseAt([target.x, target.y - halfOf(id, qn)[1] - LIFT, target.z], qn), mount: "wall" }, wall));
      return out;
    }
    if (mounted) return out.set(id, snap(id, { ...poseAt([target.x, 0, target.z], qn), mount: mounted }));
    const { size_m: [sx, sz], height_m: H } = roomOf(G.scene), [ex, ey, ez] = halfOf(id, qn);
    const x = within(target.x, Math.max(sx / 2 - ex - FLOOR_GAP, 0)), z = within(target.z, Math.max(sz / 2 - ez - FLOOR_GAP, 0));
    const pose = poseAt([x, Math.max(Math.min(supportAt(id, x, z, ex, ez), H - 2 * ey), 0), z], qn);
    out.set(id, pose);
    const riders = ridersOf(id);
    if (!riders.length) return out;
    // turned about the vertical (or only moved): the stack goes along rigidly; tipped: what lay on it stays upright,
    // moves along and is dropped from just above the object's new top
    const Dt = qn.clone().multiply(q.clone().invert()), c1 = centreOf(id, pose);
    const upright = Math.hypot(Dt.x, Dt.z) < 1e-4;
    const lift = upright ? 0 : Math.max(0, pose.pos[1] + 2 * ey + STACK_GAP - Math.min(...riders.map((r) => worldBox(r).min.y)));
    for (const r of riders) {
      const f = frameOf(r);
      const cr = upright ? f.centre.clone().sub(centre).applyQuaternion(Dt).add(c1)
        : f.centre.clone().add(new THREE.Vector3(c1.x - centre.x, lift, c1.z - centre.z));
      const qr = upright ? Dt.clone().multiply(f.q) : f.q;
      const p = poseFromFrame(r, qr, cr), [rx, , rz] = halfOf(r, qr);
      p.pos[0] = within(p.pos[0], Math.max(sx / 2 - rx - FLOOR_GAP, 0));
      p.pos[2] = within(p.pos[2], Math.max(sz / 2 - rz - FLOOR_GAP, 0));
      out.set(r, p);
    }
    // a rider that would end up inside another object or the ceiling: the riders stay where they are (and drop)
    const still = G.scene.objects.filter((o) => !out.has(o.id)).map((o) => worldBox(o.id));
    const hits = riders.some((r) => {
      const c = centreOf(r, out.get(r)), [hx, hy, hz] = halfOf(r, orientation(out.get(r)));
      const b = new THREE.Box3(new THREE.Vector3(c.x - hx, c.y - hy, c.z - hz), new THREE.Vector3(c.x + hx, c.y + hy, c.z + hz));
      return b.max.y > H || still.some((s) => overlaps(b, s) && b.min.y < s.max.y - 0.01 && s.min.y < b.max.y - 0.01);
    });
    if (hits) for (const r of riders) out.delete(r);
    return out;
  }

  /** Rotation axis of Turn / Shift+drag for object `id`: the wall's normal for a wall-hung object, else the vertical. */
  const turnAxis = (id) => (objectOf(id).pose.mount === "wall" ? normalOf(wallOf(frameOf(id).centre)) : UP);

  /** Hang object `id` from the "ceiling" or on the nearest "wall" (upright), or put it back on the "floor". */
  function mount(id, where) {
    if (!need((id = target(id)))) return false;
    const o = objectOf(id), { centre } = frameOf(id), { size_m: [sx, sz] } = roomOf(G.scene);
    let pose = { pos: [centre.x, 0, centre.z], yaw: o.pose.yaw || 0 };
    if (where === "wall") {
      pose = poseAt(pose.pos, facing(id, wallOf(centre)));
      pose.pos[1] = Math.max(WALL_HEIGHT - halfOf(id, orientation(pose))[1], 0);
    }
    if (where !== "floor") return applyPose(id, snap(id, { ...pose, mount: where }));
    const [ex, , ez] = halfOf(id, orientation(pose));
    if (supportAt(id, centre.x, centre.z, ex, ez) > 0) {  // something stands there: the nearest free floor instead
      const taken = G.scene.objects.filter((x) => x.id !== id && !x.pose.mount).map((x) => {
        const b = worldBox(x.id), c = b.getCenter(new THREE.Vector3());
        return { x: c.x, z: c.z, r: Math.hypot(b.max.x - b.min.x, b.max.z - b.min.z) / 2 };
      });
      const spot = freeSpot(G.sim.objects.get(id).asset.physics.bbox, taken, [sx, sz]);
      if (!spot) { ctx.message("No free floor space left in the room.", "error"); return false; }
      pose.pos = spot;
    }
    return applyPose(id, pose);
  }

  /** Write the poses of `moves` (Map id -> pose) into the scene and let the objects settle from there. */
  function applyPlan(moves, id) {
    if (G.mode !== "aim" || ![...moves.keys()].every((k) => G.scene?.objects.some((o) => o.id === k))) return Promise.resolve(false);
    const before = G.scene.objects.map((x) => x.pose);
    remember();
    if ([...moves.values()].some((p) => p.pos[1] > 0 && !p.mount)) {  // stacking: the others are rebuilt as they rest
      const rest = G.scene.objects.map((x) => (moves.has(x.id) || x.pose.mount ? x.pose  // now, so a support does not
        : restPose(x.id)));                                                              // topple again from its start pose
      G.scene.objects.forEach((x, i) => { x.pose = rest[i]; });
    }
    for (const x of G.scene.objects) if (moves.has(x.id)) x.pose = moves.get(x.id);
    G.selected = id;
    return ctx.run(async () => { await ctx.build(G.scene, false); ctx.setMode("aim"); }).then((ok) => {
      if (!ok) { G.scene.objects.forEach((x, i) => { x.pose = before[i]; }); history.pop(); }  // run() kept the old sim: stay in step with it
      return ok;
    });
  }
  const applyPose = (id, pose) => applyPlan(new Map([[id, pose]]), id);

  const target = (id) => id ?? G.selected ?? (G.scene?.objects.length === 1 ? G.scene.objects[0].id : null);
  function need(id) {
    if (!id) ctx.message("Click an object with the Move tool first.", "error");
    return !!id && G.mode === "aim";
  }
  const turnBy = (id, D) => applyPlan(plan(id, D, frameOf(id).centre), id);
  const flip = (id) => need((id = target(id))) && turnBy(id, objectOf(id).pose.mount === "wall"
    ? new THREE.Quaternion().setFromAxisAngle(UP, Math.PI)  // on a wall: the other side faces the room
    : new THREE.Quaternion().setFromAxisAngle(cameraRight(), Math.PI / 2));
  const turn = (id) => need((id = target(id))) && turnBy(id, new THREE.Quaternion().setFromAxisAngle(turnAxis(id), Math.PI / 2));
  const resetPose = (id) => need((id = target(id))) && applyPose(id, landed(id, structuredClone(initial.get(id))));
  function landed(id, pose) {
    if (!pose.mount) {
      const [ex, , ez] = halfOf(id, orientation(pose));
      pose.pos[1] = Math.max(pose.pos[1], supportAt(id, pose.pos[0], pose.pos[2], ex, ez));
    }
    return pose;
  }

  /** Undo the last move / removal: the objects and charges come back as they were. */
  async function undoMove() {
    if (G.mode !== "aim" || !history.length) return false;
    const snap = history.pop(), { objects, charges } = G.scene;
    Object.assign(G.scene, snap);
    const ok = await ctx.run(async () => { await ctx.build(G.scene, false); ctx.setMode("aim"); });
    if (!ok) { Object.assign(G.scene, { objects, charges }); history.push(snap); }
    return ok;
  }

  /** Take object `id` (default: the selected one) and its charges out of the scene. Sandbox only; never the last one. */
  async function removeObject(id) {
    id = target(id);
    if (G.mode === "done" && id && !(await ctx.reset())) return false;  // back to the scene before the explosion
    if (!need(id) || G.level) return false;
    if (G.scene.objects.length < 2) {
      ctx.message("The last object cannot be removed.", "error");
      return false;
    }
    const { objects, charges } = G.scene;
    remember();
    G.scene.objects = objects.filter((o) => o.id !== id);
    G.scene.charges = charges.filter((c) => c.object !== id);
    return ctx.run(async () => { await ctx.build(G.scene, false); ctx.setMode("aim"); }).then((ok) => {
      if (!ok) { Object.assign(G.scene, { objects, charges }); history.pop(); }  // the old sim is still shown: keep the scene in step
      return ok;
    });
  }

  // ---------------------------------------------------------------- mouse
  function pointerRay(e) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1), view.camera);
  }

  /** {id, point} of the object under the pointer (world hit point), or null. */
  function hitObject(e) {
    pointerRay(e);
    const hit = ray.intersectObject(view.root, true)[0];
    if (!hit) return null;
    const piece = (hit.object.userData.piece ?? hit.object.parent?.userData.piece);  // a charge marker sits on its piece's mesh
    return piece ? { id: piece.objectId, point: hit.point } : null;
  }

  /** World point where the pointer ray crosses the horizontal plane at height y. */
  function onPlane(e, y) {
    pointerRay(e);
    return ray.ray.intersectPlane(new THREE.Plane(UP, -y), new THREE.Vector3());
  }

  const active = (e) => G.tool === "move" && G.mode === "aim" && e.button === 0 && !drag;

  // capture on the container: runs before OrbitControls' own pointerdown on the canvas
  canvas.parentElement.addEventListener("pointerdown", (e) => {
    if (!active(e)) return;
    const hit = hitObject(e);
    if (!hit) return;  // empty space: the camera orbits as usual
    const id = hit.id, { q, centre } = frameOf(id), moving = [id, ...ridersOf(id)];
    drag = {
      id, x: e.clientX, y: e.clientY, moved: false, point: hit.point, centre, plan: null,
      start: onPlane(e, hit.point.y), right: cameraRight(), axis: turnAxis(id),
      frames: new Map(moving.map((k) => [k, k === id ? { q, centre } : frameOf(k)])),
      saved: moving.flatMap((k) => bodiesOf(k).map((w) => { const g = view.groups.get(w); return { k, g, p: g.position.clone(), q: g.quaternion.clone() }; })),
    };
    if (objectOf(id).pose.mount === "wall") {  // the grabbed point stays under the pointer, in the wall's own axes
      const w = wallOf(centre), h = wallHit(e, w), off = centre.clone().sub(h?.point ?? hit.point);
      drag.wall = { w, u: off.dot(rightOf(w)), y: off.y };
    }
    view.controls.enabled = false;
    canvas.style.cursor = "grabbing";
    showSelection();
  }, true);

  window.addEventListener("pointermove", (e) => {
    if (drag) return dragTo(e);
    if (G.tool !== "move" || G.mode !== "aim" || e.target !== canvas || e.buttons) return;
    const now = performance.now();  // raycasting the big assets is slow: look at most every 100 ms
    if (now - (canvas._hoverAt || 0) < 100) return;
    canvas._hoverAt = now;
    canvas.style.cursor = hitObject(e) ? "grab" : "";
  });

  function restoreSaved() { for (const s of drag.saved) { s.g.position.copy(s.p); s.g.quaternion.copy(s.q); } }

  function dragTo(e) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) <= DRAG_PX) return;
    drag.moved = true;
    restoreSaved();  // plan() reads the resting boxes
    const D = new THREE.Quaternion(), mounted = objectOf(drag.id).pose.mount;
    let tgt = drag.centre.clone(), wall;
    if (e.shiftKey) {  // turn; on the floor vertical motion also tips about the camera's right axis
      D.setFromAxisAngle(drag.axis, dx * ROT_RAD_PER_PX);
      if (!mounted) D.multiply(new THREE.Quaternion().setFromAxisAngle(drag.right, dy * ROT_RAD_PER_PX));
    } else if (drag.wall) {
      const h = wallHit(e, drag.wall.w);
      if (h) {
        wall = h.wall;  // the wall the pointer is on, even if the grab offset reaches past its corner
        tgt = h.point.clone().addScaledVector(rightOf(h.wall), drag.wall.u).setY(h.point.y + drag.wall.y);
      }
    } else {
      const p = onPlane(e, drag.point.y);
      if (p && drag.start) tgt.add(p.sub(drag.start).setY(0));
    }
    drag.plan = plan(drag.id, D, tgt, wall ?? (drag.wall ? wallOf(drag.centre) : undefined));
    for (const s of drag.saved) {  // preview only, exactly what releasing will build: the physics world is not touched
      const pose = drag.plan.get(s.k), f = drag.frames.get(s.k);
      if (!pose) continue;
      const qn = orientation(pose), Dt = qn.clone().multiply(f.q.clone().invert());
      s.g.position.copy(s.p).sub(f.centre).applyQuaternion(Dt).add(centreOf(s.k, pose));
      s.g.quaternion.copy(Dt).multiply(s.q);
    }
  }

  function endDrag(e, commit) {
    if (!drag) return;
    const d = drag;
    drag = null;
    view.controls.enabled = true;
    canvas.style.cursor = "grab";
    G.selected = d.id;
    refresh();
    const back = () => { for (const s of d.saved) { s.g.position.copy(s.p); s.g.quaternion.copy(s.q); } };
    if (d.plan && commit && G.mode === "aim" && G.scene?.objects.some((o) => o.id === d.id)) {
      applyPlan(d.plan, d.id).then((ok) => { if (!ok) back(); });  // the old sim is still shown: so are its poses
    } else if (d.moved) back();
  }
  window.addEventListener("pointerup", (e) => endDrag(e, true));
  window.addEventListener("pointercancel", (e) => endDrag(e, false));

  // A plain click in Move mode selects the object (and never places a charge).
  ctx.onCanvasClick((e) => {
    if (G.tool !== "move") return false;
    const hit = hitObject(e);
    G.selected = hit ? hit.id : null;  // a click on the floor or the walls deselects
    refresh();
    return true;
  });

  // ---------------------------------------------------------------- test interface
  const box = (id) => {
    const b = new THREE.Box3();
    for (const w of bodiesOf(id)) b.expandByObject(view.groups.get(w));
    return { min: b.min.toArray(), max: b.max.toArray(), center: b.getCenter(new THREE.Vector3()).toArray() };
  };
  ctx.expose({
    setTool,
    selected: () => G.selected,
    objectBox: box,
    /** Client coordinates of a point on the object's surface (ray from the camera to `at`, default its box centre). */
    screenPoint(id, at) {
      const rect = canvas.getBoundingClientRect(), c = new THREE.Vector3(...(at ?? box(id).center));
      const o = view.camera.position, dir = c.clone().sub(o).normalize();
      const hit = new THREE.Raycaster(o, dir).intersectObjects(bodiesOf(id).map((w) => view.groups.get(w)), true)[0];
      const p = (hit ? hit.point : c).clone().project(view.camera);
      return [rect.left + ((p.x + 1) / 2) * rect.width, rect.top + ((1 - p.y) / 2) * rect.height];
    },
    /** Id of the object the Move tool would grab at client coordinates (x, y), or null. */
    pickAt: (x, y) => hitObject({ clientX: x, clientY: y })?.id ?? null,
    markerWorld: () => G.markers.map((m) => m.getWorldPosition(new THREE.Vector3()).toArray()),
    cameraPos: () => view.camera.position.toArray(),
    setPose: (id, pose) => applyPose(id, pose),
    flip: (id) => flip(id),
    turn: (id) => turn(id),
    resetPose: (id) => resetPose(id),
    mount: (id, where) => mount(id, where),
    /** What releasing a drag by (dx, dz) metres does. */
    moveBy: (id, dx, dz) => applyPlan(plan(id, new THREE.Quaternion(), frameOf(id).centre.add(new THREE.Vector3(dx, 0, dz))), id),
    /** What dragging the centre of object `id` to world point `p` does (a wall-hung object: a point on a wall). */
    moveTo: (id, p, wall) => applyPlan(plan(id, new THREE.Quaternion(), new THREE.Vector3(...p), WALLS.find((w) => w.key === wall)), id),
    removeObject: (id) => removeObject(id),
    undoMove,
    historyLength: () => history.length,
  });
  refresh();
}
