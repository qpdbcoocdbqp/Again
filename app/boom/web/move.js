// Move tool (game-plan.md section 12, WP-D): drag an object on the ground, Shift+drag to turn / tip it, buttons Flip,
// Turn and Reset pose. Dragging only previews (moves the body groups); on release the new pose is written into the
// scene (pose.pos, pose.yaw, pose.rot) and the scene is rebuilt so the object settles again from there.
import * as THREE from "three";
import { clampToRoom } from "./scene.js";

const UP = new THREE.Vector3(0, 1, 0);
const DRAG_PX = 5;          // below this the gesture is a click (selects the object), not a drag
const ROT_RAD_PER_PX = 0.01;
const WALL_GAP = 0.3;       // m: a moved object's centre stays at least its half size plus this from the walls

export function install(ctx) {
  const { G, view } = ctx;
  const canvas = view.renderer.domElement;
  const ray = new THREE.Raycaster();
  let initial = new Map();  // object id -> pose at scene start (for "Reset pose")
  let initialScene = null;
  let drag = null;

  // ---------------------------------------------------------------- UI
  const slot = document.getElementById("slot-move");
  slot.innerHTML = `<div class="move-tools">
    <button type="button" data-tool="charge" title="Place charges (C)">Charge <kbd>C</kbd></button>
    <button type="button" data-tool="move" title="Drag objects; Shift+drag turns / tips them (M)">Move <kbd>M</kbd></button>
  </div>
  <div class="move-actions">
    <button type="button" data-act="flip" title="Tip the object 90 degrees over its side as seen from the camera">Flip</button>
    <button type="button" data-act="turn" title="Turn the object 90 degrees about the vertical axis">Turn</button>
    <button type="button" data-act="reset" title="Back to the pose the scene started with">Reset pose</button>
    <button type="button" data-act="remove" title="Take the selected object (and its charges) out of the scene">Remove</button>
  </div>
  <div class="move-info"></div>`;
  const toolBtns = [...slot.querySelectorAll("[data-tool]")], actBtns = [...slot.querySelectorAll("[data-act]")];
  const info = slot.querySelector(".move-info");

  function refresh() {
    document.body.dataset.tool = G.tool;
    for (const b of toolBtns) b.classList.toggle("active", b.dataset.tool === G.tool);
    for (const b of actBtns) b.disabled = G.mode !== "aim";
    slot.querySelector('[data-act="remove"]').disabled = !["aim", "done"].includes(G.mode) || !!G.level || (G.scene?.objects.length ?? 0) < 2;
    info.textContent = G.tool !== "move" ? "" : G.selected ? `Selected: ${G.selected}. Drag = slide, Shift+drag = turn / tip.` : "Click an object to select it.";
    if (G.tool !== "move" || G.mode !== "aim") canvas.style.cursor = "";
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
  function setTool(tool) { G.tool = tool; refresh(); }
  for (const b of toolBtns) b.onclick = () => setTool(b.dataset.tool);
  slot.querySelector('[data-act="flip"]').onclick = () => flip();
  slot.querySelector('[data-act="turn"]').onclick = () => turn();
  slot.querySelector('[data-act="reset"]').onclick = () => resetPose();
  slot.querySelector('[data-act="remove"]').onclick = () => removeObject();
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.code === "KeyC") setTool("charge");
    else if (e.code === "KeyM") setTool("move");
  });

  ctx.on("mode", refresh);
  ctx.on("built", (scene) => {
    if (drag) endDrag(null, false);  // the world was replaced under the drag: drop it (also restores the cursor / camera)
    if (scene !== initialScene) {  // a new scene: remember where its objects start
      initialScene = scene;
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

  /** New pose of object `id` after turning it by world rotation `D` about its centre and sliding it by `d` (xz). */
  function composePose(id, D, d) {
    const o = G.scene.objects.find((x) => x.id === id), { q, centre } = frameOf(id);
    const qn = D.clone().multiply(q).normalize();
    let yaw = 2 * Math.atan2(qn.y, qn.w);  // twist about the vertical axis; the rest is the tilt
    if (yaw > Math.PI) yaw -= 2 * Math.PI;
    const rot = new THREE.Quaternion().setFromAxisAngle(UP, -yaw).multiply(qn).normalize();
    if (rot.w < 0) rot.set(-rot.x, -rot.y, -rot.z, -rot.w);
    const [lo, hi] = G.sim.objects.get(id).asset.physics.bbox, half = Math.hypot(hi[0] - lo[0], hi[2] - lo[2]) / 2;
    const pos = clampToRoom(G.scene, [centre.x + d.x, o.pose.pos[1], centre.z + d.z], half + WALL_GAP);
    const pose = { pos, yaw: (yaw * 180) / Math.PI };
    if (Math.hypot(rot.x, rot.y, rot.z) > 1e-6) pose.rot = rot.toArray();
    return pose;
  }

  /** Write `pose` into the scene and let the object settle from it. */
  function applyPose(id, pose) {
    const o = G.scene?.objects.find((x) => x.id === id);
    if (!o || G.mode !== "aim") return Promise.resolve(false);
    const before = o.pose;
    o.pose = pose;
    G.selected = id;
    return ctx.run(async () => { await ctx.build(G.scene, false); ctx.setMode("aim"); }).then((ok) => {
      if (!ok) o.pose = before;  // the build failed and run() kept the old sim: keep the scene in step with it
      return ok;
    });
  }

  const target = (id) => id ?? G.selected ?? (G.scene?.objects.length === 1 ? G.scene.objects[0].id : null);
  function need(id) {
    if (!id) ctx.message("Click an object with the Move tool first.", "error");
    return !!id && G.mode === "aim";
  }
  const flip = (id) => need((id = target(id))) && applyPose(id, composePose(id, new THREE.Quaternion().setFromAxisAngle(cameraRight(), Math.PI / 2), new THREE.Vector3()));
  const turn = (id) => need((id = target(id))) && applyPose(id, composePose(id, new THREE.Quaternion().setFromAxisAngle(UP, Math.PI / 2), new THREE.Vector3()));
  const resetPose = (id) => need((id = target(id))) && applyPose(id, structuredClone(initial.get(id)));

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
    G.scene.objects = objects.filter((o) => o.id !== id);
    G.scene.charges = charges.filter((c) => c.object !== id);
    return ctx.run(async () => { await ctx.build(G.scene, false); ctx.setMode("aim"); }).then((ok) => {
      if (!ok) Object.assign(G.scene, { objects, charges });  // the old sim is still shown: keep the scene in step
      return ok;
    });
  }

  // ---------------------------------------------------------------- mouse
  /** {id, point} of the object under the pointer (world hit point), or null. */
  function hitObject(e) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1), view.camera);
    const hit = ray.intersectObject(view.root, true)[0];
    if (!hit) return null;
    const piece = (hit.object.userData.piece ?? hit.object.parent?.userData.piece);  // a charge marker sits on its piece's mesh
    return piece ? { id: piece.objectId, point: hit.point } : null;
  }

  /** World point where the pointer ray crosses the horizontal plane at height y. */
  function onPlane(e, y) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1), view.camera);
    return ray.ray.intersectPlane(new THREE.Plane(UP, -y), new THREE.Vector3());
  }

  const active = (e) => G.tool === "move" && G.mode === "aim" && e.button === 0 && !drag;

  // capture on the container: runs before OrbitControls' own pointerdown on the canvas
  canvas.parentElement.addEventListener("pointerdown", (e) => {
    if (!active(e)) return;
    const hit = hitObject(e);
    if (!hit) return;  // empty space: the camera orbits as usual
    const id = hit.id, { centre } = frameOf(id);
    drag = {
      id, x: e.clientX, y: e.clientY, shift: e.shiftKey, moved: false, point: hit.point, centre, D: new THREE.Quaternion(),
      d: new THREE.Vector3(), start: onPlane(e, hit.point.y), right: cameraRight(),
      saved: bodiesOf(id).map((w) => { const g = view.groups.get(w); return { g, p: g.position.clone(), q: g.quaternion.clone() }; }),
    };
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

  function dragTo(e) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) <= DRAG_PX) return;
    drag.moved = true;
    drag.D.identity();
    drag.d.set(0, 0, 0);
    if (e.shiftKey) {  // horizontal motion turns about the vertical axis, vertical motion tips about the camera's right axis
      drag.D.setFromAxisAngle(UP, dx * ROT_RAD_PER_PX).multiply(new THREE.Quaternion().setFromAxisAngle(drag.right, dy * ROT_RAD_PER_PX));
    } else {
      const p = onPlane(e, drag.point.y);
      if (p && drag.start) drag.d.subVectors(p, drag.start).setY(0);
    }
    for (const s of drag.saved) {  // preview only: the physics world is not touched
      s.g.position.copy(s.p).sub(drag.centre).applyQuaternion(drag.D).add(drag.centre).add(drag.d);
      s.g.quaternion.copy(drag.D).multiply(s.q);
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
    if (d.moved && commit && G.mode === "aim" && G.scene?.objects.some((o) => o.id === d.id)) applyPose(d.id, composePose(d.id, d.D, d.d));
    else if (d.moved) for (const s of d.saved) { s.g.position.copy(s.p); s.g.quaternion.copy(s.q); }
  }
  window.addEventListener("pointerup", (e) => endDrag(e, true));
  window.addEventListener("pointercancel", (e) => endDrag(e, false));

  // A plain click in Move mode selects the object (and never places a charge).
  ctx.onCanvasClick((e) => {
    if (G.tool !== "move") return false;
    const hit = hitObject(e);
    if (hit) { G.selected = hit.id; refresh(); }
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
    removeObject: (id) => removeObject(id),
  });
  refresh();
}
