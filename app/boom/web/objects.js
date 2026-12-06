// Multi-object scenes (game-plan.md section 6, M6): add more objects to the sandbox scene. Each new object is put on
// the free floor spot nearest the room's centre, far enough from the others that it cannot touch them however it falls.
// Removing an object is a Move tool action (move.js), because it acts on the Move tool's selection.
import * as THREE from "three";
import { loadAsset } from "./assets.js";
import { roomOf } from "./scene.js";

export const MAX_OBJECTS = 8;  // with the 300-body debris budget, more objects would leave too little for fragments
const GAP = 0.3;               // m, free space kept between objects and from the walls
const GRID = 0.25;             // m, spacing of the candidate spots

/** First free spot ([x, 0, z]) for an asset with bounding box `bbox`, given the circles {x, z, r} already taken in a room
 *  of size [sx, sz]; null if there is none. Candidates are tried nearest the centre first (ties by angle): deterministic. */
export function freeSpot(bbox, taken, [sx, sz]) {
  const [lo, hi] = bbox;
  const r = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2;  // footprint radius whichever way it tips over
  const mx = sx / 2 - r - GAP, mz = sz / 2 - r - GAP;
  if (mx < 0 || mz < 0) return null;
  const spots = [];
  for (let i = -Math.floor(mx / GRID); i * GRID <= mx; i++) {
    for (let j = -Math.floor(mz / GRID); j * GRID <= mz; j++) spots.push([i * GRID, j * GRID]);
  }
  spots.sort((a, b) => Math.hypot(...a) - Math.hypot(...b) || Math.atan2(a[1], a[0]) - Math.atan2(b[1], b[0]));
  const s = spots.find(([x, z]) => taken.every((t) => Math.hypot(x - t.x, z - t.z) >= r + t.r + GAP));
  return s ? [s[0], 0, s[1]] : null;
}

export function install(ctx) {
  const { G, view, ui } = ctx;
  const slot = document.getElementById("slot-objects");
  slot.innerHTML = `<select class="obj-asset" title="Object to add to the scene"></select>
    <button type="button" class="obj-add" title="Add this object to the scene (sandbox; it is placed on free floor)">Add</button>`;
  const pick = slot.querySelector(".obj-asset"), addBtn = slot.querySelector(".obj-add");

  function refresh() {
    const keep = pick.value;
    if (pick.innerHTML !== ui.asset.innerHTML) pick.innerHTML = ui.asset.innerHTML;  // same list as the Object menu
    pick.value = [...pick.options].some((o) => o.value === keep) ? keep : ui.asset.value;
    const busy = G.mode === "loading" || G.mode === "live";
    addBtn.disabled = pick.disabled = busy || !!G.level || !G.scene || G.scene.objects.length >= MAX_OBJECTS;
  }
  ctx.on("mode", refresh);
  ctx.on("built", refresh);
  pick.addEventListener("focus", refresh);
  addBtn.onclick = () => addObject(pick.value);

  /** Circles {x, z, r} (world, m) covering the objects as they rest now. */
  function taken() {
    return G.scene.objects.map((o) => {
      const b = new THREE.Box3();
      for (const w of G.sim.bodies.values()) if (w.objectId === o.id) b.expandByObject(view.groups.get(w));
      const c = b.getCenter(new THREE.Vector3());
      return { x: c.x, z: c.z, r: Math.hypot(b.max.x - b.min.x, b.max.z - b.min.z) / 2 };
    });
  }

  function nextId() {
    const ids = new Set(G.scene.objects.map((o) => o.id));
    let n = G.scene.objects.length + 1;
    while (ids.has(`obj${n}`)) n++;
    return `obj${n}`;
  }

  /** Add an instance of `asset` to the sandbox scene; resolves to its object id, or null if it could not be added. */
  async function addObject(asset) {
    if (G.level) { ctx.message("Objects can only be added in the sandbox.", "error"); return null; }
    if (G.scene.objects.length >= MAX_OBJECTS) { ctx.message(`At most ${MAX_OBJECTS} objects in a scene.`, "error"); return null; }
    if (G.mode === "done" && !(await ctx.reset())) return null;  // back to the scene before the explosion
    if (G.mode !== "aim") return null;
    let id = null;
    await ctx.run(async () => {
      const A = await loadAsset(asset);
      const pos = freeSpot(A.physics.bbox, taken(), roomOf(G.scene).size_m);
      if (!pos) throw new Error(`No free floor space left in the room for ${asset}.`);
      const o = { id: nextId(), asset, pose: { pos, yaw: 0 } };
      G.scene.objects.push(o);
      try {
        await ctx.build(G.scene, false);
      } catch (e) {
        G.scene.objects.pop();  // run() keeps the old simulation: keep the scene in step with it
        throw e;
      }
      id = o.id;
      G.selected = id;
      view.frame(...view.bounds());
      ctx.message(`Added ${asset} as ${id}.`);
      ctx.setMode("aim");
    });
    return id;
  }

  ctx.expose({
    addObject,
    room: () => roomOf(G.scene),
    freeSpots: () => taken(),
  });
  refresh();
}
