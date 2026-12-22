// Aim feedback (round-1 playtests): with the Charge tool the object under the pointer is tinted and a ghost charge
// shows where a click puts it, with the blast's reach at the current Yield; a click beside a thin object (the bamboo
// pole) still lands on it; a click on the floor says so; Detonate pulses once something is placed. The level's goal
// is drawn into the scene by goalviz.js. Visuals only: nothing here touches the simulation.
// Installed before charges.js: its click handler must see a missed click before charges.js's Inside handler takes it.
import * as THREE from "three";
import { K_BLAST, R0, SHAPED_COS, SHAPED_IN, V_FRACTURE } from "./physics.js";
import { roomOf } from "./scene.js";
import { install as installGoals } from "./goalviz.js";

const SNAP_PX = [4, 8, 12];  // a missed click looks this far around (rings of SNAP_DIRS rays), nearest ring first
const SNAP_DIRS = 8;
const GLASS_AREAL = 4;       // kg per m² of surface of the monitor's screen (mass / area of its glass chunk)
const TINT_OBJECT = 0.01, TINT_PIECE = 0.028;  // emissive added to the hovered object / the piece a charge would sit on
const MISS_S = 0.9;          // s the floor cue of a missed click lasts
const MISS_MSG_MS = 3500;
const NO_CHARGE_TIP = "Place a charge on the object first";
const UP = new THREE.Vector3(0, 1, 0);

/** Distance at which a charge of yield `y` still breaks a glass pane (physics.js localKick: K y / 2 / (d² + R0²) per
 *  areal density reaches the glass breaking speed); `boost` multiplies the push (shaped charge: SHAPED_IN in its cone). */
export function reachOf(y, boost = 1) {
  return Math.sqrt(Math.max((K_BLAST * y * boost * 0.5) / (GLASS_AREAL * V_FRACTURE.glass) - R0 * R0, 0.0004));
}

export function install(ctx) {
  const { G, view, ui } = ctx;
  const canvas = view.renderer.domElement;
  const goals = installGoals(ctx);
  const placing = () => document.querySelector('#slot-charges [data-place="inside"]')?.classList.contains("on") ?? false;
  const full = () => !!G.scene && G.scene.charges.length >= ctx.rules().max_charges;
  const levelText = () => (G.level ? `${G.level.title}: ${G.level.text}` : "");

  // ------------------------------------------------------------ picking (exact, else the nearest piece a few px away)
  /** What a click at (x, y) aims at: an exact hit as view.pick / view.pickInside give it ({marker} or a piece, plus
   *  exact: true), else the nearest piece hit by a ring of rays around the point (exact: false), else null. */
  function aimAt(x, y, inside = placing()) {
    const pick = (px, py) => (inside ? view.pickInside(px, py) : view.pick(px, py));
    const hit = pick(x, y);
    if (hit) return { ...hit, exact: true };
    const cam = view.camera.position;
    for (const r of SNAP_PX) {
      let best = null, bd = Infinity;
      for (let k = 0; k < SNAP_DIRS; k++) {
        const a = (k / SNAP_DIRS) * 2 * Math.PI, h = pick(x + r * Math.cos(a), y + r * Math.sin(a));
        if (!h?.piece) continue;  // a marker seen past the edge is not a target
        const d = cam.distanceToSquared(new THREE.Vector3(...h.world));
        if (d < bd) { bd = d; best = h; }
      }
      if (best) return { ...best, exact: false, snapPx: r };
    }
    return null;
  }

  const chargeOf = (hit) => ({ object: hit.piece.objectId, chunk: hit.piece.chunk, point: hit.point, normal: hit.normal,
    type: ui.ctype.value, yield: Number(ui.yield.value), ...(hit.inside ? { inside: true } : {}) });

  /** World direction the charge pushes into the object (physics.js detonate: -normal). */
  function inwardOf(hit) {
    const m = view.meshFor(hit.piece);
    m.updateWorldMatrix(true, false);
    return new THREE.Vector3(...hit.normal).negate().transformDirection(m.matrixWorld);
  }

  // ------------------------------------------------------------ hover visuals
  const ghostMat = new THREE.MeshStandardMaterial({ color: 0xd9d4cc, roughness: 0.6, transparent: true, opacity: 0.55, depthWrite: false });
  const ghostGeo = {
    blast: new THREE.CylinderGeometry(0.022, 0.022, 0.04, 20),
    shaped: new THREE.ConeGeometry(0.025, 0.05, 20).rotateX(Math.PI),  // tip along -y: the marker's cone points inwards
    inside: new THREE.SphereGeometry(0.03, 20, 14),
  };
  const ghost = new THREE.Mesh(ghostGeo.blast, ghostMat);
  ghost.renderOrder = 997;
  // the reach: a faint shell, clearer towards its outline (a soap-bubble look reads as a volume, not a solid ball)
  const reachMat = new THREE.ShaderMaterial({
    uniforms: { color: { value: new THREE.Color(0x3d322b) }, base: { value: 0.04 }, rim: { value: 0.5 } },
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0); vN = normalMatrix * normal; vV = -mv.xyz; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform vec3 color; uniform float base; uniform float rim; varying vec3 vN; varying vec3 vV;
      void main() { float f = 1.0 - abs(dot(normalize(vN), normalize(vV))); gl_FragColor = vec4(color, base + rim * f * f * f); }`,
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
  });
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), reachMat);
  const CONE_TAN = Math.tan(Math.acos(SHAPED_COS));
  const cone = new THREE.Mesh(new THREE.ConeGeometry(CONE_TAN, 1, 40, 1, true).translate(0, -0.5, 0), reachMat);  // apex at 0, opens along -y
  // where the blast sphere meets the floor: readable from any camera, also from inside the sphere (a small object is
  // looked at from closer than a big yield reaches)
  const foot = new THREE.Mesh(new THREE.CircleGeometry(1, 64).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
    uniforms: { color: reachMat.uniforms.color },
    vertexShader: "varying vec2 vP; void main() { vP = position.xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: `uniform vec3 color; varying vec2 vP;
      void main() { float d = length(vP); gl_FragColor = vec4(color, 0.08 + 0.45 * smoothstep(0.93, 0.985, d) * (1.0 - smoothstep(0.985, 1.0, d))); }`,
    transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
  }));
  for (const m of [ghost, sphere, cone, foot]) { m.visible = false; m.raycast = () => {}; view.scene.add(m); }
  sphere.renderOrder = cone.renderOrder = foot.renderOrder = 996;

  const tinted = new Map();  // original material -> [object tint, piece tint] clones (pieces share their materials)
  function tintOf(mat, k) {
    let t = tinted.get(mat);
    if (!t) {
      t = [TINT_OBJECT, TINT_PIECE].map((v) => {
        const c = mat.clone();
        c.emissive?.add(new THREE.Color(v, v * 0.93, v * 0.82));  // a warm lift, as if lit a little more
        return c;
      });
      tinted.set(mat, t);
    }
    return t[k];
  }
  let lit = [];  // [mesh, original material]
  function untint() { for (const [m, mat] of lit) m.material = mat; lit = []; }
  function tintObject(objectId, piece) {
    untint();
    for (const [pc, m] of view.meshes) {
      if (pc.objectId !== objectId || !m.parent || !m.material.emissive) continue;
      lit.push([m, m.material]);
      m.material = tintOf(m.material, pc === piece ? 1 : 0);
    }
  }

  let hover = null, hotMarker = null;
  function setCursor(c) { if (canvas.style.cursor !== c) canvas.style.cursor = c; }
  function clearHover() {
    if (hover || lit.length) untint();
    if (hotMarker) { if (view.hot === hotMarker) view.highlightMarker(null); hotMarker = null; }
    hover = null;
    ghost.visible = sphere.visible = cone.visible = foot.visible = false;
  }

  function showHover(hit) {
    if (!hit) {
      clearHover();
      if (G.tool === "charge" && G.mode === "aim") setCursor("grab");
      return;
    }
    if (hit.marker) {  // a click removes it: no ghost
      clearHover();
      hotMarker = hit.marker;
      view.highlightMarker(hit.marker);
      hover = { marker: true };
      return setCursor("pointer");
    }
    if (hotMarker) { if (view.hot === hotMarker) view.highlightMarker(null); hotMarker = null; }
    const key = `${hit.piece.objectId}|${hit.piece.id}`;
    if (hover?.key !== key || !lit.length) tintObject(hit.piece.objectId, hit.piece);
    hover = { key, object: hit.piece.objectId, chunk: hit.piece.chunk, exact: hit.exact, inside: !!hit.inside };
    const p = new THREE.Vector3(...hit.world), dir = inwardOf(hit), type = ui.ctype.value, blocked = full();
    // the ghost: the marker view.addMarker would add (surface: on the surface, 2 cm out along the normal)
    ghost.geometry = hit.inside ? ghostGeo.inside : ghostGeo[type] ?? ghostGeo.blast;
    ghost.material.depthTest = !hit.inside;  // an inside charge is seen through the shell, like its marker
    ghost.material.color.set(blocked ? 0x8a8a8a : hit.inside ? 0xffb74d : 0xd9d4cc);
    ghost.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);  // blast: symmetric; shaped: tip inwards
    ghost.position.copy(p);
    if (!hit.inside) ghost.position.addScaledVector(dir, -0.02);
    ghost.visible = true;
    // the reach at the current yield (nothing when no charge can be added)
    const y = Number(ui.yield.value), r = reachOf(y), blast = !blocked && type !== "shaped";
    sphere.visible = blast && view.camera.position.distanceTo(p) > r * 1.05;  // from inside the shell only tints the view
    cone.visible = !blocked && type === "shaped";
    foot.visible = blast && r > p.y + 0.01;
    sphere.position.copy(p);
    sphere.scale.setScalar(r);
    if (foot.visible) { foot.position.set(p.x, 0.003, p.z); foot.scale.setScalar(Math.sqrt(r * r - p.y * p.y)); }
    if (cone.visible) {
      cone.position.copy(p);
      cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
      cone.scale.setScalar(reachOf(y, SHAPED_IN));
    }
    setCursor(blocked ? "not-allowed" : "crosshair");
  }

  // One pick per animation frame at most, and only when something changed (pointer, camera, tool, yield ...).
  let pointer = null, dirty = false, nextAt = 0, cost = 0;
  const camKey = () => view.camera.matrixWorld.elements.join(",");
  let lastCam = "";
  const active = () => G.mode === "aim" && G.tool === "charge" && !!G.sim && !document.querySelector("dialog[open]");
  canvas.addEventListener("pointermove", (e) => {
    pointer = e.buttons ? null : { x: e.clientX, y: e.clientY };  // dragging orbits / pans: no preview meanwhile
    dirty = true;
  });
  canvas.addEventListener("pointerleave", () => { pointer = null; dirty = true; });
  canvas.addEventListener("pointerdown", () => { pointer = null; dirty = true; });
  const touch = () => { dirty = true; };
  for (const ev of ["keydown", "wheel"]) window.addEventListener(ev, touch, { passive: true });
  ui.yield.addEventListener("input", touch);
  ui.ctype.addEventListener("change", touch);
  document.getElementById("slot-charges")?.addEventListener("click", touch);
  for (const ev of ["charges", "mode", "tool", "built"]) {
    ctx.on(ev, () => {
      dirty = true;
      if (!active()) { clearHover(); setCursor(""); }  // the stylesheet's cursor again (the Move tool sets its own on hover)
    });
  }
  ctx.on("built", () => {  // the meshes were replaced: forget the tint, drop the tinted clones
    lit = [];
    hover = null;
    for (const t of tinted.values()) for (const m of t) m.dispose();
    tinted.clear();
  });

  function frame(now) {
    requestAnimationFrame(frame);
    animateMiss(now);
    const ck = camKey();
    if (ck !== lastCam) { lastCam = ck; dirty = true; }
    if (!dirty || now < nextAt) return;
    dirty = false;
    if (!active() || !pointer) {
      if (hover || ghost.visible) clearHover();
      return;
    }
    const t0 = performance.now();
    showHover(aimAt(pointer.x, pointer.y));
    cost = performance.now() - t0;
    nextAt = now + (cost > 8 ? 2 * cost : 0);  // a slow raycast (huge meshes, software GL) throttles itself
  }
  requestAnimationFrame(frame);

  // ------------------------------------------------------------ clicks: snap to thin objects, say why nothing happened
  const cue = new THREE.Mesh(new THREE.RingGeometry(0.55, 1, 40),
    new THREE.MeshBasicMaterial({ color: 0x2e2a26, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));  // a dark ring: the floor and walls are light
  cue.visible = false;
  cue.raycast = () => {};
  cue.renderOrder = 995;
  view.scene.add(cue);
  let missAt = -Infinity, missSize = 0, missTimer = 0, missCount = 0;

  /** Where the ray through (x, y) meets what the player sees behind the objects: the room's far wall / floor / ceiling
   *  (the near walls are see-through from outside), else the open floor. {point, normal} or null (sky). */
  function surfaceAt(x, y) {
    const r = view.rayAt(x, y).ray, { size_m: [sx, sz], height_m: H } = roomOf(G.scene);
    const lo = [-sx / 2, 0, -sz / 2], hi = [sx / 2, H, sz / 2], o = r.origin.toArray(), d = r.direction.toArray();
    let tn = -Infinity, tf = Infinity, axis = -1;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(d[i]) < 1e-12) { if (o[i] < lo[i] || o[i] > hi[i]) { tf = -1; break; } continue; }
      const a = (lo[i] - o[i]) / d[i], b = (hi[i] - o[i]) / d[i];
      tn = Math.max(tn, Math.min(a, b));
      if (Math.max(a, b) < tf) { tf = Math.max(a, b); axis = i; }
    }
    if (tf > 0 && tn <= tf && axis >= 0) {
      const n = new THREE.Vector3();
      n.setComponent(axis, -Math.sign(d[axis]));  // faces back into the room
      return { point: r.at(tf, new THREE.Vector3()), normal: n };
    }
    if (d[1] < 0) return { point: r.at(-o[1] / d[1], new THREE.Vector3()), normal: UP.clone() };
    return null;
  }

  function miss(x, y) {
    const s = surfaceAt(x, y);
    if (s) {
      cue.position.copy(s.point).addScaledVector(s.normal, 0.004);
      cue.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), s.normal);
      missSize = view.camera.position.distanceTo(s.point) * 0.018;  // about 15 px whatever the distance
      missAt = performance.now();
      cue.visible = true;
    }
    missCount++;
    say("No object there — click the object itself.");
  }

  function animateMiss(now) {
    if (!cue.visible) return;
    const t = (now - missAt) / 1000 / MISS_S;
    if (t >= 1) { cue.visible = false; return; }
    cue.scale.setScalar(missSize * (0.7 + 0.8 * t));
    cue.material.opacity = 0.75 * (1 - t * t);
  }

  /** A short notice in the message line; the level's text comes back after a while. */
  function say(text) {
    clearTimeout(missTimer);
    ctx.message(text, "miss");
    missTimer = setTimeout(() => {
      if (ui.msg.textContent === text && G.mode === "aim") ctx.message(levelText());
    }, MISS_MSG_MS);
  }

  function capMessage() {
    const n = ctx.rules().max_charges;
    ctx.message(`At most ${n} charge${n === 1 ? "" : "s"} here: click a charge to remove it, or Clear charges.`, "error");
  }

  ctx.onCanvasClick((e) => {
    if (G.tool !== "charge" || !G.sim) return false;
    const hit = aimAt(e.clientX, e.clientY);
    if (hit?.marker) return false;  // game.js / charges.js remove it, as before
    if (full()) { capMessage(); return true; }
    if (hit?.exact) return false;  // an exact hit is placed by game.js / charges.js exactly as before
    if (!hit) { miss(e.clientX, e.clientY); return true; }
    ctx.message(levelText());
    ctx.placeCharge(chargeOf(hit));  // beside a thin object: on its nearest surface
    return true;
  });

  // ------------------------------------------------------------ Detonate readiness
  function readiness() {
    const n = G.scene?.charges.length ?? 0, aim = G.mode === "aim";
    ui.detonate.classList.toggle("aim-ready", aim && n > 0);
    const tip = aim && !n ? NO_CHARGE_TIP : aim ? "Detonate the charges (Space)" : "";
    if (ui.detonate.title !== tip) ui.detonate.title = tip;
  }
  ctx.on("mode", readiness);
  ctx.on("charges", readiness);

  // ------------------------------------------------------------ test hooks
  const worldToScreen = (p) => {
    const v = new THREE.Vector3(...p).project(view.camera), r = canvas.getBoundingClientRect();
    return [r.left + ((v.x + 1) / 2) * r.width, r.top + ((1 - v.y) / 2) * r.height];
  };
  ctx.expose({
    ghostVisible: () => ghost.visible,
    /** Hover and goal state: {hover: {object, chunk, exact, inside} | {marker} | null, ghostVisible, reach, cursor, ...goals}. */
    aim: () => ({
      hover: hover && (hover.marker ? { marker: true } : { object: hover.object, chunk: hover.chunk, exact: hover.exact, inside: hover.inside }),
      ghostVisible: ghost.visible, tinted: lit.length,
      reach: sphere.visible || foot.visible ? { type: "sphere", r: sphere.scale.x, shell: sphere.visible, floor: foot.visible ? foot.scale.x : 0 }
        : cone.visible ? { type: "cone", length: cone.scale.x } : null,
      cursor: canvas.style.cursor, missCue: cue.visible, misses: missCount, ...goals.state(),
    }),
    /** What a click at client (x, y) would aim at, without placing anything. */
    aimAt: (x, y, inside) => {
      const h = aimAt(x, y, inside);
      return h && (h.marker ? { marker: true } : { object: h.piece.objectId, chunk: h.piece.chunk, exact: h.exact, world: h.world });
    },
    worldToScreen,
    reachOf,
  });
  readiness();
}
