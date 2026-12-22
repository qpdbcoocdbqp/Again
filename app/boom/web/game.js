// Game flow: choose an object (sandbox) or a level -> place charges -> detonate -> watch -> results -> Again.
import * as RAPIER from "/vendor/rapier/rapier.mjs";
import * as THREE from "three";
import { loadAsset } from "./assets.js";
import { DT, Sim } from "./physics.js";
import { CHARGE_TYPES, pieceId, roomOf, singleObjectScene, validateScene } from "./scene.js";
import { View } from "./view.js";
import { install as installAim } from "./aim.js";
import { install as installCharges } from "./charges.js";
import { install as installLibrary } from "./library.js";
import { install as installMove } from "./move.js";
import { install as installObjects } from "./objects.js";
import { install as installKeys } from "./keys.js";
import { install as installFx } from "./fx.js";
import { install as installProgress } from "./progress.js";

const SANDBOX = { max_charges: 8, max_yield: 2, seed: 42 };
const DEFAULT_ASSET = "monitor_c01";
const $ = (id) => document.getElementById(id);
const ui = Object.fromEntries(["asset", "level", "ctype", "yield", "yield-out", "seed", "detonate", "again", "newseed",
  "reset", "clear", "speed", "timeline", "play", "stats", "goal", "msg", "hint", "charges"].map((id) => [id, $(id)]));

const G = {
  assets: [], levels: [], level: null, scene: null, sim: null, data: {}, mode: "loading", speed: 1, acc: 0,
  markers: [], replay: { playing: false, t: 0 }, results: null, tool: "charge", selected: null,
};
const view = new View($("stage"));
const rules = () => G.level || SANDBOX;

// Hooks for the feature modules (charges.js, move.js, library.js); see game-plan.md section 12.2.
const listeners = { mode: [], charges: [], built: [], tool: [] };
const clickHandlers = [];
function emit(event, ...args) {
  for (const fn of listeners[event]) {
    try { fn(...args); } catch (e) { console.error(e); }
  }
}

const ERROR_MS = 6000;  // an error stays long enough to read, then goes: it must not hang around through unrelated actions
let messageTimer;
function message(text, kind = "info") {
  clearTimeout(messageTimer);
  ui.msg.textContent = text || "";
  ui.msg.className = text ? kind : "";
  if (text && kind === "error") messageTimer = setTimeout(() => { if (ui.msg.textContent === text) message(""); }, ERROR_MS);
}

function setMode(mode) {
  G.mode = mode;
  document.body.dataset.mode = mode;
  const aim = mode === "aim", busy = mode === "loading";
  ui.detonate.disabled = !aim || !G.scene?.charges.length;
  ui.again.disabled = busy || aim || !G.scene?.charges.length;
  ui.newseed.disabled = busy || !G.scene?.charges.length;
  ui.reset.disabled = busy;
  ui.clear.disabled = busy || !G.scene?.charges.length;
  ui.asset.disabled = busy || !!G.level;
  ui.level.disabled = busy;
  ui.timeline.disabled = ui.play.disabled = mode !== "done";
  ui.charges.textContent = G.scene ? `${G.scene.charges.length} / ${rules().max_charges}` : "";
  showHint();
  emit("mode", mode);
}

/** The bottom hint follows the mode and, while aiming, the active tool (C charges, M move). */
function showHint() {
  ui.hint.textContent = {
    loading: "Loading…",
    aim: G.tool === "move"
      ? "Move tool: click an object to select it, drag to slide it (onto another object = stack), Shift+drag turns it. Press C for charges."
      : "Click an object to place a charge; click a charge to remove it. Drag to orbit, scroll to zoom.",
    live: "Boom.",
    done: "Drag the timeline or press Play to watch again. Again = same seed, New seed = a different break.",
  }[G.mode];
}

// ---------------------------------------------------------------- scene lifecycle
// Settled worlds by layout (objects + room), most recently used last. Settling takes 0.4-2 s and uses neither the seed
// nor the charges, so New seed, Reset, Move / Add after an explosion, Reset pose and reopening a level restore a
// snapshot of it instead (milliseconds; the restored world steps exactly like a freshly settled one).
const SETTLED_MAX = 4;
const settled = new Map();  // key -> {snap, data: asset name -> the asset data it was built from}
const settleStats = { hits: 0, misses: 0 };

function makeSim(scene) {
  const key = JSON.stringify([scene.objects, roomOf(scene), scene.skip_covered !== false]), hit = settled.get(key);
  settled.delete(key);  // re-added below as the most recent entry (dropped if restoring it throws)
  if (hit && scene.objects.every((o) => hit.data[o.asset] === G.data[o.asset])) {
    const sim = new Sim(RAPIER, scene, G.data, hit.snap);
    settled.set(key, hit);
    settleStats.hits++;
    return sim;
  }
  const sim = new Sim(RAPIER, scene, G.data);
  settled.set(key, { snap: sim.snapshot(), data: Object.fromEntries(scene.objects.map((o) => [o.asset, G.data[o.asset]])) });
  if (settled.size > SETTLED_MAX) settled.delete(settled.keys().next().value);
  settleStats.misses++;
  return sim;
}

/** Build a fresh simulation of `scene` (objects settle on the ground; existing charges are re-attached). */
async function build(scene, refocus) {
  const errs = validateScene(scene, G.assets);
  if (errs.length) throw new Error(errs.join("\n"));
  for (const o of scene.objects) G.data[o.asset] = await loadAsset(o.asset);
  const sim = makeSim(scene);  // may throw: the previous game stays intact until this succeeds
  G.sim?.free();
  G.sim = sim;
  G.scene = scene;
  view.clear();
  view.setRoom(roomOf(scene));
  view.sync(G.sim);
  G.markers = scene.charges.map((c) => view.addMarker(G.sim.pieceById(pieceId(c.object, c.chunk)), c.point, c.normal, c.type, c.inside));
  G.replay = { playing: false, t: 0 };
  G.results = null;
  ui.stats.innerHTML = "";
  ui.goal.innerHTML = "";
  if (refocus) view.frame(...view.bounds());
  emit("built", scene);
  emit("charges");
}

async function run(task) {
  const prev = G.mode;
  setMode("loading");
  try {
    await task();
  } catch (e) {
    console.error(e);
    message(e.message, "error");
    setMode(G.sim && G.sim.phase === "aim" ? "aim" : prev === "loading" ? "aim" : prev);
    return false;
  }
  return true;
}

function openSandbox(asset) {
  return run(async () => {
    await build(singleObjectScene(asset, Number(ui.seed.value) >>> 0), true);
    G.level = null;
    ui.level.value = "";
    message("");
    setMode("aim");
  });
}

function openLevel(level) {
  const scene = structuredClone({ ...level.scene, charges: [] });
  return run(async () => {
    await build(scene, true);
    G.level = level;
    ui.level.value = level.id;
    ui.yield.max = level.max_yield;
    if (Number(ui.yield.value) > level.max_yield) ui.yield.value = level.max_yield;
    showYield();
    ui.seed.value = level.scene.seed;
    message(`${level.title}: ${level.text}`);
    setMode("aim");
  });
}

function reset() {
  G.scene.seed = Number(ui.seed.value) >>> 0;
  if (G.mode === "aim" && G.sim?.phase === "aim") {  // nothing has moved since the build: only the seed changes
    G.sim.reseed(G.scene.seed);
    return Promise.resolve(true);
  }
  return run(async () => { await build(G.scene, false); setMode("aim"); });
}

function detonate() {
  if (G.mode !== "aim" || !G.scene.charges.length) return;
  const blasts = G.sim.detonate();
  view.sync(G.sim);
  view.flash(blasts.map((b) => b.p));
  G.acc = 0;
  G.frameCount = 0;
  setMode("live");
}

/** Same scene, same seed: the result is identical, so a finished run is replayed from its recording (no physics);
 *  during the explosion the scene is rebuilt and detonated again. */
function again() {
  if (G.mode !== "done" || G.sim?.phase !== "done") return rerun();
  view.flash(G.sim.blasts.map((b) => b.p));
  showFrame(0);
  G.replay = { playing: true, t: 0 };
  return Promise.resolve(true);
}

/** Rebuild the scene with its current seed and detonate it (simulated again). */
async function rerun() {
  if (await run(async () => { await build(G.scene, false); setMode("aim"); })) detonate();
}

async function newSeed() {
  ui.seed.value = (Number(ui.seed.value) + 1) >>> 0;
  if (await reset()) detonate();
}

function clearCharges() {
  if (G.mode !== "aim") return reset().then((ok) => { if (ok) clearCharges(); });  // a failed rebuild must not retry forever
  G.scene.charges = [];
  for (const m of G.markers) view.removeMarker(m);
  G.markers = [];
  setMode("aim");
  emit("charges");
}

function placeCharge(c) {
  if (G.scene.charges.length >= rules().max_charges) {
    message(`At most ${rules().max_charges} charges here.`, "error");
    return false;
  }
  if (!(c.yield > 0 && c.yield <= rules().max_yield)) {
    message(`Yield must be in (0, ${rules().max_yield}] here.`, "error");
    return false;
  }
  const piece = G.sim.pieceById(pieceId(c.object, c.chunk));
  if (!piece) throw new Error(`no chunk ${c.object}/${c.chunk}`);
  G.scene.charges.push(c);
  G.markers.push(view.addMarker(piece, c.point, c.normal, c.type, c.inside));
  setMode("aim");
  emit("charges");
  return true;
}

/** Remove charge `i` (index into G.scene.charges and G.markers). Only while aiming. */
function removeChargeAt(i) {
  if (G.mode !== "aim" || !(i >= 0 && i < G.markers.length)) return false;
  view.removeMarker(G.markers[i]);
  G.markers.splice(i, 1);
  G.scene.charges.splice(i, 1);
  setMode("aim");
  emit("charges");
  return true;
}

function removeCharge(marker) { return removeChargeAt(G.markers.indexOf(marker)); }

/** Re-read the downloaded assets from the server and refill the object menu (keeps the selection if it still exists). */
async function refreshAssets() {
  const assets = await fetch("/assets.json").then((r) => r.json());
  G.assets = assets.map((a) => a.name);
  const keep = ui.asset.value;
  ui.asset.innerHTML = G.assets.map((a) => `<option>${a}</option>`).join("");
  if (G.assets.includes(keep)) ui.asset.value = keep;
  return G.assets;
}

// ---------------------------------------------------------------- results
const pct = (x) => `${Math.round(x * 100)}%`;

/** Goals (levels.yaml). A goal with `object` looks at that object only; otherwise at the whole scene.
 *  Each result: {ok, text, v: the measured value} (no v for an unknown goal or object). */
function evaluate(level, st) {
  return level.goals.map((g) => {
    const s = g.object ? st.objects[g.object] : st, of = g.object ? ` of ${g.object}` : "";
    if (!s) return { ok: false, text: `unknown object ${g.object}` };
    if (g.type === "mass_outside") {
      const v = s.massOutside(g.radius_m);
      return { ok: v >= g.fraction, v, text: `${pct(v)} of the mass${of} beyond ${g.radius_m} m (need ${pct(g.fraction)})` };
    }
    if (g.type === "mass_inside") {
      const v = 1 - s.massOutside(g.radius_m);
      return { ok: v >= g.fraction, v, text: `${pct(v)} of the mass${of} within ${g.radius_m} m (need ${pct(g.fraction)})` };
    }
    if (g.type === "part_pieces") {
      const v = st.partPieces(g.kind, g.object);
      return { ok: v >= g.n, v, text: `${v} ${g.kind} pieces${of} (need ${g.n})` };
    }
    if (g.type === "body_distance") {
      const v = st.bodyDistance(g.match, g.object);
      return { ok: v >= g.distance_m, v, text: `${v.toFixed(2)} m for ${g.match}${of} (need ${g.distance_m} m)` };
    }
    if (g.type === "objects_cleared") {  // at least n objects each pushed `fraction` of their mass beyond radius_m
      const hit = Object.values(st.objects).filter((o) => o.massOutside(g.radius_m) >= g.fraction).length;
      return { ok: hit >= g.n, v: hit, text: `${hit} objects with ${pct(g.fraction)} of their mass beyond ${g.radius_m} m (need ${g.n})` };
    }
    return { ok: false, text: `unknown goal type ${g.type}` };
  });
}

function onDone() {
  const st = (G.results = G.sim.stats());
  const rows = [
    ["Pieces", `${st.bodies}`], ["Effective pieces", st.effective_pieces.toFixed(1)],
    ["Spread (RMS)", `${st.spread_rms_m.toFixed(2)} m`], ["Farthest", `${st.max_distance_m.toFixed(2)} m`],
    ["Peak energy", `${(st.peak_kinetic_J / 1000).toFixed(2)} kJ`], ["Score", `${st.score}`],
  ];
  const per = Object.entries(st.objects);
  if (per.length > 1) {  // multi-object scene: pieces and spread of each object
    for (const [id, o] of per) rows.push([id, `${o.bodies} pcs · ${o.spread_rms_m.toFixed(2)} m`]);
  }
  ui.stats.innerHTML = rows.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("");
  if (G.level) {
    const res = evaluate(G.level, st), win = res.every((r) => r.ok);
    ui.goal.innerHTML = `<div class="${win ? "win" : "lose"}">${win ? "Level cleared" : "Not yet"}</div>` +
      res.map((r) => `<div class="${r.ok ? "ok" : "no"}">${r.ok ? "✓" : "✗"} ${r.text}</div>`).join("");
  }
  ui.timeline.max = G.sim.frames.length - 1;
  ui.timeline.value = ui.timeline.max;
  G.replay = { playing: false, t: (G.sim.frames.length - 1) * DT };
  setMode("done");
}

function showFrame(i) {
  view.updateFromFrame(G.sim.order, G.sim.frames[i]);
  ui.timeline.value = i;
}

// ---------------------------------------------------------------- input
function showYield() { ui["yield-out"].textContent = Number(ui.yield.value).toFixed(2); }

function bindUi() {
  ui.asset.onchange = () => openSandbox(ui.asset.value);
  ui.level.onchange = () => {
    const lv = G.levels.find((l) => l.id === ui.level.value);
    if (lv) openLevel(lv); else { ui.yield.max = SANDBOX.max_yield; ui.seed.value = SANDBOX.seed; openSandbox(ui.asset.value); }
  };
  ui.yield.oninput = showYield;
  ui.seed.onchange = () => { if (G.mode === "aim") reset(); };
  ui.detonate.onclick = detonate;
  ui.again.onclick = again;
  ui.newseed.onclick = newSeed;
  ui.reset.onclick = reset;
  ui.clear.onclick = clearCharges;
  ui.speed.onchange = () => { G.speed = Number(ui.speed.value); };
  ui.timeline.oninput = () => { G.replay.playing = false; G.replay.t = Number(ui.timeline.value) * DT; showFrame(Number(ui.timeline.value)); };
  ui.play.onclick = () => {
    if (Number(ui.timeline.value) >= G.sim.frames.length - 1) G.replay.t = 0;
    G.replay.playing = !G.replay.playing;
  };
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space" && (e.target.tagName === "BUTTON" || e.target.closest?.("dialog"))) return;  // the focused button's own activation wins
    if (e.code === "Space") { e.preventDefault(); if (G.mode === "aim") detonate(); else if (G.mode === "done") again(); }
  });

  const canvas = view.renderer.domElement;
  let down = null;
  canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
  canvas.addEventListener("pointerup", (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5 || G.mode !== "aim" || e.button !== 0) return;
    for (const fn of clickHandlers) if (fn(e)) return;  // a feature module handled the click
    if (G.tool !== "charge") return;
    const hit = view.pick(e.clientX, e.clientY);
    if (!hit) return;
    if (hit.marker) return removeCharge(hit.marker);
    message(G.level ? `${G.level.title}: ${G.level.text}` : "");
    placeCharge({ object: hit.piece.objectId, chunk: hit.piece.chunk, point: hit.point, normal: hit.normal,
      type: ui.ctype.value, yield: Number(ui.yield.value) });
  });
}

// ---------------------------------------------------------------- main loop
const STEP_BUDGET_MS = 12;  // physics time per frame while the explosion plays (one step always runs)
let last = performance.now();
function loop(now) {
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  if (G.mode === "live") {
    G.acc += dt * G.speed;
    // Catch up with real time, but within a time budget: a heavy moment (a pile of stacked objects breaking up) then
    // plays in slow motion instead of freezing the page for up to 12 steps a frame. Results do not depend on it.
    const t0 = performance.now();
    let n = 0;
    while (G.acc >= DT && n < 12 && G.sim.phase === "live" && (n === 0 || performance.now() - t0 < STEP_BUDGET_MS)) {
      G.sim.tick(); G.acc -= DT; n++;
    }
    if (n) G.stepMs = (performance.now() - t0) / n;
    if (G.acc >= DT) G.acc = 0;  // the machine cannot keep up: slow down rather than spiral
    view.updateFromSim();
    if (++G.frameCount % 20 === 0) {  // keep the debris inside the shadow map
      const [lo, hi] = view.bounds();
      view.shadowAround(new THREE.Vector3().addVectors(lo, hi).multiplyScalar(0.5), Math.max(lo.distanceTo(hi) / 2 + 1, 3));
    }
    if (G.sim.phase === "done") onDone();
  } else if (G.mode === "done" && G.replay.playing) {
    G.replay.t += dt * G.speed;
    let i = Math.floor(G.replay.t / DT);
    if (i >= G.sim.frames.length - 1) { i = G.sim.frames.length - 1; G.replay.playing = false; }
    showFrame(i);
  }
  const playLabel = G.mode === "done" && G.replay.playing ? "\u275A\u275A" : "\u25B6";  // pause while playing, play otherwise
  if (ui.play.textContent !== playLabel) ui.play.textContent = playLabel;
  view.render(dt);
  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------- start
async function main() {
  await RAPIER.init();
  const [, levels] = await Promise.all([refreshAssets(), fetch("/levels.json").then((r) => r.json())]);
  G.levels = levels;
  if (!G.assets.length) throw new Error("No asset downloaded under data/.");
  ui.asset.value = G.assets.includes(DEFAULT_ASSET) ? DEFAULT_ASSET : G.assets[0];
  ui.level.innerHTML = `<option value="">Sandbox</option>` +
    levels.filter((l) => l.scene.objects.every((o) => G.assets.includes(o.asset)))
      .map((l) => `<option value="${l.id}">${l.title}</option>`).join("");
  ui.ctype.innerHTML = CHARGE_TYPES.map((t) => `<option>${t}</option>`).join("");
  showYield();
  bindUi();
  // aim.js first: its click handler sees a missed click before charges.js's Inside handler takes it
  for (const install of [installAim, installCharges, installMove, installObjects, installLibrary, installKeys, installFx, installProgress]) install(ctx);
  requestAnimationFrame(loop);
  await openSandbox(ui.asset.value);
}

/** What the feature modules may use (game-plan.md section 12.2). */
const ctx = {
  G, view, ui, RAPIER, rules, message, setMode, run, build, reset, detonate, again, newSeed, clearCharges, openSandbox, openLevel, placeCharge, removeChargeAt, refreshAssets,
  on(event, fn) { listeners[event].push(fn); },
  /** The level's goal results for run statistics `st` (G.sim.stats()): [{ok, text, v}] per goal (progress.js stars and
   *  hints, goalviz.js ring colours). */
  evaluate,
  /** Tell the other modules that the active tool changed (C / M): they refresh their hints. */
  toolChanged() { showHint(); emit("tool"); },
  /** fn(pointerEvent) -> true if it handled a left click on the canvas (then no charge is placed). */
  onCanvasClick(fn) { clickHandlers.push(fn); },
  expose(fns) { Object.assign(window.boom, fns); },
};

// Test hooks (Playwright): drive the game without the mouse.
window.boom = {
  ready: main().catch((e) => { message(e.message, "error"); throw e; }),
  get mode() { return G.mode; },
  get scene() { return G.scene; },
  openScene: (scene) => run(async () => { await build(scene, true); G.level = null; setMode("aim"); }),
  openLevel: (id) => openLevel(G.levels.find((l) => l.id === id)),
  placeCharge,
  /** A charge on chunk `chunk` of object `object`, at that chunk's surface point nearest its centroid + offset. */
  chunkSurface(object, chunk) {
    const p = G.sim.pieceById(pieceId(object, chunk));
    const g = p.geom, c = p.m.centroid;
    let best = 0, bd = Infinity;
    for (let i = 0; i < g.pos.length; i += 3) {
      const d = (g.pos[i] - c[0]) ** 2 + (g.pos[i + 1] - c[1]) ** 2 + (g.pos[i + 2] - c[2]) ** 2;
      if (d < bd) { bd = d; best = i; }
    }
    return { point: [g.pos[best], g.pos[best + 1], g.pos[best + 2]], normal: [g.nrm[best], g.nrm[best + 1], g.nrm[best + 2]] };
  },
  detonate,
  finish() { G.sim.finish(); onDone(); view.updateFromSim(); },
  again: async () => { await again(); },
  /** Rebuild and simulate again (Again itself replays the recording): checks that the run is reproducible. */
  rerun: async () => { await rerun(); },
  settleCache: () => ({ size: settled.size, ...settleStats }),
  clearSettleCache: () => settled.clear(),
  poses: () => G.sim.poses(),
  stats: () => { const s = G.sim.stats(); return { ...s, objects: undefined, massOutside: undefined, partPieces: undefined, bodyDistance: undefined }; },
  goals: () => (G.level ? evaluate(G.level, G.sim.stats()) : null),
  pieces: (objectId) => G.sim.pieces().filter((p) => p.objectId === objectId).map((p) => [p.id, p.m.area]),
  bodies: () => G.sim.bodies.size,
  sleeping: () => [...G.sim.bodies.values()].every((w) => w.rb.isSleeping()),
  awake: () => [...G.sim.bodies.values()].filter((w) => !w.rb.isSleeping()).map((w) => {
    const v = w.rb.linvel(), a = w.rb.angvel();
    return { key: w.key, pieces: w.pieces.length, mass: w.rb.mass(), y: w.rb.worldCom().y, v: Math.hypot(v.x, v.y, v.z), w: Math.hypot(a.x, a.y, a.z) };
  }),
  minY: () => Math.min(...[...G.sim.bodies.values()].map((w) => w.rb.worldCom().y)),
  maxY: () => Math.max(...[...G.sim.bodies.values()].map((w) => w.rb.worldCom().y)),  // highest centre of mass
  setSpeed: (s) => { G.speed = s; },
  _sim: () => G.sim,  // debugging only
  _view: () => view,  // debugging only
};
