// Blast spectacle: flash, fireball, shockwave, smoke, sparks, embers and a dust ring at every blast (a shaped charge
// fires a directional jet instead of a round fireball), a camera shake and a gentle pull-back that keeps the bulk of the
// debris in frame, and the sound of the boom and of debris impacts (sound.js).
//
// Visual only: it reads the simulation (the blasts and the recorded frames) and never writes to it. Every particle is a
// closed-form function of the explosion time t (s since the detonation) drawn from a stream seeded by the scene seed,
// so Again, Play from the start and a rebuild with the same seed look and sound the same, and scrubbing the timeline
// shows the effects of that moment without spawning anything or making a sound.
import * as THREE from "three";
import { DT } from "./physics.js";
import { mulberry32, rngFor } from "./rng.js";
import { createSound } from "./sound.js";

const FIRE_MAX = 240, SMOKE_MAX = 160, WAVE_MAX = 8;  // particle budget: additive pool, smoke / dust pool, shockwaves
const GRAV = -9.81;
const SHAKE_S = 0.5;                 // s of explosion time: the shake is over after this
const LIGHT_S = 0.8;                 // s: the fire light (view.flashLight) follows the effects this long
const IMPACT_RATE = 14, IMPACT_BURST = 4;  // debris sounds per second of explosion time (token bucket), burst size
const IMPACT_DV = 1.2;               // m/s: a sudden velocity change this big between two frames, slowing a body, is an impact
const MAX_CATCHUP = 240;             // frames: a longer forward jump plays no impact sounds
const FLASH = 0, FIRE = 1, JET = 2, SPARK = 3, EMBER = 4, SMOKE = 5, DUST = 6;
const ADDITIVE = new Set([FLASH, FIRE, JET, SPARK, EMBER]);

// ---------------------------------------------------------------- sprites
/** 256 x 128 atlas: a soft glow (left) and a noisy puff of smoke (right), white with the shape in alpha. */
function atlas() {
  const W = 128, c = document.createElement("canvas");
  c.width = 2 * W; c.height = W;
  const g = c.getContext("2d");
  const rg = g.createRadialGradient(W / 2, W / 2, 0, W / 2, W / 2, W / 2);
  rg.addColorStop(0, "rgba(255,255,255,1)");
  rg.addColorStop(0.18, "rgba(255,255,255,0.8)");
  rg.addColorStop(0.5, "rgba(255,255,255,0.28)");
  rg.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = rg;
  g.fillRect(0, 0, W, W);
  const r = mulberry32(99);
  const octave = (n) => {
    const v = Float32Array.from({ length: (n + 1) * (n + 1) }, () => r()), at = (a, b) => v[b * (n + 1) + a];
    return (x, y) => {
      const X = x * n, Y = y * n, i = Math.min(Math.floor(X), n - 1), j = Math.min(Math.floor(Y), n - 1);
      const fx = X - i, fy = Y - j, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
      return (at(i, j) * (1 - sx) + at(i + 1, j) * sx) * (1 - sy) + (at(i, j + 1) * (1 - sx) + at(i + 1, j + 1) * sx) * sy;
    };
  };
  const o = [octave(3), octave(7), octave(15)], img = g.createImageData(W, W);
  for (let y = 0; y < W; y++) {
    for (let x = 0; x < W; x++) {
      const u = (x + 0.5) / W, v = (y + 0.5) / W, d = Math.hypot(u - 0.5, v - 0.5) * 2;
      const n = 0.5 * o[0](u, v) + 0.3 * o[1](u, v) + 0.2 * o[2](u, v);
      const a = Math.max(0, Math.min(1, Math.pow(Math.max(0, 1 - d * d), 1.3) * (n * 1.9 - 0.35)));
      const shade = Math.min(1, 0.7 + 0.35 * n - 0.15 * (v - 0.5));  // lighter on top: lit from above
      const k = (y * W + x) * 4;
      img.data[k] = img.data[k + 1] = img.data[k + 2] = 255 * shade;
      img.data[k + 3] = 255 * a;
    }
  }
  g.putImageData(img, W, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

// Camera-facing quads, one instance per particle: iA = position, size; iB = colour, alpha; iC = velocity, stretch (s of
// motion blur along the velocity on screen: sparks become streaks); iD = rotation, atlas cell.
const VERT = `attribute vec4 iA; attribute vec4 iB; attribute vec4 iC; attribute vec2 iD;
varying vec2 vUv; varying vec4 vCol;
void main() {
  vec4 mv = viewMatrix * vec4(iA.xyz, 1.0);
  vec2 ax = vec2(cos(iD.x), sin(iD.x));
  float l = iA.w;
  if (iC.w > 0.0) {
    vec2 v = (viewMatrix * vec4(iC.xyz, 0.0)).xy;
    float sp = length(v);
    if (sp > 1e-4) { ax = v / sp; l += sp * iC.w; }
  }
  mv.xy += ax * position.x * l + vec2(-ax.y, ax.x) * position.y * iA.w;
  gl_Position = projectionMatrix * mv;
  vUv = vec2((position.x + 0.5 + iD.y) * 0.5, position.y + 0.5);
  vCol = iB;
}`;
const FRAG = `uniform sampler2D map; varying vec2 vUv; varying vec4 vCol;
void main() {
  vec4 t = texture2D(map, vUv);
  gl_FragColor = vec4(vCol.rgb * t.rgb, vCol.a * t.a);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;
// Shockwave: a thin bright rim on an expanding sphere (fresnel), additive.
const WAVE_VERT = `attribute float iAlpha; varying float vA; varying vec3 vN; varying vec3 vV;
void main() {
  vec4 wp = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vN = mat3(modelMatrix * instanceMatrix) * normal;
  vV = cameraPosition - wp.xyz;
  vA = iAlpha;
  gl_Position = projectionMatrix * viewMatrix * wp;
}`;
const WAVE_FRAG = `uniform vec3 color; varying float vA; varying vec3 vN; varying vec3 vV;
void main() {
  float f = 1.0 - abs(dot(normalize(vN), normalize(vV)));
  gl_FragColor = vec4(color * pow(f, 6.0) * vA, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

function pool(max, blending, map, order) {
  const geo = new THREE.InstancedBufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0], 3));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  const at = {};
  for (const [name, n] of [["iA", 4], ["iB", 4], ["iC", 4], ["iD", 2]]) {
    at[name] = new THREE.InstancedBufferAttribute(new Float32Array(max * n), n).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute(name, at[name]);
  }
  geo.instanceCount = 0;
  const mat = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms: { map: { value: map } },
    transparent: true, depthWrite: false, blending });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;  // always drawn (0 instances when idle): its shader is compiled before the first blast
  mesh.renderOrder = order;
  return { mesh, geo, at, max, n: 0 };
}

// ---------------------------------------------------------------- the plan of one detonation
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** Every particle and shockwave of the blasts, drawn from the scene seed's own "fx" stream (not the simulation's). */
function makePlan(blasts, seed) {
  const rnd = rngFor(seed, "fx"), range = (a, b) => a + (b - a) * rnd();
  const sphere = () => { const z = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), s = Math.sqrt(1 - z * z); return [s * Math.cos(a), z, s * Math.sin(a)]; };
  const cone = (d, half) => {  // random unit vector within `half` rad of the unit vector d
    const u = norm(Math.abs(d[1]) < 0.9 ? [d[2], 0, -d[0]] : [0, -d[2], d[1]]);
    const w = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
    const c = 1 - rnd() * (1 - Math.cos(half)), s = Math.sqrt(1 - c * c), ph = 2 * Math.PI * rnd();
    return [0, 1, 2].map((k) => d[k] * c + (u[k] * Math.cos(ph) + w[k] * Math.sin(ph)) * s);
  };
  const mad = (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
  // particle counts per blast, scaled down together when the charges would overrun the budget
  const want = blasts.map((b) => {
    const y = b.yield, near = b.p[1] < 0.25 + 0.6 * Math.cbrt(y);
    return b.shaped
      ? { fire: 1 + 20 + 16 * y + 7 + 6 + 26 + 20 * y + 4 + 4 * y, smoke: 10 + 8 * y + (near ? 8 : 0) }
      : { fire: 2 + 14 + 14 * y + 24 + 22 * y + 8 + 8 * y, smoke: 18 + 16 * y + (near ? 16 + 10 * y : 0) };
  });
  const fF = Math.min(1, FIRE_MAX / want.reduce((s, w) => s + w.fire, 0));
  const fS = Math.min(1, SMOKE_MAX / want.reduce((s, w) => s + w.smoke, 0));
  const specs = [], waves = [], used = [0, 0];
  const add = (s) => {
    const pl = ADDITIVE.has(s.k) ? 0 : 1;
    if (used[pl] >= (pl ? SMOKE_MAX : FIRE_MAX)) return;
    used[pl]++;
    specs.push({ a: [0, 0, 0], drag: 1, grow: 8, rot: 0, spin: 0, tex: 0, st: 0, amax: 1, c: [1, 1, 1], ph: 0, ...s });
  };
  const N = (n, f) => Math.max(1, Math.round(n * f));

  blasts.forEach((b, bi) => {
    const y = b.yield, S = Math.cbrt(y), sq = Math.sqrt(S), d = b.dir, p = b.p, h = p[1], HMAX = 0.25 + 0.6 * S;
    if (!b.shaped) {
      add({ k: FLASH, b: bi, t0: 0, life: 0.14, p, v: [0, 0, 0], s0: 0.15 * S, s1: 1.0 * S, grow: 60, c: [9, 7.4, 5.4] });
      add({ k: FLASH, b: bi, t0: 0, life: 0.2, p, v: [0, 0, 0], s0: 0.3 * S, s1: 1.8 * S, grow: 30, c: [6, 4, 2.4], amax: 0.45 });
      for (let i = N(14 + 14 * y, fF); i--;) {
        add({ k: FIRE, b: bi, t0: range(0, 0.025), life: range(0.4, 0.75) * (0.8 + 0.25 * S), p: mad(p, sphere(), 0.03),
          v: mad([0, 0.6, 0], sphere(), range(2.5, 5.5) * S), drag: 6, a: [0, 2.5, 0],
          s0: 0.1 * S, s1: range(0.45, 0.7) * S, grow: 9, tex: 1, rot: range(0, 6.3), spin: range(-2, 2), amax: range(0.7, 1) });
      }
      for (let i = N(24 + 22 * y, fF); i--;) {
        const s = range(0.012, 0.02);
        add({ k: SPARK, b: bi, t0: range(0, 0.02), life: range(0.35, 0.9), p, v: mad([0, 1, 0], sphere(), range(5, 14) * sq),
          drag: 0.9, a: [0, GRAV, 0], s0: s, s1: s, st: 0.035 });
      }
      for (let i = N(8 + 8 * y, fF); i--;) {
        const s = range(0.014, 0.022);
        add({ k: EMBER, b: bi, t0: range(0.02, 0.12), life: range(1.2, 2.4), p: mad(p, sphere(), 0.05 * S),
          v: mad([0, 1.5, 0], sphere(), range(1.5, 4) * S), drag: 1.6, a: [0, -2.5, 0], s0: s, s1: s, st: 0.012, ph: range(0, 6.3) });
      }
      for (let i = N(18 + 16 * y, fS); i--;) {
        const g = range(0.05, 0.11);
        add({ k: SMOKE, b: bi, t0: range(0.03, 0.3), life: range(3.5, 6) * (0.85 + 0.2 * S), p: mad(p, sphere(), range(0, 0.25) * S),
          v: mad([0, 0.5, 0], sphere(), range(0.8, 2.2) * S), drag: 2.2, a: [0, range(0.25, 0.5), 0],
          s0: 0.2 * S, s1: range(0.9, 1.5) * S, grow: range(1.0, 1.8), tex: 1, rot: range(0, 6.3), spin: range(-0.5, 0.5),
          c: [g, g * 0.97, g * 0.93], amax: range(0.55, 0.75) });
      }
      waves.push({ b: bi, t0: 0, life: 0.05 + 0.2 * sq, p, rmax: 1.5 * S, amax: 0.14 });
    } else {
      add({ k: FLASH, b: bi, t0: 0, life: 0.1, p, v: [0, 0, 0], s0: 0.1 * S, s1: 0.7 * S, grow: 70, c: [9, 8.6, 8.2] });
      for (let i = N(20 + 16 * y, fF); i--;) {  // the jet: hot gas and metal along the charge's axis
        add({ k: JET, b: bi, t0: range(0, 0.04), life: range(0.2, 0.45), p: mad(p, d, range(0, 0.04)),
          v: mad([0, 0, 0], cone(d, 0.1), range(6, 18) * sq), drag: 4.5, a: [0, 1, 0], s0: 0.05 * S, s1: range(0.18, 0.32) * S,
          grow: 12, tex: 1, st: 0.03, rot: range(0, 6.3), amax: range(0.8, 1) });
      }
      for (let i = N(6, fF); i--;) {  // the white-hot core of the jet: a few long, fast streaks
        add({ k: SPARK, b: bi, t0: range(0, 0.01), life: range(0.08, 0.16), p, v: mad([0, 0, 0], cone(d, 0.04), range(30, 45)),
          drag: 0.5, s0: 0.035, s1: 0.035, st: 0.08 });
      }
      for (let i = N(4, fF); i--;) {  // a small fireball at the charge
        add({ k: FIRE, b: bi, t0: range(0, 0.02), life: range(0.25, 0.4), p, v: mad([0, 0.3, 0], sphere(), range(0.8, 1.6) * S),
          drag: 7, a: [0, 2, 0], s0: 0.05 * S, s1: range(0.12, 0.2) * S, grow: 10, tex: 1, rot: range(0, 6.3), amax: 0.8 });
      }
      for (let i = N(3, fF); i--;) {  // back-blast
        add({ k: FIRE, b: bi, t0: range(0, 0.02), life: range(0.2, 0.3), p, v: mad([0, 0, 0], cone(d.map((x) => -x), 0.5), range(1, 2.5) * S),
          drag: 7, a: [0, 2, 0], s0: 0.04 * S, s1: 0.12 * S, grow: 10, tex: 1, rot: range(0, 6.3), amax: 0.7 });
      }
      for (let i = N(26 + 20 * y, fF); i--;) {
        const s = range(0.012, 0.02);
        add({ k: SPARK, b: bi, t0: range(0, 0.03), life: range(0.3, 0.75), p, v: mad([0, 0, 0], cone(d, 0.22), range(10, 24) * sq),
          drag: 0.7, a: [0, GRAV, 0], s0: s, s1: s, st: 0.04 });
      }
      for (let i = N(4 + 4 * y, fF); i--;) {
        const s = range(0.014, 0.02);
        add({ k: EMBER, b: bi, t0: range(0.02, 0.1), life: range(1, 2), p, v: mad([0, 0.8, 0], cone(d, 0.35), range(2, 6)),
          drag: 1.6, a: [0, -2.5, 0], s0: s, s1: s, st: 0.012, ph: range(0, 6.3) });
      }
      for (let i = N(10 + 8 * y, fS); i--;) {  // a lighter smoke trail along the jet
        const g = range(0.12, 0.2);
        add({ k: SMOKE, b: bi, t0: range(0.02, 0.25), life: range(2.8, 4.5), p: mad(mad(p, d, range(0, 0.8) * S), sphere(), 0.05),
          v: mad([0, 0.3, 0], cone(d, 0.4), range(0.3, 1.5) * S), drag: 2.4, a: [0, range(0.2, 0.4), 0],
          s0: 0.08 * S, s1: range(0.45, 0.8) * S, grow: range(1.5, 2.5), tex: 1, rot: range(0, 6.3), spin: range(-0.6, 0.6),
          c: [g, g * 0.98, g * 0.95], amax: range(0.4, 0.55) });
      }
      waves.push({ b: bi, t0: 0, life: 0.04 + 0.12 * sq, p, rmax: 0.7 * S, amax: 0.1 });
    }
    if (h < HMAX) {  // close to the floor: the blast kicks up a ring of dust
      const f = 1 - Math.max(h, 0) / HMAX, n = N(b.shaped ? 8 : (12 + 10 * y) * f + 4, fS);
      for (let i = 0; i < n; i++) {
        const ang = (2 * Math.PI * (i + rnd() * 0.6)) / n, cx = Math.cos(ang), cz = Math.sin(ang), sp = range(2, 4.5) * S * (0.4 + 0.6 * f);
        const g = range(0.9, 1.1);
        add({ k: DUST, b: bi, t0: range(0.02, 0.08), life: range(1.6, 2.8), p: [p[0] + cx * 0.1 * S, range(0.03, 0.1), p[2] + cz * 0.1 * S],
          v: [cx * sp, range(0.05, 0.2) * sp, cz * sp], drag: 2.6, a: [0, 0.12, 0], s0: 0.1 * S, s1: range(0.45, 0.75) * S,
          grow: 1.6, tex: 1, rot: range(0, 6.3), spin: range(-0.4, 0.4), c: [0.42 * g, 0.38 * g, 0.33 * g], amax: 0.3 + 0.3 * f });
      }
    }
  });
  const Y = blasts.reduce((s, b) => s + b.yield, 0);
  const center = blasts.reduce((a, b) => a.add(new THREE.Vector3(...b.p)), new THREE.Vector3()).divideScalar(blasts.length);
  let sum = 0;  // fingerprint of the plan (the tests compare two runs)
  specs.forEach((s, i) => { sum += (i + 1) * (s.v[0] + 2 * s.v[1] + 3 * s.v[2] + s.life + s.t0 + s.s1); });
  return {
    blasts, specs, waves, center, Y, sum,
    shaped: blasts.filter((b) => b.shaped).reduce((s, b) => s + b.yield, 0) / Y,
    shake: Math.min(0.05, 0.02 * Math.sqrt(Y)),  // of the camera distance
    end: Math.max(...specs.map((s) => s.t0 + s.life), ...waves.map((w) => w.t0 + w.life)),
  };
}

/** Position (out) of particle s at `age`: constant acceleration a with linear drag. */
function posAt(s, age, out) {
  const k = s.drag, f = (1 - Math.exp(-k * age)) / k;
  for (let j = 0; j < 3; j++) { const ak = s.a[j] / k; out[j] = s.p[j] + ak * age + (s.v[j] - ak) * f; }
}
function velAt(s, age, out) {
  const e = Math.exp(-s.drag * age);
  for (let j = 0; j < 3; j++) { const ak = s.a[j] / s.drag; out[j] = ak + (s.v[j] - ak) * e; }
}
const FIRE_RAMP = [[0, 0.25, 0.06, 0.02], [0.3, 1.6, 0.45, 0.08], [0.6, 4.0, 1.8, 0.45], [1, 7.0, 5.2, 3.0]];
const JET_RAMP = [[0, 0.3, 0.08, 0.02], [0.3, 2.5, 0.9, 0.2], [0.6, 6.0, 3.6, 1.2], [1, 8.0, 8.0, 9.0]];
function ramp(R, T, out) {
  let i = 1;
  while (i < R.length - 1 && T > R[i][0]) i++;
  const [t0, ...a] = R[i - 1], [t1, ...b] = R[i], f = Math.min(Math.max((T - t0) / (t1 - t0), 0), 1);
  for (let j = 0; j < 3; j++) out[j] = a[j] + (b[j] - a[j]) * f;
}
const smooth = (x) => { const c = Math.min(Math.max(x, 0), 1); return c * c * (3 - 2 * c); };

/** Colour and alpha (out) of particle s at `age` (u = age / life). */
function look(s, age, u, out) {
  switch (s.k) {
    case FLASH:
      out[0] = s.c[0]; out[1] = s.c[1]; out[2] = s.c[2]; out[3] = s.amax * Math.exp(-age / 0.03);
      break;
    case FIRE: case JET:
      ramp(s.k === JET ? JET_RAMP : FIRE_RAMP, Math.exp(-age / (s.life * (s.k === JET ? 0.3 : 0.38))), out);
      out[3] = s.amax * Math.pow(1 - u, 1.2) * Math.min(1, age / 0.008 + 0.25);
      break;
    case SPARK: {
      const T = (1 - u) * (1 - u);
      out[0] = 2.2 + 4.8 * T; out[1] = 0.6 + 4 * T; out[2] = 0.1 + 1.9 * T; out[3] = Math.pow(1 - u, 0.6);
      break;
    }
    case EMBER: {
      const f = 0.55 + 0.45 * Math.sin(age * 27 + s.ph);
      out[0] = 3.2 * f; out[1] = 1.15 * f; out[2] = 0.25 * f; out[3] = 0.9 * Math.pow(1 - u, 0.8);
      break;
    }
    default: {  // SMOKE, DUST: lit orange by the fireball at first
      const glow = s.k === SMOKE ? 0.9 * Math.exp(-age / 0.18) : 0;
      out[0] = s.c[0] + 2.4 * glow; out[1] = s.c[1] + 1.0 * glow; out[2] = s.c[2] + 0.25 * glow;
      out[3] = s.amax * smooth(age / (s.k === SMOKE ? 0.18 : 0.08)) * Math.pow(1 - u, s.k === SMOKE ? 1.5 : 1.8);
    }
  }
}

// ---------------------------------------------------------------- module
export function install(ctx) {
  const { G, view } = ctx;
  const sound = createSound();
  const map = atlas();
  const fire = pool(FIRE_MAX, THREE.AdditiveBlending, map, 11), smoke = pool(SMOKE_MAX, THREE.NormalBlending, map, 10);
  const waveGeo = new THREE.SphereGeometry(1, 40, 20), waveAlpha = new THREE.InstancedBufferAttribute(new Float32Array(WAVE_MAX), 1);
  waveAlpha.setUsage(THREE.DynamicDrawUsage);
  waveGeo.setAttribute("iAlpha", waveAlpha);
  const waves = new THREE.InstancedMesh(waveGeo, new THREE.ShaderMaterial({ vertexShader: WAVE_VERT, fragmentShader: WAVE_FRAG,
    uniforms: { color: { value: new THREE.Color(1.0, 0.93, 0.82) } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }), WAVE_MAX);
  waves.frustumCulled = false;
  waves.renderOrder = 12;
  for (const m of [fire.mesh, smoke.mesh, waves]) m.raycast = () => {};  // never picked
  const ZERO = new THREE.Matrix4().makeScale(0, 0, 0);
  for (let i = 0; i < WAVE_MAX; i++) waves.setMatrixAt(i, ZERO);
  view.scene.add(smoke.mesh, fire.mesh, waves);

  // clock: t follows the recording while it plays (live or replay), then runs on by itself until the smoke is gone
  let plan = null, t = 0, idx = 0, frozen = false, pendingBoom = false, lastReplay = null, tokens = IMPACT_BURST;
  let follow = false, wavesAlive = 0, align = 0, shakeLen = 0, bodies = [], lastNow = performance.now();
  const saved = new THREE.Vector3(), shakeOff = new THREE.Vector3();
  let shaken = false, lit = false;
  // camera before the pull-back, and where the pull-back left it: a rebuild (Reset, New seed ...) puts the camera back
  // unless the player or view.frame() moved it since
  let home = null;
  const leftPos = new THREE.Vector3(), leftTarget = new THREE.Vector3();

  function start() {
    plan = makePlan(G.sim.blasts, G.scene.seed);
    // per recorded body: its mass-weighted centre (local), how heavy and what it sounds like
    bodies = G.sim.order.map((w) => {
      const m = w.pieces.reduce((s, p) => s + p.mass, 0) || 1e-6, c = [0, 0, 0], byKind = {};
      for (const p of w.pieces) {
        for (let k = 0; k < 3; k++) c[k] += (p.m.centroid[k] * p.mass) / m;
        byKind[p.part.kind] = (byKind[p.part.kind] || 0) + p.mass;
      }
      const kind = Object.entries(byKind).sort((a, b) => b[1] - a[1])[0]?.[0];
      return { w, c, m, kind: kind === "glass" || kind === "metal" ? kind : "other", heavy: Math.min(1, Math.cbrt(m) / 1.5) };
    });
    const [lo, hi] = view.bounds();
    plan.r0 = Math.max(lo.distanceTo(hi) / 2, 0.2);
    t = 0; idx = 0; frozen = false; tokens = IMPACT_BURST; pendingBoom = true; follow = true; lastReplay = G.replay;
    home = { pos: view.camera.position.clone(), target: view.controls.target.clone(), moved: false };
  }
  function goHome() {
    const cam = view.camera, T = view.controls.target;
    if (home?.moved && follow && cam.position.distanceTo(leftPos) < 1e-3 && T.distanceTo(leftTarget) < 1e-3) {
      cam.position.copy(home.pos);
      T.copy(home.target);
      cam.lookAt(T);
    }
    home = null;
  }
  function restart() { t = 0; idx = 0; frozen = false; tokens = IMPACT_BURST; pendingBoom = true; }

  ctx.on("mode", (m) => { if (m === "live" && G.sim?.blasts) start(); });
  ctx.on("built", () => {
    goHome();
    plan = null; follow = false; bodies = [];
    if (lit) { view.flashLight.intensity = 0; lit = false; }
    draw();
  });
  view.controls.addEventListener("start", () => { follow = false; });  // the player took the camera
  ctx.ui.timeline.addEventListener("input", () => {  // scrubbing: show that moment, silently
    if (!plan) return;
    idx = Number(ctx.ui.timeline.value);
    t = idx * DT;
    frozen = true;
    pendingBoom = idx === 0;
  });

  /** Advance the recording clock to frame i: the boom at frame 0, impact sounds for the frames passed. */
  function stepTo(i) {
    if (pendingBoom) { pendingBoom = false; sound.boom(plan.Y, plan.shaped); }
    if (i > idx && i - idx <= MAX_CATCHUP) for (let k = idx + 1; k <= i; k++) impactsAt(k);
    idx = i;
    t = i * DT;
  }

  const best = [];
  function impactsAt(k) {
    tokens = Math.min(IMPACT_BURST, tokens + DT * IMPACT_RATE);
    const F = G.sim.frames;
    if (k < 2 || tokens < 1 || !F[k]) return;
    const f2 = F[k], f1 = F[k - 1], f0 = F[k - 2];
    best.length = 0;
    for (let b = 0; b < bodies.length; b++) {
      const i = b * 7;
      let dv2 = 0, s0 = 0, s1 = 0;
      for (let j = 0; j < 3; j++) {
        const v1 = (f2[i + j] - f1[i + j]) / DT, v0 = (f1[i + j] - f0[i + j]) / DT;
        const d = v1 - v0 - (j === 1 ? GRAV * DT : 0);
        dv2 += d * d; s0 += v0 * v0; s1 += v1 * v1;
      }
      if (dv2 < IMPACT_DV * IMPACT_DV || s1 >= s0) continue;
      const B = bodies[b], loud = Math.min(1, Math.sqrt(dv2) / 6) * (0.35 + 0.65 * B.heavy);
      best.push([loud, b]);
    }
    best.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    for (const [loud, b] of best) {
      if (tokens < 1 || loud < 0.05) break;
      tokens -= 1;
      const B = bodies[b];
      sound.impact(loud, B.kind, B.heavy, mulberry32((k * 73856093) ^ (b * 19349663) ^ plan.blasts.length));
    }
  }

  // ------------------------------------------------------------ drawing
  const P = [0, 0, 0], V = [0, 0, 0], C = [0, 0, 0, 0], camDir = new THREE.Vector3(), M = new THREE.Matrix4();
  const ONE = new THREE.Quaternion(), wpos = new THREE.Vector3(), wscale = new THREE.Vector3();
  const tmpS = new Float32Array(SMOKE_MAX * 14), depth = new Float32Array(SMOKE_MAX), order = [];
  function put(pl, i, src, o) {  // 14 floats: pos(3) size color(4) vel(3) stretch rot tex
    pl.at.iA.array.set(src.subarray(o, o + 4), i * 4);
    pl.at.iB.array.set(src.subarray(o + 4, o + 8), i * 4);
    pl.at.iC.array.set(src.subarray(o + 8, o + 12), i * 4);
    pl.at.iD.array.set(src.subarray(o + 12, o + 14), i * 2);
  }
  const one = new Float32Array(14);
  function draw() {
    fire.n = smoke.n = 0;
    wavesAlive = 0;
    let al = 0, an = 0;
    const room = G.sim?.room, cam = view.camera;
    cam.getWorldDirection(camDir);
    if (plan) {
      for (const s of plan.specs) {
        const age = t - s.t0;
        if (age < 0 || age > s.life) continue;
        const u = age / s.life, size = s.s0 + (s.s1 - s.s0) * (1 - Math.exp(-age * s.grow));
        posAt(s, age, P);
        if (s.k === SPARK || s.k === EMBER) { if (P[1] < 0.003) continue; }
        else P[1] = Math.max(P[1], size * 0.3);
        if (room) {
          const m = size * 0.3;
          P[1] = Math.min(P[1], Math.max(room.H - m, m));
          P[0] = Math.min(Math.max(P[0], -room.hx + m), room.hx - m);
          P[2] = Math.min(Math.max(P[2], -room.hz + m), room.hz - m);
        }
        look(s, age, u, C);
        if (C[3] < 0.003) continue;
        if (s.st > 0) velAt(s, age, V); else V[0] = V[1] = V[2] = 0;
        one[0] = P[0]; one[1] = P[1]; one[2] = P[2]; one[3] = size;
        one[4] = C[0]; one[5] = C[1]; one[6] = C[2]; one[7] = C[3];
        one[8] = V[0]; one[9] = V[1]; one[10] = V[2]; one[11] = s.st; one[12] = s.rot + s.spin * age; one[13] = s.tex;
        if (ADDITIVE.has(s.k)) {
          if (fire.n >= FIRE_MAX) continue;
          put(fire, fire.n++, one, 0);
          if (s.k !== FLASH) {
            const b = plan.blasts[s.b], r = norm(sub(P, b.p));
            al += r[0] * b.dir[0] + r[1] * b.dir[1] + r[2] * b.dir[2];
            an++;
          }
        } else if (smoke.n < SMOKE_MAX) {
          const n = smoke.n++;
          tmpS.set(one, n * 14);
          depth[n] = (P[0] - cam.position.x) * camDir.x + (P[1] - cam.position.y) * camDir.y + (P[2] - cam.position.z) * camDir.z;
        }
      }
      plan.waves.forEach((w, i) => {
        const age = t - w.t0, live = age >= 0 && age <= w.life && i < WAVE_MAX;
        if (!live) { if (i < WAVE_MAX) waves.setMatrixAt(i, ZERO); return; }
        const u = age / w.life, r = w.rmax * (1 - Math.exp(-age / (w.life * 0.3)));
        waves.setMatrixAt(i, M.compose(wpos.set(...w.p), ONE, wscale.setScalar(Math.max(r, 1e-3))));
        waveAlpha.array[i] = w.amax * (1 - u) * (1 - u);
        wavesAlive++;
      });
      for (let i = plan.waves.length; i < WAVE_MAX; i++) waves.setMatrixAt(i, ZERO);
    } else for (let i = 0; i < WAVE_MAX; i++) waves.setMatrixAt(i, ZERO);
    // smoke back to front (alpha blending)
    order.length = smoke.n;
    for (let i = 0; i < smoke.n; i++) order[i] = i;
    order.sort((a, b) => depth[b] - depth[a]);
    order.forEach((src, i) => put(smoke, i, tmpS, src * 14));
    for (const pl of [fire, smoke]) {
      pl.geo.instanceCount = pl.n;
      for (const a of Object.values(pl.at)) {
        a.clearUpdateRanges();
        if (pl.n) { a.addUpdateRange(0, pl.n * a.itemSize); a.needsUpdate = true; }
      }
    }
    waves.instanceMatrix.needsUpdate = true;
    waveAlpha.needsUpdate = true;
    align = an ? al / an : 0;
  }

  // ------------------------------------------------------------ camera: pull back, shake
  const tmp = new THREE.Vector3(), centre = new THREE.Vector3(), dirn = new THREE.Vector3();
  const BULK = 0.75;  // share of the debris (bodies weighted by the cube root of their mass) kept in frame
  /** Pull the camera back (never closer) and turn it towards the debris, so the bulk of it stays in frame; inside the
   *  room the camera stays inside it. */
  function followDebris(dt) {
    const pts = [];
    for (const B of bodies) {
      const g = view.groups.get(B.w);
      if (!g) continue;
      tmp.set(B.c[0], B.c[1], B.c[2]).applyQuaternion(g.quaternion).add(g.position);
      pts.push([tmp.x, tmp.y, tmp.z, Math.cbrt(B.m)]);
    }
    if (!pts.length) return;
    const med = (k) => pts.map((q) => q[k]).sort((a, b) => a - b)[pts.length >> 1];
    centre.set(med(0), med(1), med(2));
    const ds = pts.map((q) => [Math.hypot(q[0] - centre.x, q[1] - centre.y, q[2] - centre.z), q[3]]).sort((a, b) => a[0] - b[0]);
    const total = ds.reduce((s, q) => s + q[1], 0);
    let acc = 0, r = 0;
    for (const [dist, w] of ds) { r = dist; acc += w; if (acc >= BULK * total) break; }
    r = Math.max(r + 0.15, plan.r0);
    const cam = view.camera, T = view.controls.target, half = THREE.MathUtils.degToRad(cam.fov / 2);
    const fit = Math.min(half, Math.atan(Math.tan(half) * cam.aspect));
    dirn.subVectors(cam.position, T);
    const d = dirn.length();
    dirn.divideScalar(d || 1);
    T.lerp(centre, 1 - Math.exp(-1.2 * dt));
    let need = Math.min((1.1 * r) / Math.sin(fit), 40);
    const room = G.sim?.room;
    if (room) {  // stop short of the walls and the ceiling
      const lim = [room.hx * 0.95, room.H * 0.95, room.hz * 0.95], o = T.toArray(), v = dirn.toArray();
      for (let k = 0; k < 3; k++) {
        if (v[k] > 1e-6) need = Math.min(need, (lim[k] - o[k]) / v[k]);
        else if (v[k] < -1e-6 && k !== 1) need = Math.min(need, (-lim[k] - o[k]) / v[k]);
      }
    }
    const nd = need > d ? d + (need - d) * (1 - Math.exp(-2.2 * dt)) : d;  // only ever pulls back
    cam.position.copy(T).addScaledVector(dirn, nd);
    cam.lookAt(T);
    if (home) home.moved = true;
    leftPos.copy(cam.position);
    leftTarget.copy(T);
  }

  function shakeAt(time) {
    if (!plan || time < 0 || time >= SHAKE_S) return 0;
    return plan.shake * Math.exp(-time / 0.09) * (1 - time / SHAKE_S);
  }

  const prevBefore = view.scene.onBeforeRender, prevAfter = view.scene.onAfterRender;
  view.scene.onBeforeRender = function (...args) {
    prevBefore.apply(this, args);
    const now = performance.now(), dt = Math.min((now - lastNow) / 1000, 0.1);
    lastNow = now;
    let moving = false;
    if (plan && G.sim) {
      const r = G.replay;
      if (G.mode === "live") { stepTo(G.sim.frames.length - 1); moving = true; }
      else if (G.mode === "done" && r.playing) {
        const i = Math.min(Math.floor(r.t / DT), G.sim.frames.length - 1);
        if (r !== lastReplay || i < idx) restart();  // Again (a new replay) or Play from the start
        frozen = false;
        stepTo(i);
        moving = true;
      } else if (G.mode === "done" && !frozen) {  // after the recording (or boom.finish()): the smoke drifts on
        if (pendingBoom) { pendingBoom = false; sound.boom(plan.Y, plan.shaped); }
        t += dt * G.speed;
        moving = t < plan.end;
      }
      lastReplay = r;
      if (follow && (G.mode === "live" || (G.mode === "done" && r.playing))) followDebris(dt);
    }
    draw();
    const cam = view.camera;
    if (plan && t < LIGHT_S) {  // the fire light, on the effects' clock (replays and slow motion included)
      const fl = view.flashLight;
      fl.position.copy(plan.center);
      fl.intensity = 400 * plan.blasts.length * (Math.exp(-t / 0.05) + 0.12 * (1 - t / LIGHT_S) * (0.8 + 0.2 * Math.sin(t * 60)));
      lit = true;
    } else if (lit) { view.flashLight.intensity = 0; lit = false; }
    const amp = moving ? shakeAt(t) : 0;
    shakeLen = 0;
    if (amp > 0) {
      const d = cam.position.distanceTo(view.controls.target) * amp;
      const a = Math.sin(t * 2 * Math.PI * 23 + 1.3) * 0.6 + Math.sin(t * 2 * Math.PI * 37 + 0.4) * 0.4;
      const b = Math.sin(t * 2 * Math.PI * 29 + 2.1) * 0.6 + Math.sin(t * 2 * Math.PI * 41 + 4.0) * 0.4;
      shakeOff.setFromMatrixColumn(cam.matrixWorld, 0).multiplyScalar(a * d);
      shakeOff.addScaledVector(tmp.setFromMatrixColumn(cam.matrixWorld, 1), b * d);
      saved.copy(cam.position);
      cam.position.add(shakeOff);
      cam.updateMatrixWorld();
      shaken = true;
      shakeLen = shakeOff.length() || 1e-9;
    } else cam.updateMatrixWorld();
  };
  view.scene.onAfterRender = function (...args) {
    prevAfter.apply(this, args);
    if (shaken) { view.camera.position.copy(saved); view.camera.updateMatrixWorld(); shaken = false; }
  };

  ctx.expose({
    /** Effects now: live particles (fire + smoke pools + shockwaves), camera shake offset (m), sounds made so far. */
    fx: () => ({
      particles: fire.n + smoke.n + wavesAlive, fire: fire.n, smoke: smoke.n, waves: wavesAlive, t, align, follow,
      shake: shakeLen, booms: sound.counts.booms, impacts: sound.counts.impacts, sounds: sound.counts.booms + sound.counts.impacts,
      muted: sound.muted, audio: sound.state, plan: plan ? plan.sum : null,
    }),
    setMuted: (m) => sound.setMuted(m),
  });
}
